from __future__ import annotations

from typing import Annotated

import pytest
from langchain_core.tools import InjectedToolCallId

from deerflow.agents.research_workflow import (
    _stop_at_limit,
    apply_research_update,
    consume_research_round,
    create_research_plan,
    merge_research_plans,
    render_research_report,
    unresolved_questions,
)
from deerflow.agents.middlewares.research_round_guard import ResearchRoundGuardMiddleware


def test_evidence_sufficient_question_is_tracked_without_claiming_truth() -> None:
    plan = create_research_plan(["What is await?"], max_rounds=2)
    updated = apply_research_update(
        plan,
        [{"question": "What is await?", "status": "evidenced", "evidence_ids": ["web-evidence-a"], "gap": ""}],
        available_evidence_ids={"web-evidence-a"},
        advance_round=True,
    )

    assert updated["questions"][0]["status"] == "evidenced"
    assert updated["stopped"] is True
    assert updated["stop_reason"] == "all_questions_evidenced"
    assert unresolved_questions(updated) == []


def test_missing_question_remains_unresolved_until_follow_up_round() -> None:
    plan = create_research_plan(["Which API is supported?"], max_rounds=2)
    first = apply_research_update(
        plan,
        [{"question": "Which API is supported?", "status": "insufficient", "evidence_ids": [], "gap": "No source yet"}],
        available_evidence_ids=set(),
        advance_round=True,
    )
    second = apply_research_update(
        first,
        [{"question": "Which API is supported?", "status": "evidenced", "evidence_ids": ["web-evidence-b"], "gap": ""}],
        available_evidence_ids={"web-evidence-b"},
        advance_round=True,
    )

    assert first["round"] == 1
    assert second["round"] == 2
    assert unresolved_questions(second) == []


def test_conflict_and_invalid_evidence_id_are_explicit() -> None:
    plan = create_research_plan(["Do sources agree?"], max_rounds=2)
    with pytest.raises(ValueError, match="unknown evidence ID"):
        apply_research_update(
            plan,
            [{"question": "Do sources agree?", "status": "conflict", "evidence_ids": ["missing"], "gap": "Sources disagree"}],
            available_evidence_ids=set(),
            advance_round=True,
        )


def test_round_limit_forces_stop_and_preserves_unresolved_gap() -> None:
    plan = create_research_plan(["Unresolved question"], max_rounds=1)
    stopped = apply_research_update(
        plan,
        [{"question": "Unresolved question", "status": "pending", "evidence_ids": [], "gap": "Still needs primary source"}],
        available_evidence_ids=set(),
        advance_round=True,
    )

    assert stopped["stopped"] is True
    assert stopped["stop_reason"] == "max_rounds_reached"
    assert stopped["questions"][0]["status"] == "insufficient"
    assert "Still needs primary source" in stopped["questions"][0]["gap"]


def test_round_limit_preserves_conflict_status() -> None:
    plan = create_research_plan(["Conflicting question"], max_rounds=1)
    stopped = apply_research_update(
        plan,
        [{"question": "Conflicting question", "status": "conflict", "evidence_ids": ["a", "b"], "gap": "Sources disagree"}],
        available_evidence_ids={"a", "b"},
        advance_round=True,
    )
    assert stopped["stopped"] is True
    assert stopped["questions"][0]["status"] == "conflict"


def test_last_allowed_evidence_can_be_associated_after_budget_stop() -> None:
    plan = create_research_plan(["Q"], max_rounds=1)
    stopped = consume_research_round(plan)
    updated = apply_research_update(
        stopped,
        [{"question": "Q", "status": "evidenced", "evidence_ids": ["web-evidence-final"], "gap": ""}],
        available_evidence_ids={"web-evidence-final"},
        advance_round=False,
    )
    assert updated["stopped"] is True
    assert updated["questions"][0]["status"] == "evidenced"
    assert updated["questions"][0]["evidence_ids"] == ["web-evidence-final"]


def test_follow_up_limit_gap_is_idempotent() -> None:
    plan = create_research_plan(["Q"], max_rounds=1)
    stopped = consume_research_round(plan)
    once = _stop_at_limit(stopped)
    twice = _stop_at_limit(once)
    assert twice["questions"][0]["gap"].count("follow-up limit reached") == 1


def test_round_guard_blocks_fetch_after_terminal_plan_but_allows_other_tools() -> None:
    from types import SimpleNamespace

    middleware = ResearchRoundGuardMiddleware()
    runtime = SimpleNamespace(context={"research_mode": True})
    blocked = middleware._blocked(SimpleNamespace(state={"research_plan": {"stopped": True}}, tool_call={"name": "web_fetch", "id": "1"}, runtime=runtime))
    allowed = middleware._blocked(SimpleNamespace(state={"research_plan": {"stopped": True}}, tool_call={"name": "write_file", "id": "2"}, runtime=runtime))

    assert blocked is not None
    assert allowed is None


def test_network_entry_consumes_round_and_report_survives_terminal_state() -> None:
    plan = create_research_plan(["Q"], max_rounds=2)
    first = consume_research_round(plan)
    second = consume_research_round(first)
    stopped = consume_research_round(second)

    assert first["round"] == 1
    assert second["round"] == 2
    assert stopped["stopped"] is True
    assert "Research status" in render_research_report(stopped)


def test_repeated_research_update_does_not_consume_round() -> None:
    plan = create_research_plan(["Q"], max_rounds=2)
    updated = apply_research_update(plan, [{"question": "Q", "status": "pending", "evidence_ids": [], "gap": ""}], available_evidence_ids=set(), advance_round=False)
    repeated = apply_research_update(updated, [{"question": "Q", "status": "insufficient", "evidence_ids": [], "gap": "missing"}], available_evidence_ids=set(), advance_round=False)
    assert updated["round"] == repeated["round"] == 0


def test_checkpoint_json_roundtrip_preserves_stop_and_report() -> None:
    import json

    plan = consume_research_round(create_research_plan(["Q"], max_rounds=1))
    restored = json.loads(json.dumps(plan))
    assert restored["round"] == 1
    assert restored["stopped"] is False
    terminal = consume_research_round(restored)
    assert terminal["stopped"] is True
    assert "Rounds used: 1/1" in render_research_report(terminal)


def test_network_calls_are_bounded_even_without_research_update() -> None:
    from types import SimpleNamespace

    from langchain_core.messages import ToolMessage

    middleware = ResearchRoundGuardMiddleware()
    runtime = SimpleNamespace(context={"research_mode": True, "research_max_rounds": 2}, state={})
    request = SimpleNamespace(runtime=runtime, state={}, tool_call={"name": "web_fetch", "id": "fetch-1"})
    handler = lambda req: ToolMessage(content="simulated", name="web_fetch", tool_call_id=req.tool_call["id"])
    first = middleware._run_and_record(request, handler)
    plan = first.update["research_plan"]
    second = middleware._run_and_record(SimpleNamespace(runtime=runtime, state={"research_plan": plan}, tool_call={"name": "web_fetch", "id": "fetch-2"}), handler)
    plan = second.update["research_plan"]
    third = middleware._run_and_record(SimpleNamespace(runtime=runtime, state={"research_plan": plan}, tool_call={"name": "web_fetch", "id": "fetch-3"}), handler)

    assert plan["round"] == 2
    assert plan["stopped"] is False
    assert third.update["research_plan"]["stopped"] is True
    assert "stopped" in third.update["messages"][0].content


def test_research_update_tool_uses_saved_web_evidence_and_rejects_unknown_ids() -> None:
    from types import SimpleNamespace

    from deerflow.community.web_evidence import build_web_evidence
    from deerflow.tools.builtins.research_update_tool import research_update

    source = build_web_evidence("https://example.test/research", "Example", "A saved fact.")
    runtime = SimpleNamespace(
        context={"research_mode": True},
        state={"messages": [SimpleNamespace(type="tool", artifact={"web_evidence": source})]},
    )
    evidence_id = source["evidence"][0]["evidence_id"]
    command = research_update.func(runtime, [{"question": "Q", "status": "evidenced", "evidence_ids": [evidence_id], "gap": ""}], max_rounds=2, advance_round=True)
    assert command.update["research_plan"]["questions"][0]["status"] == "evidenced"

    rejected = research_update.func(runtime, [{"question": "Q", "status": "evidenced", "evidence_ids": ["web-evidence-" + "f" * 32], "gap": ""}], max_rounds=2, advance_round=True)
    assert "unknown evidence ID" in rejected.update["messages"][0].content


def test_research_update_accepts_registered_ref_but_rejects_unregistered_alias() -> None:
    from types import SimpleNamespace

    from langchain_core.messages import ToolMessage

    from deerflow.community.web_evidence import build_web_evidence
    from deerflow.tools.builtins.research_update_tool import research_update

    source = build_web_evidence("https://example.test/ref", "Ref", "A saved fact.")
    evidence_id = source["evidence"][0]["evidence_id"]
    ref = source["evidence"][0]["ref"]
    runtime = SimpleNamespace(
        context={"research_mode": True, "research_max_rounds": 2},
        state={"research_plan": None, "messages": [ToolMessage(content="saved", name="web_fetch", tool_call_id="fetch", artifact={"web_evidence": source})]},
    )

    accepted = research_update.func(runtime, [{"question": "Q", "status": "evidenced", "evidence_ids": [ref], "gap": ""}], tool_call_id="ref-good")
    assert accepted.update["research_plan"]["questions"][0]["evidence_ids"] == [evidence_id]

    runtime.state["research_plan"] = None
    rejected = research_update.func(runtime, [{"question": "Q", "status": "evidenced", "evidence_ids": ["E1"], "gap": ""}], tool_call_id="ref-bad")
    assert "unknown evidence ID: E1" in rejected.update["messages"][0].content

    runtime.state["research_plan"] = None
    unknown_ref = research_update.func(runtime, [{"question": "Q", "status": "evidenced", "evidence_ids": ["ref-000000000000"], "gap": ""}], tool_call_id="ref-unknown")
    assert "unknown evidence ID: ref-000000000000" in unknown_ref.update["messages"][0].content


def test_subagent_artifact_flows_through_task_update_and_terminal_report() -> None:
    from types import SimpleNamespace

    from deerflow.community.web_evidence import build_web_evidence, render_evidence_appendix, validate_evidence_citations
    from deerflow.tools.builtins.task_tool import _task_result_command
    from deerflow.tools.builtins.research_update_tool import research_update

    source = build_web_evidence("https://example.test/asyncio", "Asyncio", "The event loop schedules tasks.")
    evidence_id = source["evidence"][0]["evidence_id"]
    task_message = _task_result_command(
        tool_call_id="task-call",
        status="completed",
        result="The child found a relevant source but did not repeat its IDs.",
        source_messages=[{"type": "tool", "name": "web_fetch", "artifact": {"web_evidence": source}}],
    ).update["messages"][0]

    assert evidence_id in task_message.content
    assert task_message.artifact["web_evidence"]["sources"][0]["snapshot"] == source["snapshot"]
    runtime = SimpleNamespace(context={"research_mode": True, "research_max_rounds": 1}, state={"messages": [task_message]})
    updated = research_update.func(
        runtime,
        [{"question": "How does the loop schedule tasks?", "status": "insufficient", "evidence_ids": [evidence_id], "gap": "Need a more specific API definition."}],
        tool_call_id="research-call",
    ).update["research_plan"]
    stopped = consume_research_round(consume_research_round(updated))
    report = render_research_report(stopped)
    verdict = validate_evidence_citations(f"Conclusion [{evidence_id}]", [source])
    runtime.state["research_plan"] = stopped
    delivered = research_update.func(runtime, [], tool_call_id="research-report-call").update["messages"][0].content

    assert stopped["stopped"] is True
    assert evidence_id in stopped["questions"][0]["evidence_ids"]
    assert evidence_id in report
    assert verdict["resolved"] == [evidence_id]
    assert evidence_id in render_evidence_appendix(verdict)
    assert source["url"] in delivered
    assert source["snapshot_id"] in delivered
    assert f"chars 0–{source['evidence'][0]['end']}" in delivered
    assert "located: yes; supports_claim: unknown" in delivered


def test_terminal_research_appendix_is_added_to_final_ai_delivery() -> None:
    from types import SimpleNamespace

    from langchain_core.messages import AIMessage, ToolMessage

    from deerflow.agents.middlewares.research_round_guard import ResearchRoundGuardMiddleware
    from deerflow.community.web_evidence import build_web_evidence

    source = build_web_evidence("https://example.test/terminal", "Terminal", "A retained fact.")
    plan = {
        "questions": [{"question": "Q", "status": "insufficient", "evidence_ids": [], "gap": "missing"}],
        "round": 1,
        "max_rounds": 1,
        "stopped": True,
        "stop_reason": "max_rounds_reached",
    }
    messages = [
        ToolMessage(content="Fetched source", name="web_fetch", tool_call_id="fetch-1", artifact={"web_evidence": source}),
        AIMessage(content="Known conclusion; source support remains incomplete."),
    ]
    state = {"messages": messages, "research_plan": plan}
    updated = ResearchRoundGuardMiddleware().after_model(state, SimpleNamespace(context={"research_mode": True}))

    assert updated is not None
    delivered = updated["messages"][0].content
    assert "## Research status" in delivered
    assert "## Web evidence" in delivered
    assert "No web evidence citations were resolved" in delivered
    assert updated["messages"][0].additional_kwargs["research_finalizer"]["model_calls"] == 0
    assert updated["messages"][0].additional_kwargs["research_finalizer"]["input_chars"] > 0


def test_terminal_research_finalizer_bounds_evidence_context_and_runs_once() -> None:
    from types import SimpleNamespace

    from langchain_core.messages import AIMessage, ToolMessage

    from deerflow.agents.middlewares.research_round_guard import ResearchRoundGuardMiddleware
    from deerflow.community.web_evidence import build_web_evidence

    source = build_web_evidence("https://example.test/bounded", "Bounded", "A retained fact.")
    evidence_id = source["evidence"][0]["evidence_id"]
    plan = {
        "questions": [{"question": "Q", "status": "evidenced", "evidence_ids": [evidence_id], "gap": ""}],
        "round": 1,
        "max_rounds": 1,
        "stopped": True,
        "stop_reason": "max_rounds_reached",
    }
    state = {
        "messages": [
            ToolMessage(content="saved", name="web_fetch", tool_call_id="fetch", artifact={"web_evidence": source}),
            AIMessage(content="Final conclusion."),
        ],
        "research_plan": plan,
    }
    middleware = ResearchRoundGuardMiddleware()
    runtime = SimpleNamespace(context={"research_mode": True})
    first = middleware.after_model(state, runtime)
    assert first is not None
    marker = first["messages"][0].additional_kwargs["research_finalizer"]
    assert marker["model_calls"] == 0
    assert marker["evidence_count"] == 1
    assert marker["input_chars"] < 2000
    second = middleware.after_model({**state, "messages": [first["messages"][0]]}, runtime)
    assert second is None


def test_terminal_research_finalizer_degrades_to_status_when_evidence_reader_fails(monkeypatch) -> None:
    from types import SimpleNamespace

    from langchain_core.messages import AIMessage

    from deerflow.agents.middlewares import research_round_guard

    plan = {
        "questions": [{"question": "Q", "status": "insufficient", "evidence_ids": [], "gap": "missing"}],
        "round": 1,
        "max_rounds": 1,
        "stopped": True,
        "stop_reason": "max_rounds_reached",
    }
    monkeypatch.setattr(research_round_guard, "web_evidence_artifacts_from_messages", lambda _messages: (_ for _ in ()).throw(RuntimeError("fixture")))
    runtime = SimpleNamespace(context={"research_mode": True})
    updated = ResearchRoundGuardMiddleware().after_model({"messages": [AIMessage(content="partial")], "research_plan": plan}, runtime)

    assert updated is not None
    final = updated["messages"][0]
    assert "## Research status" in final.content
    assert "No web evidence citations were resolved" in final.content
    assert final.additional_kwargs["research_finalizer"]["error"] == "evidence_context_error:RuntimeError"


def test_terminal_research_finalizer_handles_length_cap_without_model_retry() -> None:
    from types import SimpleNamespace

    from langchain_core.messages import AIMessage

    plan = {
        "questions": [{"question": "Q", "status": "insufficient", "evidence_ids": [], "gap": "no source"}],
        "round": 1,
        "max_rounds": 1,
        "stopped": True,
        "stop_reason": "max_rounds_reached",
    }
    capped = AIMessage(content="", response_metadata={"finish_reason": "length"})
    updated = ResearchRoundGuardMiddleware().after_model(
        {"messages": [capped], "research_plan": plan},
        SimpleNamespace(context={"research_mode": True}),
    )

    assert updated is not None
    final = updated["messages"][0]
    assert "## Research status" in final.content
    assert "No web evidence citations were resolved" in final.content
    assert final.additional_kwargs["research_finalizer"]["model_calls"] == 0


def test_terminal_research_finalizer_runs_on_actual_agent_graph_with_simulated_model() -> None:
    from langchain.agents import AgentState, create_agent
    from langchain.tools import InjectedToolCallId
    from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
    from langchain_core.messages import AIMessage
    from pydantic import PrivateAttr

    class State(AgentState):
        research_plan: dict

    class SimulatedLengthModel(FakeMessagesListChatModel):
        _call_count: int = PrivateAttr(default=0)

        def bind_tools(self, tools, **kwargs):  # type: ignore[override]
            return self

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            self._call_count += 1
            return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)

    model = SimulatedLengthModel(responses=[AIMessage(content="", response_metadata={"finish_reason": "length"})])
    graph = create_agent(model=model, tools=[], middleware=[ResearchRoundGuardMiddleware()], state_schema=State)
    plan = {
        "questions": [{"question": "Q", "status": "insufficient", "evidence_ids": [], "gap": "missing"}],
        "round": 1,
        "max_rounds": 1,
        "stopped": True,
        "stop_reason": "max_rounds_reached",
    }
    result = graph.invoke(
        {"messages": [("user", "research")], "research_plan": plan},
        context={"research_mode": True, "thread_id": "finalizer-test", "run_id": "finalizer-test"},
    )

    # A terminal research plan is finalized before the model node.  The
    # deterministic finalizer must not depend on a provider call that can
    # consume the entire reasoning/output budget.
    assert model._call_count == 0
    assert "## Research status" in result["messages"][-1].content
    assert result["messages"][-1].additional_kwargs["research_finalizer"]["model_calls"] == 0


def test_nonterminal_research_graph_still_calls_model() -> None:
    from langchain.agents import AgentState, create_agent
    from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
    from langchain_core.messages import AIMessage
    from pydantic import PrivateAttr

    class State(AgentState):
        research_plan: dict

    class CountingModel(FakeMessagesListChatModel):
        _call_count: int = PrivateAttr(default=0)

        def bind_tools(self, tools, **kwargs):  # type: ignore[override]
            return self

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            self._call_count += 1
            return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)

    model = CountingModel(responses=[AIMessage(content="normal research answer")])
    graph = create_agent(model=model, tools=[], middleware=[ResearchRoundGuardMiddleware()], state_schema=State)
    plan = {
        "questions": [{"question": "Q", "status": "pending", "evidence_ids": [], "gap": ""}],
        "round": 0,
        "max_rounds": 6,
        "stopped": False,
        "stop_reason": None,
    }
    result = graph.invoke(
        {"messages": [("user", "research")], "research_plan": plan},
        context={"research_mode": True, "thread_id": "finalizer-nonterminal", "run_id": "finalizer-nonterminal"},
    )

    assert model._call_count == 1
    assert result["messages"][-1].content.startswith("normal research answer")
    assert "## Research status" in result["messages"][-1].content


def test_terminal_looking_questions_without_persisted_stop_still_reach_model() -> None:
    from langchain.agents import AgentState, create_agent
    from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
    from langchain_core.messages import AIMessage
    from pydantic import PrivateAttr

    class State(AgentState):
        research_plan: dict

    class CountingModel(FakeMessagesListChatModel):
        _call_count: int = PrivateAttr(default=0)

        def bind_tools(self, tools, **kwargs):  # type: ignore[override]
            return self

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            self._call_count += 1
            return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)

    model = CountingModel(responses=[AIMessage(content="associate latest fetch")])
    graph = create_agent(model=model, tools=[], middleware=[ResearchRoundGuardMiddleware()], state_schema=State)
    plan = {
        "questions": [{"question": "Q", "status": "evidenced", "evidence_ids": ["old-id"], "gap": ""}],
        "round": 1,
        "max_rounds": 6,
        "stopped": False,
        "stop_reason": None,
    }
    result = graph.invoke(
        {"messages": [("user", "associate")], "research_plan": plan},
        context={"research_mode": True, "thread_id": "finalizer-association", "run_id": "finalizer-association"},
    )

    assert model._call_count == 1
    assert result["messages"][-1].content.startswith("associate latest fetch")


def test_actual_graph_keeps_final_fetch_result_in_model_path_before_status_update() -> None:
    from typing import Annotated

    from langchain.agents import AgentState, create_agent
    from langchain.tools import InjectedToolCallId
    from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
    from langchain_core.messages import AIMessage, ToolMessage
    from langchain_core.tools import tool
    from langgraph.types import Command
    from pydantic import PrivateAttr

    from deerflow.community.web_evidence import build_web_evidence

    class State(AgentState):
        research_plan: dict

    source = build_web_evidence("https://example.test/final-fetch", "Final fetch", "Latest saved fact.")

    @tool("web_fetch")
    def simulated_fetch(tool_call_id: Annotated[str, InjectedToolCallId]):
        """Return one saved web artifact without network access."""
        return Command(update={"messages": [ToolMessage(content="saved fetch", name="web_fetch", tool_call_id=tool_call_id, artifact={"web_evidence": source})]})

    class TwoStepModel(FakeMessagesListChatModel):
        _call_count: int = PrivateAttr(default=0)

        def bind_tools(self, tools, **kwargs):  # type: ignore[override]
            return self

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            self._call_count += 1
            return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)

    model = TwoStepModel(
        responses=[
            AIMessage(content="", tool_calls=[{"name": "web_fetch", "args": {}, "id": "fetch-last"}]),
            AIMessage(content="Now I can associate the latest evidence."),
        ]
    )
    graph = create_agent(model=model, tools=[simulated_fetch], middleware=[ResearchRoundGuardMiddleware()], state_schema=State)
    plan = {"questions": [{"question": "Q", "status": "evidenced", "evidence_ids": [], "gap": ""}], "round": 0, "max_rounds": 2, "stopped": False, "stop_reason": None}
    result = graph.invoke({"messages": [("user", "fetch")], "research_plan": plan}, context={"research_mode": True, "research_max_rounds": 2})

    assert model._call_count == 2
    assert result["messages"][-1].content.startswith("Now I can associate")
    assert result["research_plan"]["stopped"] is False


def test_terminal_research_finalizer_does_not_auto_attach_unrelated_artifacts_or_run_in_chat() -> None:
    from types import SimpleNamespace

    from langchain_core.messages import AIMessage, ToolMessage

    from deerflow.community.web_evidence import build_web_evidence

    source = build_web_evidence("https://example.test/unrelated", "Unrelated", "Not linked to this question.")
    plan = {
        "questions": [{"question": "Q", "status": "insufficient", "evidence_ids": [], "gap": "missing"}],
        "round": 1,
        "max_rounds": 1,
        "stopped": True,
        "stop_reason": "max_rounds_reached",
    }
    state = {
        "messages": [
            ToolMessage(content="saved", name="task", tool_call_id="task-1", artifact={"web_evidence": source}),
            AIMessage(content="No verified conclusion."),
        ],
        "research_plan": plan,
    }
    middleware = ResearchRoundGuardMiddleware()
    research = middleware.after_model(state, SimpleNamespace(context={"research_mode": True}))
    ordinary = middleware.after_model(state, SimpleNamespace(context={"research_mode": False}))

    assert research is not None
    assert "No web evidence citations were resolved" in research["messages"][0].content
    assert source["evidence"][0]["evidence_id"] not in research["messages"][0].content
    assert ordinary is None


def test_nonterminal_final_answer_uses_plan_evidence_when_prose_omits_id() -> None:
    from types import SimpleNamespace

    from langchain_core.messages import AIMessage, ToolMessage

    from deerflow.agents.middlewares.research_round_guard import ResearchRoundGuardMiddleware
    from deerflow.community.web_evidence import build_web_evidence

    source = build_web_evidence("https://example.test/success", "Success", "A supported fact.")
    evidence_id = source["evidence"][0]["evidence_id"]
    state = {
        "messages": [
            ToolMessage(content="Fetched", name="web_fetch", tool_call_id="fetch-2", artifact={"web_evidence": source}),
            AIMessage(content="The answer is supported by the fetched source."),
        ],
        "research_plan": {
            "questions": [{"question": "Q", "status": "evidenced", "evidence_ids": [evidence_id], "gap": ""}],
            "round": 1,
            "max_rounds": 6,
            "stopped": False,
            "stop_reason": None,
        },
    }
    updated = ResearchRoundGuardMiddleware().after_model(state, SimpleNamespace(context={"research_mode": True}))

    assert updated is not None
    delivered = updated["messages"][0].content
    assert evidence_id in delivered
    assert "located: yes; supports_claim: unknown" in delivered


def test_research_appendix_skips_tool_call_messages_and_does_not_duplicate() -> None:
    from types import SimpleNamespace

    from langchain_core.messages import AIMessage

    from deerflow.agents.middlewares.research_round_guard import ResearchRoundGuardMiddleware

    middleware = ResearchRoundGuardMiddleware()
    plan = {"questions": [], "round": 0, "max_rounds": 6, "stopped": False, "stop_reason": None}
    tool_call = AIMessage(content="", tool_calls=[{"name": "web_fetch", "args": {"url": "https://example.test"}, "id": "call-1"}])
    assert middleware.after_model({"messages": [tool_call], "research_plan": plan}, SimpleNamespace(context={"research_mode": True})) is None

    already = AIMessage(content="Final\n\n## Web evidence\nExisting appendix")
    assert middleware.after_model({"messages": [already], "research_plan": plan}, SimpleNamespace(context={"research_mode": True})) is None


def test_unmapped_e_label_is_explicitly_missing_from_final_appendix() -> None:
    from types import SimpleNamespace

    from langchain_core.messages import AIMessage

    from deerflow.agents.middlewares.research_round_guard import ResearchRoundGuardMiddleware

    plan = {"questions": [{"question": "Q", "status": "insufficient", "evidence_ids": [], "gap": "missing"}], "round": 1, "max_rounds": 1, "stopped": False, "stop_reason": None}
    updated = ResearchRoundGuardMiddleware().after_model(
        {"messages": [AIMessage(content="Conclusion [E1].")], "research_plan": plan},
        SimpleNamespace(context={"research_mode": True}),
    )

    assert updated is not None
    assert "No web evidence citations were resolved" in updated["messages"][0].content


def test_subagent_cited_id_is_forwarded_into_task_artifact() -> None:
    from deerflow.community.web_evidence import build_web_evidence
    from deerflow.tools.builtins.task_tool import _task_result_command

    source = build_web_evidence("https://example.test/cited", "Cited", "A cited fact.")
    evidence_id = source["evidence"][0]["evidence_id"]
    message = _task_result_command(
        tool_call_id="task-cited",
        status="completed",
        result=f"The child cites [{evidence_id}].",
        source_messages=[{"type": "tool", "name": "web_fetch", "artifact": {"web_evidence": source}}],
    ).update["messages"][0]

    assert message.artifact["web_evidence"]["sources"][0]["evidence"][0]["evidence_id"] == evidence_id


def test_toolnode_graph_carries_web_artifact_into_research_report() -> None:
    from typing import TypedDict

    from langchain.tools import InjectedToolCallId, tool
    from langchain_core.messages import AIMessage, ToolMessage
    from langgraph.graph import END, START, StateGraph
    from langgraph.graph.message import add_messages
    from langgraph.prebuilt import ToolNode
    from langgraph.types import Command

    from deerflow.community.web_evidence import build_web_evidence
    from deerflow.tools.builtins.research_update_tool import research_update

    source = build_web_evidence("https://example.test/graph", "Graph", "A graph-routed fact.")
    evidence_id = source["evidence"][0]["evidence_id"]

    @tool("simulated_task")
    def simulated_task(tool_call_id: Annotated[str, InjectedToolCallId]):
        """Return a child web artifact through the real ToolNode path."""
        return Command(
            update={
                "messages": [
                    ToolMessage(
                        content="Child fetched a source.",
                        name="task",
                        tool_call_id=tool_call_id,
                        artifact={"web_evidence": source},
                    )
                ]
            }
        )

    Context = TypedDict("Context", {"research_mode": bool, "research_max_rounds": int})
    State = TypedDict("State", {"messages": Annotated[list, add_messages], "research_plan": Annotated[dict | None, merge_research_plans]})

    graph = StateGraph(State, context_schema=Context)
    graph.add_node("tools", ToolNode([simulated_task, research_update]))
    graph.add_edge(START, "tools")
    graph.add_edge("tools", END)
    compiled = graph.compile()

    first = compiled.invoke(
        {
            "messages": [AIMessage(content="", tool_calls=[{"name": "simulated_task", "args": {}, "id": "task-graph", "type": "tool_call"}])],
            "research_plan": None,
        },
        context={"research_mode": True, "research_max_rounds": 2},
    )
    second = compiled.invoke(
        {
            **first,
            "messages": [
                *first["messages"],
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "research_update",
                            "args": {
                                "questions": [
                                    {
                                        "question": "What fact was fetched?",
                                        "status": "evidenced",
                                        "evidence_ids": [evidence_id],
                                        "gap": "",
                                    }
                                ]
                            },
                            "id": "research-graph",
                            "type": "tool_call",
                        }
                    ],
                )
            ],
        },
        context={"research_mode": True, "research_max_rounds": 2},
    )

    result_message = second["messages"][-1]
    assert second["research_plan"]["stopped"] is True
    assert evidence_id in second["research_plan"]["questions"][0]["evidence_ids"]
    assert source["snapshot_id"] in result_message.content
    assert "located: yes; supports_claim: unknown" in result_message.content


def test_research_update_model_schema_exposes_only_json_business_fields() -> None:
    from deerflow.tools.builtins.research_update_tool import research_update

    # ``tool_call_schema`` is the model-visible schema; ``args_schema`` also
    # contains framework-injected runtime fields by design.
    schema = research_update.tool_call_schema.model_json_schema()
    assert set(schema["properties"]) == {"questions", "max_rounds", "advance_round"}
    assert "runtime" not in schema["properties"]
    assert "BaseStore" not in repr(schema)
    question_schema = schema["$defs"]["ResearchQuestionUpdate"]
    assert set(question_schema["properties"]["status"]["enum"]) == {
        "pending",
        "evidenced",
        "conflict",
        "insufficient",
    }
    assert "registered short ref" in question_schema["properties"]["evidence_ids"]["description"]
    assert "web-evidence-* ID" in question_schema["properties"]["evidence_ids"]["description"]


def test_research_update_invalid_status_returns_actionable_tool_error() -> None:
    from types import SimpleNamespace

    from deerflow.tools.builtins.research_update_tool import research_update

    runtime = SimpleNamespace(context={"research_mode": True}, state={"messages": []})
    result = research_update.func(
        runtime,
        [{"question": "Q", "status": "in_progress", "evidence_ids": [], "gap": ""}],
        tool_call_id="call-invalid-status",
    )
    message = result.update["messages"][0]
    assert message.tool_call_id == "call-invalid-status"
    assert "Allowed statuses: pending, evidenced, conflict, insufficient" in message.content


def test_invalid_alias_returns_bounded_real_evidence_index_then_valid_update() -> None:
    from types import SimpleNamespace

    from langchain_core.messages import ToolMessage

    from deerflow.community.web_evidence import build_web_evidence
    from deerflow.tools.builtins.research_update_tool import research_update

    source = build_web_evidence("https://example.test/real", "Real source", "A short original fact.")
    evidence_id = source["evidence"][0]["evidence_id"]
    runtime = SimpleNamespace(
        context={"research_mode": True, "research_max_rounds": 1},
        state={
            "research_plan": {
                "questions": [{"question": "Q", "status": "pending", "evidence_ids": [], "gap": "need source"}],
                "round": 1,
                "max_rounds": 1,
                "stopped": True,
                "stop_reason": "max_rounds_reached",
            },
            "messages": [ToolMessage(content="source", name="web_fetch", tool_call_id="fetch", artifact={"web_evidence": source})],
        },
    )

    rejected = research_update.func(runtime, [{"question": "Q", "status": "evidenced", "evidence_ids": ["E1"], "gap": ""}], tool_call_id="bad")
    error = rejected.update["messages"][0].content
    assert "E1" in error and evidence_id in error and "Submit research_update again" in error
    assert len(error) < 2500

    accepted = research_update.func(runtime, [{"question": "Q", "status": "evidenced", "evidence_ids": [evidence_id], "gap": ""}], tool_call_id="good")
    plan = accepted.update["research_plan"]
    assert plan["stopped"] is True
    assert plan["questions"][0]["evidence_ids"] == [evidence_id]
    assert evidence_id in accepted.update["messages"][0].content


def test_concurrent_graph_writes_merge_research_plan_without_invalid_update() -> None:
    from typing import TypedDict

    from langgraph.graph import END, START, StateGraph

    State = TypedDict("State", {"research_plan": Annotated[dict | None, merge_research_plans]})

    base = create_research_plan(["Q1", "Q2"], max_rounds=3)

    def first(_state):
        return {"research_plan": {**base, "round": 1, "questions": [{**base["questions"][0], "status": "evidenced", "evidence_ids": ["e1"]}]}}

    def second(_state):
        return {"research_plan": {**base, "round": 2, "questions": [{**base["questions"][1], "status": "conflict", "evidence_ids": ["e2"], "gap": "sources disagree"}]}}

    graph = StateGraph(State)
    graph.add_node("first", first)
    graph.add_node("second", second)
    graph.add_edge(START, "first")
    graph.add_edge(START, "second")
    graph.add_edge("first", END)
    graph.add_edge("second", END)
    result = graph.compile().invoke({"research_plan": base})

    plan = result["research_plan"]
    assert plan["round"] == 2
    assert {item["question"] for item in plan["questions"]} == {"Q1", "Q2"}
    assert {item["status"] for item in plan["questions"]} == {"evidenced", "conflict"}
    assert plan["stopped"] is False


def test_tool_node_parallel_commands_merge_research_plan() -> None:
    from typing import Annotated, TypedDict

    from langchain_core.messages import AIMessage, AnyMessage, ToolMessage
    from langchain_core.tools import tool
    from langgraph.graph import END, START, StateGraph
    from langgraph.graph.message import add_messages
    from langgraph.prebuilt import ToolNode
    from langgraph.types import Command

    base = create_research_plan(["Q1", "Q2"], max_rounds=3)

    @tool
    def fetch_first(tool_call_id: Annotated[str, InjectedToolCallId]):
        """Return the first simulated fetch result."""
        return Command(update={"research_plan": {**base, "round": 1, "questions": [{**base["questions"][0], "status": "evidenced", "evidence_ids": ["e1"]}]}, "messages": [ToolMessage("first", tool_call_id=tool_call_id)]})

    @tool
    def fetch_second(tool_call_id: Annotated[str, InjectedToolCallId]):
        """Return the second simulated fetch result."""
        return Command(update={"research_plan": {**base, "round": 2, "questions": [{**base["questions"][1], "status": "conflict", "evidence_ids": ["e2"], "gap": "sources disagree"}]}, "messages": [ToolMessage("second", tool_call_id=tool_call_id)]})

    State = TypedDict("State", {"messages": Annotated[list[AnyMessage], add_messages], "research_plan": Annotated[dict | None, merge_research_plans]})
    graph = StateGraph(State)
    graph.add_node("tools", ToolNode([fetch_first, fetch_second]))
    graph.add_edge(START, "tools")
    graph.add_edge("tools", END)
    initial = AIMessage(
        content="",
        tool_calls=[
            {"name": "fetch_first", "args": {}, "id": "call-1", "type": "tool_call"},
            {"name": "fetch_second", "args": {}, "id": "call-2", "type": "tool_call"},
        ],
    )
    result = graph.compile().invoke({"messages": [initial], "research_plan": base})
    plan = result["research_plan"]
    assert plan["round"] == 2
    assert {item["question"] for item in plan["questions"]} == {"Q1", "Q2"}


def test_research_update_cannot_raise_configured_budget() -> None:
    from types import SimpleNamespace

    from deerflow.tools.builtins.research_update_tool import research_update

    runtime = SimpleNamespace(context={"research_mode": True, "research_max_rounds": 2}, state={"messages": []})
    command = research_update.func(
        runtime,
        [{"question": "Q", "status": "pending", "evidence_ids": [], "gap": ""}],
        max_rounds=20,
    )
    assert command.update["research_plan"]["max_rounds"] == 2


def test_research_update_cannot_lower_user_configured_budget() -> None:
    """The model's compatibility argument must not lower the user limit."""
    from types import SimpleNamespace

    from deerflow.tools.builtins.research_update_tool import research_update

    runtime = SimpleNamespace(context={"research_mode": True, "research_max_rounds": 6}, state={"messages": []})
    command = research_update.func(
        runtime,
        [{"question": "Q", "status": "pending", "evidence_ids": [], "gap": ""}],
        max_rounds=4,
    )
    assert command.update["research_plan"]["max_rounds"] == 6


def test_research_update_preserves_user_limit_when_resuming_plan() -> None:
    """A resumed plan is normalized to the current request limit without resetting use."""
    from types import SimpleNamespace

    from deerflow.tools.builtins.research_update_tool import research_update

    runtime = SimpleNamespace(
        context={"research_mode": True, "research_max_rounds": 6},
        state={
            "messages": [],
            "research_plan": {
                "questions": [{"question": "Q", "status": "pending", "evidence_ids": [], "gap": ""}],
                "round": 2,
                "max_rounds": 4,
                "stopped": False,
                "stop_reason": None,
            },
        },
    )
    command = research_update.func(
        runtime,
        [{"question": "Q", "status": "pending", "evidence_ids": [], "gap": ""}],
        max_rounds=1,
    )
    plan = command.update["research_plan"]
    assert plan["max_rounds"] == 6
    assert plan["round"] == 2


def test_research_guard_uses_request_limit_for_legacy_checkpoint() -> None:
    from types import SimpleNamespace

    from langchain_core.messages import ToolMessage

    from deerflow.agents.middlewares.research_round_guard import ResearchRoundGuardMiddleware

    request = SimpleNamespace(
        runtime=SimpleNamespace(context={"research_mode": True, "research_max_rounds": 6}, state={}),
        state={
            "research_plan": {
                "questions": [],
                "round": 4,
                "max_rounds": 4,
                "stopped": False,
                "stop_reason": None,
            }
        },
        tool_call={"name": "web_fetch", "id": "legacy"},
    )

    result = ResearchRoundGuardMiddleware._run_and_record(
        request,
        lambda call: ToolMessage(content="ok", name="web_fetch", tool_call_id=call.tool_call["id"]),
    )
    assert result.update["research_plan"]["max_rounds"] == 6
    assert result.update["research_plan"]["round"] == 5


def test_research_plan_reducer_is_monotonic_and_unions_evidence() -> None:
    left = {
        "questions": [{"question": "Q", "status": "evidenced", "evidence_ids": ["e1"], "gap": ""}],
        "round": 1,
        "max_rounds": 3,
        "stopped": True,
        "stop_reason": "all_questions_evidenced",
    }
    right = {
        "questions": [{"question": "Q", "status": "conflict", "evidence_ids": ["e2"], "gap": "sources disagree"}],
        "round": 2,
        "max_rounds": 3,
        "stopped": False,
        "stop_reason": None,
    }
    merged = merge_research_plans(left, right)
    assert merged is not None
    assert merged["round"] == 2
    assert merged["stopped"] is True
    assert merged["stop_reason"] == "all_questions_evidenced"
    assert merged["questions"][0]["status"] == "conflict"
    assert merged["questions"][0]["evidence_ids"] == ["e1", "e2"]
    assert "sources disagree" in merged["questions"][0]["gap"]


def test_thread_state_declares_research_plan_reducer() -> None:
    from typing import get_args, get_type_hints

    from deerflow.agents.thread_state import ThreadState

    annotation = get_type_hints(ThreadState, include_extras=True)["research_plan"]
    assert merge_research_plans in get_args(annotation)[1:]


def test_research_update_is_only_registered_for_research_mode() -> None:
    from deerflow.tools.tools import get_available_tools

    ordinary = {tool.name for tool in get_available_tools(include_mcp=False, research_mode=False)}
    research = {tool.name for tool in get_available_tools(include_mcp=False, research_mode=True)}
    assert "research_update" not in ordinary
    assert "research_update" in research


def test_research_update_never_consumes_round_even_when_legacy_flag_is_true() -> None:
    from types import SimpleNamespace

    from deerflow.tools.builtins.research_update_tool import research_update

    runtime = SimpleNamespace(context={"research_mode": True}, state={"messages": []})
    command = research_update.func(
        runtime,
        [{"question": "Q", "status": "pending", "evidence_ids": [], "gap": ""}],
        max_rounds=2,
        advance_round=True,
    )
    assert command.update["research_plan"]["round"] == 0


def test_stopped_update_includes_report_for_graceful_completion() -> None:
    from types import SimpleNamespace

    from deerflow.tools.builtins.research_update_tool import research_update

    runtime = SimpleNamespace(context={"research_mode": True}, state={"messages": []})
    command = research_update.func(
        runtime,
        [{"question": "Q", "status": "pending", "evidence_ids": [], "gap": ""}],
        max_rounds=1,
    )
    plan = command.update["research_plan"]
    plan = consume_research_round(plan)
    runtime.state["research_plan"] = plan
    stopped = research_update.func(
        runtime,
        [{"question": "Q", "status": "pending", "evidence_ids": [], "gap": ""}],
    )
    assert "Research status" in stopped.update["messages"][0].content


def test_research_update_accepts_final_evidence_after_limit() -> None:
    from types import SimpleNamespace

    from langchain_core.messages import ToolMessage

    from deerflow.community.web_evidence import build_web_evidence
    from deerflow.tools.builtins.research_update_tool import research_update

    source = build_web_evidence("https://example.test/final", "Final", "Final fact.")
    evidence_id = source["evidence"][0]["evidence_id"]
    runtime = SimpleNamespace(
        context={"research_mode": True, "research_max_rounds": 1},
        state={"messages": [ToolMessage(content="Fetched", name="web_fetch", tool_call_id="f", artifact={"web_evidence": source})]},
    )
    plan = create_research_plan(["Q"], max_rounds=1)
    runtime.state["research_plan"] = consume_research_round(plan)
    result = research_update.func(runtime, [{"question": "Q", "status": "evidenced", "evidence_ids": [evidence_id], "gap": ""}])

    assert result.update["research_plan"]["questions"][0]["evidence_ids"] == [evidence_id]
    assert result.update["research_plan"]["questions"][0]["status"] == "evidenced"


def test_main_and_child_requests_share_one_atomic_budget() -> None:
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier, Lock
    from types import SimpleNamespace

    from langchain_core.messages import ToolMessage
    from deerflow.agents.research_workflow import ResearchBudget
    from deerflow.runtime.context_keys import RESEARCH_BUDGET_CONTEXT_KEY

    budget = ResearchBudget(max_rounds=1)
    context = {"research_mode": True, RESEARCH_BUDGET_CONTEXT_KEY: budget}
    plan = create_research_plan(["Q"], max_rounds=1)
    barrier = Barrier(2)
    calls = []
    calls_lock = Lock()

    def handler(request):
        with calls_lock:
            calls.append(request.tool_call["id"])
        return ToolMessage(content="ok", name="web_fetch", tool_call_id=request.tool_call["id"])

    def invoke(call_id):
        barrier.wait(timeout=2)
        request = SimpleNamespace(runtime=SimpleNamespace(context=context, state={}), state={"research_plan": plan}, tool_call={"name": "web_fetch", "id": call_id})
        return ResearchRoundGuardMiddleware._run_and_record(request, handler)

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(invoke, ["main", "child"]))

    assert budget.used == 1
    assert len(calls) == 1
    assert sum(hasattr(result, "update") for result in results) == 2


def test_failed_network_dispatch_consumes_budget_and_retry_is_rejected() -> None:
    from types import SimpleNamespace

    from deerflow.agents.research_workflow import ResearchBudget
    from deerflow.runtime.context_keys import RESEARCH_BUDGET_CONTEXT_KEY

    budget = ResearchBudget(max_rounds=1)
    context = {"research_mode": True, RESEARCH_BUDGET_CONTEXT_KEY: budget}
    plan = create_research_plan(["Q"], max_rounds=1)
    request = SimpleNamespace(runtime=SimpleNamespace(context=context, state={}), state={"research_plan": plan}, tool_call={"name": "web_fetch", "id": "failed"})

    def failing_handler(_request):
        raise RuntimeError("simulated transport failure")

    with pytest.raises(RuntimeError, match="simulated transport failure"):
        ResearchRoundGuardMiddleware._run_and_record(request, failing_handler)
    assert budget.used == 1
    retry = ResearchRoundGuardMiddleware._run_and_record(
        SimpleNamespace(runtime=SimpleNamespace(context=context, state={}), state={"research_plan": plan}, tool_call={"name": "web_fetch", "id": "retry"}),
        lambda _request: pytest.fail("retry must not reach the network handler"),
    )
    assert "stopped" in retry.update["messages"][0].content


def test_sqlite_checkpoint_restores_research_plan_after_process_rebuild(tmp_path) -> None:
    from typing import TypedDict

    from langgraph.checkpoint.sqlite import SqliteSaver
    from langgraph.graph import END, START, StateGraph

    class State(TypedDict):
        research_plan: dict

    first = consume_research_round(create_research_plan(["Q"], max_rounds=2))

    def save_node(state):
        return {"research_plan": state["research_plan"]}

    builder = StateGraph(State)
    builder.add_node("save", save_node)
    builder.add_edge(START, "save")
    builder.add_edge("save", END)
    db_path = tmp_path / "research-checkpoint.sqlite"
    config = {"configurable": {"thread_id": "isolated-research-thread"}}
    with SqliteSaver.from_conn_string(str(db_path)) as saver:
        saver.setup()
        builder.compile(checkpointer=saver).invoke({"research_plan": first}, config)

    with SqliteSaver.from_conn_string(str(db_path)) as rebuilt_saver:
        rebuilt_saver.setup()
        restored = builder.compile(checkpointer=rebuilt_saver).get_state(config).values["research_plan"]
        assert restored["round"] == 1
        resumed = consume_research_round(restored)
        builder.compile(checkpointer=rebuilt_saver).invoke({"research_plan": resumed}, config)
        exhausted = builder.compile(checkpointer=rebuilt_saver).get_state(config).values["research_plan"]
        assert exhausted["round"] == 2

        from types import SimpleNamespace

        from deerflow.agents.research_workflow import ResearchBudget
        from deerflow.runtime.context_keys import RESEARCH_BUDGET_CONTEXT_KEY

        budget = ResearchBudget(max_rounds=2, used=exhausted["round"])
        request = SimpleNamespace(
            runtime=SimpleNamespace(context={"research_mode": True, RESEARCH_BUDGET_CONTEXT_KEY: budget}, state={}),
            state={"research_plan": exhausted},
            tool_call={"name": "web_fetch", "id": "after-restore"},
        )
        blocked = ResearchRoundGuardMiddleware._run_and_record(request, lambda _request: pytest.fail("restored exhausted budget must block"))
        assert "stopped" in blocked.update["messages"][0].content
