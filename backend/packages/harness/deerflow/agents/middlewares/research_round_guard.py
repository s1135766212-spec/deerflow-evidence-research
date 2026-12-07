"""Deterministic stop gate for opt-in technical research follow-ups."""

from __future__ import annotations

import copy
import json
from collections.abc import Awaitable, Callable
from dataclasses import replace
from typing import override

from langchain.agents import AgentState
from langchain.agents.middleware import AgentMiddleware, hook_config
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.prebuilt.tool_node import ToolCallRequest
from langgraph.types import Command

from deerflow.agents.research_workflow import ResearchBudget, consume_research_round, create_research_plan, render_research_report
from deerflow.community.web_evidence import render_evidence_appendix, validate_evidence_citations, web_evidence_artifacts_from_messages
from deerflow.runtime.context_keys import RESEARCH_BUDGET_CONTEXT_KEY

_RESEARCH_FETCH_TOOLS = frozenset({"web_search", "web_fetch"})
_FINALIZER_MAX_EVIDENCE = 32
_FINALIZER_EXCERPT_CHARS = 320
_FINALIZER_QUESTION_CHARS = 320
_FINALIZER_GAP_CHARS = 320


def _bounded_finalizer_context(plan: dict, artifacts: list[dict]) -> tuple[list[dict], int]:
    """Build a small, ID-preserving context for deterministic terminal delivery.

    The terminal path must not re-submit the complete message history or every
    saved source.  Only evidence IDs already attached to the research plan are
    eligible; an ID's presence is still treated as location evidence, not proof
    of semantic support.
    """
    wanted = {
        evidence_id
        for question in plan.get("questions", [])
        if isinstance(question, dict)
        for evidence_id in question.get("evidence_ids", [])
        if isinstance(evidence_id, str)
    }
    selected: list[dict] = []
    seen: set[str] = set()
    for source in artifacts:
        if not isinstance(source, dict):
            continue
        evidence = []
        for record in source.get("evidence", []):
            if not isinstance(record, dict):
                continue
            evidence_id = record.get("evidence_id")
            if evidence_id not in wanted or evidence_id in seen:
                continue
            seen.add(evidence_id)
            evidence.append(
                {
                    "evidence_id": evidence_id,
                    "snapshot_id": record.get("snapshot_id") or source.get("snapshot_id"),
                    "start": record.get("start"),
                    "end": record.get("end"),
                    "excerpt": " ".join(str(record.get("excerpt") or "").split())[:_FINALIZER_EXCERPT_CHARS],
                }
            )
            if len(seen) >= _FINALIZER_MAX_EVIDENCE:
                break
        if evidence:
            selected.append({"url": source.get("url"), "title": source.get("title"), "snapshot_id": source.get("snapshot_id"), "evidence": evidence})
        if len(seen) >= _FINALIZER_MAX_EVIDENCE:
            break
    questions: list[dict] = []
    for question in plan.get("questions", []):
        if not isinstance(question, dict):
            continue
        questions.append(
            {
                "question": str(question.get("question") or "")[:_FINALIZER_QUESTION_CHARS],
                "status": question.get("status"),
                "evidence_ids": [item for item in question.get("evidence_ids", []) if isinstance(item, str)],
                "gap": str(question.get("gap") or "")[:_FINALIZER_GAP_CHARS],
            }
        )
    context = {
        "questions": questions,
        "evidence": selected,
        "known_gaps": [q["gap"] for q in questions if q.get("gap")],
    }
    return selected, len(json.dumps(context, ensure_ascii=False, separators=(",", ":")))


class ResearchRoundGuardMiddleware(AgentMiddleware[AgentState]):
    """Reject further web research after the persisted plan reaches a terminal state."""

    @staticmethod
    def _configured_limit(request: ToolCallRequest, fallback: int = 2) -> int:
        context = getattr(request.runtime, "context", {}) if request.runtime is not None else {}
        raw_limit = context.get("research_max_rounds", fallback) if isinstance(context, dict) else fallback
        try:
            return max(1, min(int(raw_limit), 20))
        except (TypeError, ValueError):
            return max(1, min(int(fallback), 20))

    @staticmethod
    def _blocked(request: ToolCallRequest) -> ToolMessage | None:
        plan = (request.state or {}).get("research_plan")
        tool_name = str(request.tool_call.get("name") or "")
        if tool_name not in _RESEARCH_FETCH_TOOLS:
            return None
        context = getattr(request.runtime, "context", {}) if request.runtime is not None else {}
        budget = context.get(RESEARCH_BUDGET_CONTEXT_KEY) if isinstance(context, dict) else None
        budget_exhausted = isinstance(budget, ResearchBudget) and budget.exhausted()
        configured_limit = ResearchRoundGuardMiddleware._configured_limit(request, int(plan.get("max_rounds", 2)) if isinstance(plan, dict) else 2)
        if not isinstance(plan, dict) and not budget_exhausted:
            return None
        elif budget_exhausted or (isinstance(plan, dict) and (plan.get("stopped") is True or int(plan.get("round", 0)) >= configured_limit)):
            reason = "Research follow-up stopped by the persisted round limit; report known conclusions and unresolved questions."
        else:
            return None
        return ToolMessage(
            content=reason,
            name=tool_name,
            tool_call_id=str(request.tool_call.get("id") or "research-stop"),
            status="error",
        )

    @staticmethod
    def _consume(plan: dict | None) -> dict | None:
        if not isinstance(plan, dict):
            return None
        return consume_research_round(plan)

    @classmethod
    def _budget(cls, request: ToolCallRequest, plan: dict | None) -> ResearchBudget:
        context = getattr(request.runtime, "context", {}) if request.runtime is not None else {}
        if isinstance(context, dict):
            existing = context.get(RESEARCH_BUDGET_CONTEXT_KEY)
            if isinstance(existing, ResearchBudget):
                if "research_max_rounds" in context:
                    existing.max_rounds = cls._configured_limit(request, existing.max_rounds)
                return existing
        max_rounds = cls._configured_limit(request, int(plan.get("max_rounds", 2)) if isinstance(plan, dict) else 2)
        used = int(plan.get("round", 0)) if isinstance(plan, dict) else 0
        budget = ResearchBudget(max_rounds=max(1, min(max_rounds, 20)), used=max(0, used))
        if isinstance(context, dict):
            context[RESEARCH_BUDGET_CONTEXT_KEY] = budget
        return budget

    @staticmethod
    def _initial_plan(request: ToolCallRequest) -> dict:
        return create_research_plan([], max_rounds=ResearchRoundGuardMiddleware._configured_limit(request))

    @staticmethod
    def _with_plan(request: ToolCallRequest, plan: dict) -> ToolCallRequest:
        try:
            return replace(request, runtime=replace(request.runtime, state={**request.state, "research_plan": plan}))
        except TypeError:
            runtime = copy.copy(request.runtime)
            runtime.state = {**request.state, "research_plan": plan}
            updated = copy.copy(request)
            updated.runtime = runtime
            return updated

    @staticmethod
    def _is_terminal_plan(plan: dict) -> bool:
        # Only the persisted stop marker is authoritative.  A plan may contain
        # terminal-looking question statuses while the most recent fetch has
        # not yet been associated through research_update; allowing a jump here
        # would discard that association opportunity.
        return plan.get("stopped") is True

    @classmethod
    def _terminal_message(cls, state: AgentState, plan: dict) -> AIMessage:
        messages = list(state.get("messages", [])) if isinstance(state, dict) else []
        serialized = [{"type": getattr(item, "type", None), "artifact": getattr(item, "artifact", None)} for item in messages]
        finalizer_error: str | None = None
        try:
            artifacts = web_evidence_artifacts_from_messages(serialized)
            bounded_artifacts, input_chars = _bounded_finalizer_context(plan, artifacts)
        except Exception as exc:  # noqa: BLE001 - terminal delivery must never reopen the agent loop
            artifacts = []
            bounded_artifacts = []
            input_chars = len(json.dumps({"questions": plan.get("questions", [])}, ensure_ascii=False, separators=(",", ":")))
            finalizer_error = f"evidence_context_error:{type(exc).__name__}"
        report = render_research_report(plan)
        try:
            verdict = validate_evidence_citations(report, artifacts)
            appendix = render_evidence_appendix(verdict)
        except Exception as exc:  # noqa: BLE001 - preserve a deterministic status report
            finalizer_error = f"evidence_validation_error:{type(exc).__name__}"
            appendix = render_evidence_appendix({"resolved_records": [], "unknown": [], "invalid": []})
        content = (
            "## Research report status\n"
            "研究报告未完成：本次收尾未生成新的模型结论，以下仅为可验证的研究状态、证据清单和资料缺口。\n\n"
            f"{report}\n\n{appendix}"
        )
        metadata = {
            "research_finalizer": {
                "mode": "deterministic_terminal",
                "model_calls": 0,
                "input_chars": input_chars,
                "evidence_count": sum(len(source.get("evidence", [])) for source in bounded_artifacts),
            }
        }
        if finalizer_error:
            metadata["research_finalizer"]["error"] = finalizer_error
        return AIMessage(content=content, additional_kwargs=metadata)

    @hook_config(can_jump_to=["end"])
    def before_model(self, state: AgentState, runtime: object) -> dict | None:
        """Finish terminal research before invoking a potentially long-thinking model.

        This is deliberately deterministic and makes zero provider calls.  The
        persisted plan and saved evidence remain authoritative; no new network
        or delegation tool can be opened from this path.
        """
        context = getattr(runtime, "context", {}) if runtime is not None else {}
        plan = state.get("research_plan") if isinstance(state, dict) else None
        if not isinstance(context, dict) or context.get("research_mode") is not True or not isinstance(plan, dict):
            return None
        if context.get("research_finalizer_done") is True or not self._is_terminal_plan(plan):
            return None
        # A successful early completion still needs the model's conclusion.
        # The deterministic short-circuit is reserved for budget/error stops;
        # after_model will append the validated status and evidence appendix.
        if plan.get("stop_reason") == "all_questions_evidenced":
            return None
        context["research_finalizer_done"] = True
        return {"messages": [self._terminal_message(state, plan)], "jump_to": "end"}

    @override
    def after_model(self, state: AgentState, runtime: object) -> dict | None:
        """Make the terminal research evidence appendix part of the visible answer.

        ``research_update`` returns an appendix as a tool result, but the model
        may omit that tool text from its final answer.  At the terminal state,
        append a deterministic report/appendix to the lead AI message after the
        model call; this does not alter any subsequent model input.
        """
        context = getattr(runtime, "context", {}) if runtime is not None else {}
        plan = state.get("research_plan") if isinstance(state, dict) else None
        if not isinstance(context, dict) or context.get("research_mode") is not True or not isinstance(plan, dict):
            return None
        if context.get("research_finalizer_done") is True:
            return None
        messages = list(state.get("messages", [])) if isinstance(state, dict) else []
        last_ai = next((item for item in reversed(messages) if isinstance(item, AIMessage) and not item.tool_calls), None)
        if last_ai is None:
            return None
        serialized = [{"type": getattr(item, "type", None), "artifact": getattr(item, "artifact", None)} for item in messages]
        finalizer_error: str | None = None
        try:
            artifacts = web_evidence_artifacts_from_messages(serialized)
            bounded_artifacts, finalizer_input_chars = _bounded_finalizer_context(plan, artifacts)
        except Exception as exc:  # noqa: BLE001 - terminal delivery must degrade safely
            artifacts = []
            bounded_artifacts = []
            finalizer_input_chars = len(json.dumps({"questions": plan.get("questions", [])}, ensure_ascii=False, separators=(",", ":")))
            finalizer_error = f"evidence_context_error:{type(exc).__name__}"
        # Include the structured plan in the validation text.  This preserves
        # valid IDs when the model's prose omitted them, while E1/E2-style
        # aliases remain unresolved.
        report = render_research_report(plan)
        # Validate against the persisted artifacts (including snapshots), while
        # the bounded projection above is the only terminal context counted and
        # exposed by this finalizer.
        try:
            verdict = validate_evidence_citations(f"{last_ai.content}\n\n{report}", artifacts)
            appendix = render_evidence_appendix(verdict)
        except Exception as exc:  # noqa: BLE001 - terminal delivery must degrade safely
            finalizer_error = f"evidence_validation_error:{type(exc).__name__}"
            appendix = render_evidence_appendix({"resolved_records": [], "unknown": [], "invalid": []})
        if not appendix or "## Web evidence" in str(last_ai.content or ""):
            return None
        content = f"{last_ai.content}\n\n{render_research_report(plan)}\n\n{appendix}"
        metadata = dict(last_ai.additional_kwargs or {})
        metadata["research_finalizer"] = {
            "mode": "deterministic",
            "model_calls": 0,
            "input_chars": finalizer_input_chars,
            "evidence_count": sum(len(source.get("evidence", [])) for source in bounded_artifacts),
        }
        if finalizer_error:
            metadata["research_finalizer"]["error"] = finalizer_error
        context["research_finalizer_done"] = True
        return {"messages": [last_ai.model_copy(update={"content": content, "additional_kwargs": metadata})]}

    @classmethod
    def _run_and_record(cls, request: ToolCallRequest, handler: Callable[[ToolCallRequest], ToolMessage | Command]) -> ToolMessage | Command:
        tool_name = str(request.tool_call.get("name") or "")
        if tool_name not in _RESEARCH_FETCH_TOOLS:
            return handler(request)
        blocked = cls._blocked(request)
        if blocked is not None:
            plan = request.state.get("research_plan") if isinstance(request.state, dict) else None
            context = getattr(request.runtime, "context", {}) if request.runtime is not None else {}
            budget = context.get(RESEARCH_BUDGET_CONTEXT_KEY) if isinstance(context, dict) else None
            if isinstance(budget, ResearchBudget) and budget.exhausted():
                terminal = cls._consume(plan if isinstance(plan, dict) else cls._initial_plan(request))
                return Command(update={"research_plan": terminal, "messages": [blocked]})
            if isinstance(plan, dict) and plan.get("round", 0) >= plan.get("max_rounds", 0):
                return Command(update={"research_plan": cls._consume(plan), "messages": [blocked]})
            return blocked
        existing_plan = request.state.get("research_plan") if isinstance(request.state, dict) else None
        plan = existing_plan if isinstance(existing_plan, dict) else cls._initial_plan(request)
        context = getattr(request.runtime, "context", {}) if request.runtime is not None else {}
        if isinstance(plan, dict) and isinstance(context, dict) and "research_max_rounds" in context:
            plan = {**plan, "max_rounds": cls._configured_limit(request)}
        budget = cls._budget(request, plan)
        used = budget.try_consume()
        if used is None:
            stopped = cls._consume(plan)
            return Command(update={"research_plan": stopped, "messages": [cls._blocked(request)]})
        plan = {**plan, "round": used}
        updated_request = request
        if plan is not None and request.runtime is not None:
            updated_request = cls._with_plan(request, plan)
        result = handler(updated_request)
        if plan is None:
            return result
        if isinstance(result, Command):
            return Command(update={**(result.update or {}), "research_plan": plan})
        return Command(update={"messages": [result], "research_plan": plan})

    @override
    def wrap_tool_call(self, request: ToolCallRequest, handler: Callable[[ToolCallRequest], ToolMessage | Command]) -> ToolMessage | Command:
        return self._run_and_record(request, handler)

    @override
    async def awrap_tool_call(self, request: ToolCallRequest, handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command]]) -> ToolMessage | Command:
        return await self._run_and_record_async(request, handler)

    @classmethod
    async def _run_and_record_async(cls, request: ToolCallRequest, handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command]]) -> ToolMessage | Command:
        tool_name = str(request.tool_call.get("name") or "")
        if tool_name not in _RESEARCH_FETCH_TOOLS:
            return await handler(request)
        blocked = cls._blocked(request)
        if blocked is not None:
            plan = request.state.get("research_plan") if isinstance(request.state, dict) else None
            context = getattr(request.runtime, "context", {}) if request.runtime is not None else {}
            budget = context.get(RESEARCH_BUDGET_CONTEXT_KEY) if isinstance(context, dict) else None
            if isinstance(budget, ResearchBudget) and budget.exhausted():
                terminal = cls._consume(plan if isinstance(plan, dict) else cls._initial_plan(request))
                return Command(update={"research_plan": terminal, "messages": [blocked]})
            if isinstance(plan, dict) and plan.get("round", 0) >= plan.get("max_rounds", 0):
                return Command(update={"research_plan": cls._consume(plan), "messages": [blocked]})
            return blocked
        existing_plan = request.state.get("research_plan") if isinstance(request.state, dict) else None
        plan = existing_plan if isinstance(existing_plan, dict) else cls._initial_plan(request)
        context = getattr(request.runtime, "context", {}) if request.runtime is not None else {}
        if isinstance(plan, dict) and isinstance(context, dict) and "research_max_rounds" in context:
            plan = {**plan, "max_rounds": cls._configured_limit(request)}
        budget = cls._budget(request, plan)
        used = budget.try_consume()
        if used is None:
            stopped = cls._consume(plan)
            return Command(update={"research_plan": stopped, "messages": [cls._blocked(request)]})
        plan = {**plan, "round": used}
        updated_request = request
        if plan is not None and request.runtime is not None:
            updated_request = cls._with_plan(request, plan)
        result = await handler(updated_request)
        if plan is None:
            return result
        if isinstance(result, Command):
            return Command(update={**(result.update or {}), "research_plan": plan})
        return Command(update={"messages": [result], "research_plan": plan})
