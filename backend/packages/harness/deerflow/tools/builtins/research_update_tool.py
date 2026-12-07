"""Agent entry point for the opt-in evidence-driven research state machine."""

from __future__ import annotations

import json
from typing import Annotated, Any

from langchain.tools import InjectedToolCallId, tool
from langchain_core.messages import ToolMessage
from langgraph.types import Command
from pydantic import BaseModel, Field

from deerflow.agents.research_workflow import (
    apply_research_update,
    create_research_plan,
    render_research_report,
    unresolved_questions,
)
from deerflow.agents.research_workflow import ResearchStatus
from deerflow.community.web_evidence import (
    evidence_reference_map,
    render_evidence_appendix,
    validate_evidence_citations,
    web_evidence_artifacts_from_messages,
)
from deerflow.tools.types import Runtime


class ResearchQuestionUpdate(BaseModel):
    """Model-facing research question update with an explicit status enum."""

    question: str = Field(description="The research question being updated.")
    status: ResearchStatus = Field(description="One of: pending, evidenced, conflict, insufficient.")
    evidence_ids: list[str] = Field(
        default_factory=list,
        description="Copy a registered short ref or exact web-evidence-* ID from the Web evidence index. E1/E2-style aliases are display-only and invalid without an explicit mapping.",
    )
    gap: str = Field(default="", description="What remains unknown or in conflict.")


def _available_evidence_ids(messages: list[Any]) -> set[str]:
    serialized: list[dict[str, Any]] = []
    for message in messages:
        artifact = getattr(message, "artifact", None)
        if isinstance(artifact, dict):
            serialized.append({"type": getattr(message, "type", None), "artifact": artifact})
    ids: set[str] = set()
    for source in web_evidence_artifacts_from_messages(serialized):
        for record in source.get("evidence", []):
            if isinstance(record, dict) and isinstance(record.get("evidence_id"), str):
                ids.add(record["evidence_id"])
    return ids


def _evidence_reference_map(messages: list[Any]) -> dict[str, str]:
    serialized: list[dict[str, Any]] = []
    for message in messages:
        artifact = getattr(message, "artifact", None)
        if isinstance(artifact, dict):
            serialized.append({"type": getattr(message, "type", None), "artifact": artifact})
    return evidence_reference_map(web_evidence_artifacts_from_messages(serialized))


def _available_evidence_hint(messages: list[Any], *, limit: int = 16, excerpt_chars: int = 140) -> str:
    """Render a bounded correction index for an invalid citation submission."""
    serialized: list[dict[str, Any]] = []
    for message in messages:
        artifact = getattr(message, "artifact", None)
        if isinstance(artifact, dict):
            serialized.append({"type": getattr(message, "type", None), "artifact": artifact})
    lines = ["Copy a registered ref or exact web-evidence ID from this available index; E1/E2-style aliases are not valid IDs."]
    shown = 0
    total = 0
    for source in web_evidence_artifacts_from_messages(serialized):
        url = str(source.get("url") or source.get("title") or "unknown source")
        for record in source.get("evidence", []):
            if not isinstance(record, dict) or not isinstance(record.get("evidence_id"), str):
                continue
            total += 1
            if shown >= limit:
                continue
            excerpt = " ".join(str(record.get("excerpt") or "").split())[:excerpt_chars]
            ref = record.get("ref") or evidence_reference_map([source]).get(record["evidence_id"], record["evidence_id"])
            lines.append(f"- {ref} -> {record['evidence_id']} | {url} | {excerpt}")
            shown += 1
    if total > shown:
        lines.append(f"({total - shown} additional evidence records omitted from this correction hint; snapshots remain preserved.)")
    return "\n".join(lines)


def _render_report_with_evidence(plan: dict[str, Any], messages: list[Any]) -> str:
    report = render_research_report(plan)
    serialized: list[dict[str, Any]] = []
    for message in messages:
        artifact = getattr(message, "artifact", None)
        if isinstance(artifact, dict):
            serialized.append({"type": getattr(message, "type", None), "artifact": artifact})
    artifacts = web_evidence_artifacts_from_messages(serialized)
    verdict = validate_evidence_citations(report, artifacts)
    return f"{report}\n\n{render_evidence_appendix(verdict)}"


@tool("research_update", parse_docstring=True)
def research_update(
    runtime: Runtime,
    questions: list[ResearchQuestionUpdate],
    max_rounds: int | None = None,
    advance_round: bool = False,
    tool_call_id: Annotated[str, InjectedToolCallId] = "research-update",
) -> Command:
    """Update the opt-in technical research questions and evidence status.

    Args:
        questions: Complete updates with question, status, evidence_ids and gap. Copy each evidence_ids value from the web evidence index; registered refs and exact web-evidence-* IDs are accepted, while custom labels such as E1 are invalid without an explicit mapping.
        max_rounds: Maximum number of evidence follow-up rounds for a new plan.
        advance_round: Kept for compatibility; network calls, not status updates, consume rounds.
    """
    call_id = tool_call_id or "research-update"

    def message(content: str, *, status: str | None = None) -> ToolMessage:
        kwargs = {"content": content, "name": "research_update", "tool_call_id": call_id}
        if status is not None:
            kwargs["status"] = status
        return ToolMessage(**kwargs)

    context = getattr(runtime, "context", {})
    if not isinstance(context, dict) or not context.get("research_mode"):
        return Command(update={"messages": [message("Research workflow is disabled for this chat.", status="error")]})
    question_payloads = [item.model_dump() if isinstance(item, ResearchQuestionUpdate) else item for item in questions]
    current = runtime.state.get("research_plan")
    try:
        # The HTTP request context is the authority for the user's network
        # budget.  ``max_rounds`` remains in the signature for API/tool-schema
        # compatibility, but a model-provided value must not silently lower
        # (or raise) that request-level limit.  Keep the legacy fallback for
        # callers that predate the context field.
        has_configured_limit = isinstance(context, dict) and "research_max_rounds" in context
        if current is None:
            context_limit = context.get("research_max_rounds", max_rounds if max_rounds is not None else 2)
            try:
                configured_limit = max(1, min(int(context_limit), 20))
            except (TypeError, ValueError):
                configured_limit = 2
            current = create_research_plan(
                [str(item.get("question", "")) for item in question_payloads],
                max_rounds=configured_limit,
            )
        elif isinstance(current, dict) and has_configured_limit:
            # A resumed checkpoint keeps its consumed round count, while the
            # current request's explicit limit remains authoritative.  Never
            # derive this value from the model's compatibility argument.
            try:
                configured_limit = max(1, min(int(context["research_max_rounds"]), 20))
            except (TypeError, ValueError):
                configured_limit = 2
            current = {**current, "max_rounds": configured_limit}
        if isinstance(current, dict) and current.get("stopped") and current.get("stop_reason") != "max_rounds_reached":
            return Command(update={"research_plan": current, "messages": [message(_render_report_with_evidence(current, runtime.state.get("messages", [])))]})
        # Network middleware owns round consumption. Repeated status updates
        # within the same round never spend another round.
        # A status update is bookkeeping only.  The guard middleware is the
        # sole owner of round consumption, so a model cannot spend rounds by
        # repeating this tool (including with the legacy compatibility flag).
        messages = runtime.state.get("messages", [])
        reference_map = _evidence_reference_map(messages)
        normalized_payloads = []
        for item in question_payloads:
            normalized = dict(item)
            normalized["evidence_ids"] = [reference_map.get(value, value) for value in item.get("evidence_ids", [])]
            normalized_payloads.append(normalized)
        plan = apply_research_update(current, normalized_payloads, available_evidence_ids=_available_evidence_ids(messages), advance_round=False)
    except ValueError as exc:
        available_hint = _available_evidence_hint(runtime.state.get("messages", [])) if "unknown evidence ID" in str(exc) else ""
        correction = f"Research update rejected: {exc}. Submit research_update again with the exact web-evidence-* ID from the index."
        if available_hint:
            correction = f"{correction}\n{available_hint}"
        else:
            correction = f"{correction} Allowed statuses: pending, evidenced, conflict, insufficient."
        return Command(update={"messages": [message(correction, status="error")]})
    payload = {
        "research_plan": plan,
        "unresolved": [item["question"] for item in unresolved_questions(plan)],
        "stopped": plan["stopped"],
        "stop_reason": plan["stop_reason"],
        "note": "evidenced is a workflow status only; it does not prove claim correctness",
    }
    content = json.dumps(payload, ensure_ascii=False)
    if plan["stopped"]:
        content = f"{content}\n\n{_render_report_with_evidence(plan, runtime.state.get('messages', []))}"
    return Command(update={"research_plan": plan, "messages": [message(content)]})
