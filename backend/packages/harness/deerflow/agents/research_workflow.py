"""Small deterministic state machine for evidence-driven technical research."""

from __future__ import annotations

from copy import deepcopy
from threading import Lock
from typing import Any, Literal, TypedDict

ResearchStatus = Literal["pending", "evidenced", "conflict", "insufficient"]


class ResearchQuestion(TypedDict):
    question: str
    status: ResearchStatus
    evidence_ids: list[str]
    gap: str


class ResearchPlan(TypedDict):
    questions: list[ResearchQuestion]
    round: int
    max_rounds: int
    stopped: bool
    stop_reason: str | None


class ResearchBudget:
    """Process-local atomic view of one run's persisted network budget.

    The durable ``ResearchPlan.round`` remains the checkpoint source of truth;
    this small coordinator only prevents concurrent lead/subagent dispatches
    from each spending the same last slot.  A restarted process reconstructs it
    from the checkpointed round.
    """

    def __init__(self, max_rounds: int, used: int = 0) -> None:
        self.max_rounds = max_rounds
        self._used = used
        self._lock = Lock()

    @property
    def used(self) -> int:
        with self._lock:
            return self._used

    def try_consume(self) -> int | None:
        """Atomically reserve one slot, returning the new count or ``None``."""
        with self._lock:
            if self._used >= self.max_rounds:
                return None
            self._used += 1
            return self._used

    def exhausted(self) -> bool:
        with self._lock:
            return self._used >= self.max_rounds


_STATUS_PRIORITY: dict[str, int] = {
    "pending": 0,
    "insufficient": 1,
    "evidenced": 2,
    "conflict": 3,
}


def _merge_gap(existing: str, addition: str) -> str:
    """Append one distinct gap fragment without changing prior wording/order."""
    parts = [part.strip() for part in existing.split("; ") if part.strip()]
    value = addition.strip()
    if value and value not in parts:
        parts.append(value)
    return "; ".join(parts)


def merge_research_plans(left: ResearchPlan | None, right: ResearchPlan | None) -> ResearchPlan | None:
    """Merge concurrent plan deltas without losing evidence or terminal state.

    The research tools return complete snapshots because LangGraph tool calls
    are isolated from one another.  A reducer is therefore required when two
    tool calls in one graph step both return ``research_plan``.  The merge is
    monotonic: rounds never decrease, evidence IDs are unioned, conflicts win
    over weaker statuses, and a stopped plan can never become active again.
    """
    if left is None:
        return deepcopy(right) if isinstance(right, dict) else None
    if right is None or not isinstance(right, dict):
        return deepcopy(left)

    by_question: dict[str, ResearchQuestion] = {}
    for source in (left, right):
        for raw in source.get("questions", []):
            if not isinstance(raw, dict) or not isinstance(raw.get("question"), str):
                continue
            question = raw["question"].strip()
            if not question:
                continue
            existing = by_question.get(question)
            evidence = [item for item in raw.get("evidence_ids", []) if isinstance(item, str)]
            gap = raw.get("gap") if isinstance(raw.get("gap"), str) else ""
            status = raw.get("status") if raw.get("status") in _STATUS_PRIORITY else "pending"
            if existing is None:
                by_question[question] = {
                    "question": question,
                    "status": status,
                    "evidence_ids": list(dict.fromkeys(evidence)),
                    "gap": gap,
                }
                continue
            if _STATUS_PRIORITY[status] > _STATUS_PRIORITY[existing["status"]]:
                existing["status"] = status
            existing["evidence_ids"] = list(dict.fromkeys([*existing["evidence_ids"], *evidence]))
            existing["gap"] = _merge_gap(existing["gap"], gap)

    left_limit = left.get("max_rounds")
    right_limit = right.get("max_rounds")
    limits = [value for value in (left_limit, right_limit) if isinstance(value, int) and not isinstance(value, bool) and value >= 1]
    max_rounds = min(limits) if limits else 2
    round_used = max(int(left.get("round", 0)), int(right.get("round", 0)))
    stopped = bool(left.get("stopped")) or bool(right.get("stopped"))
    reasons = [value for value in (left.get("stop_reason"), right.get("stop_reason")) if isinstance(value, str) and value]
    stop_reason = "max_rounds_reached" if "max_rounds_reached" in reasons else (reasons[0] if reasons else None)
    merged: ResearchPlan = {
        "questions": list(by_question.values()),
        "round": round_used,
        "max_rounds": max_rounds,
        "stopped": stopped,
        "stop_reason": stop_reason,
    }
    if round_used >= max_rounds:
        merged = _stop_at_limit(merged)
    return merged


def _stop_at_limit(plan: ResearchPlan) -> ResearchPlan:
    plan["stopped"] = True
    plan["stop_reason"] = "max_rounds_reached"
    for question in plan["questions"]:
        if question["status"] == "pending":
            question["status"] = "insufficient"
            question["gap"] = _merge_gap(question["gap"], "follow-up limit reached")
        elif question["status"] == "conflict":
            question["gap"] = _merge_gap(question["gap"], "follow-up limit reached")
    return plan


def consume_research_round(plan: ResearchPlan) -> ResearchPlan:
    """Consume one bounded follow-up slot for one network-tool dispatch."""
    plan = deepcopy(plan)
    if plan.get("stopped"):
        return plan
    if plan["round"] >= plan["max_rounds"]:
        return _stop_at_limit(plan)
    plan["round"] += 1
    return plan


def render_research_report(plan: ResearchPlan) -> str:
    """Render known conclusions and unresolved gaps after a terminal plan."""
    lines = ["## Research status", f"Rounds used: {plan['round']}/{plan['max_rounds']}"]
    for question in plan["questions"]:
        ids = ", ".join(f"[{item}]" for item in question["evidence_ids"]) or "none"
        lines.append(f"- {question['question']} — {question['status']}; evidence: {ids}; gap: {question['gap'] or 'none'}")
    if plan.get("stopped"):
        lines.append(f"Stopped: {plan.get('stop_reason') or 'terminal'}")
    return "\n".join(lines)


def create_research_plan(questions: list[str], *, max_rounds: int = 2) -> ResearchPlan:
    if any(not isinstance(question, str) or not question.strip() for question in questions):
        raise ValueError("research plan questions must be non-empty")
    if isinstance(max_rounds, bool) or not isinstance(max_rounds, int) or max_rounds < 1 or max_rounds > 20:
        raise ValueError("max_rounds must be an integer from 1 to 20")
    return {
        "questions": [{"question": question.strip(), "status": "pending", "evidence_ids": [], "gap": ""} for question in questions],
        "round": 0,
        "max_rounds": max_rounds,
        "stopped": False,
        "stop_reason": None,
    }


def unresolved_questions(plan: ResearchPlan) -> list[ResearchQuestion]:
    return [question for question in plan["questions"] if question["status"] != "evidenced"]


def apply_research_update(
    plan: ResearchPlan,
    updates: list[dict[str, Any]],
    *,
    available_evidence_ids: set[str],
    advance_round: bool,
) -> ResearchPlan:
    """Validate and apply one research round without judging claim correctness."""
    # A max-rounds stop blocks new network calls, but it must not discard
    # evidence obtained by the final allowed call.  Permit bookkeeping updates
    # after that stop; the network middleware remains the enforcement point.
    if plan.get("stopped") and plan.get("stop_reason") != "max_rounds_reached":
        raise ValueError("research follow-up is stopped")
    by_question = {item["question"]: dict(item) for item in plan["questions"]}
    for raw in updates:
        if not isinstance(raw, dict) or not isinstance(raw.get("question"), str):
            raise ValueError("each research update needs a question")
        question = raw["question"].strip()
        status = raw.get("status")
        if status not in {"pending", "evidenced", "conflict", "insufficient"}:
            raise ValueError(f"invalid research status for {question}")
        evidence_ids = raw.get("evidence_ids", [])
        if not isinstance(evidence_ids, list) or any(not isinstance(item, str) for item in evidence_ids):
            raise ValueError(f"invalid evidence_ids for {question}")
        unknown = sorted(set(evidence_ids) - available_evidence_ids)
        if unknown:
            raise ValueError(f"unknown evidence ID: {unknown[0]}")
        if status == "evidenced" and not evidence_ids:
            raise ValueError(f"evidenced question needs evidence IDs: {question}")
        gap = raw.get("gap", "")
        if not isinstance(gap, str):
            raise ValueError(f"invalid gap for {question}")
        by_question[question] = {"question": question, "status": status, "evidence_ids": list(dict.fromkeys(evidence_ids)), "gap": gap.strip()}

    next_plan: ResearchPlan = {
        **plan,
        "questions": list(by_question.values()),
        "round": plan["round"] + (1 if advance_round else 0),
    }
    if next_plan["round"] >= next_plan["max_rounds"]:
        next_plan = _stop_at_limit(next_plan)
    elif not unresolved_questions(next_plan):
        next_plan["stopped"] = True
        next_plan["stop_reason"] = "all_questions_evidenced"
    return next_plan
