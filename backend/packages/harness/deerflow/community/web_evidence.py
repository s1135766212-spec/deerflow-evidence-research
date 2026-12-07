"""Deterministic, message-carried evidence records for ``web_fetch``.

The snapshot is deliberately kept in the existing tool artifact so checkpoint
serialization carries it across process restarts.  This module does not judge
whether a cited excerpt proves a claim; it only verifies identity and location.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Mapping
from typing import Any

EVIDENCE_VERSION = 1
_ID_RE = re.compile(r"\[(web-evidence-[0-9a-f]{32})\]")
_REF_RE = re.compile(r"\[(ref-[0-9a-f]{12})\]")


def _normalize_heading(value: str) -> str:
    """Normalize common provider-added anchor decorations for exact matching.

    Jina/Markdown converters may append an anchor glyph or an inline Markdown
    anchor to an ATX heading.  Those decorations are not part of the heading
    title supplied by the caller and must not make a real section look absent.
    """
    value = value.strip()
    # Provider Markdown may attach the anchor directly to the title
    # (``Heading[¶](#heading)``) or separate it with whitespace.
    value = re.sub(r"(?:\s*(?:[#\u00b6\uf0c1]|\[[^\]]*\]\([^)]*\)))+$", "", value).strip()
    return value.casefold()


def _digest(*parts: str) -> str:
    digest = hashlib.sha256()
    for part in parts:
        digest.update(part.encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()[:32]


def evidence_ref(evidence_id: str) -> str:
    """Return a stable, short display reference for one real evidence ID."""
    return f"ref-{hashlib.sha256(evidence_id.encode('utf-8')).hexdigest()[:12]}"


def _paragraphs(snapshot: str) -> Iterable[tuple[int, int, str]]:
    """Yield non-empty paragraph spans without changing snapshot offsets."""
    cursor = 0
    for part in re.finditer(r"[^\n]+(?:\n|$)", snapshot):
        raw = part.group(0)
        excerpt = raw.rstrip("\n")
        start = part.start()
        end = start + len(excerpt)
        if excerpt.strip():
            yield start, end, excerpt
        cursor = part.end()
    if not snapshot and cursor == 0:
        return


def extract_target_excerpt(
    source: str,
    *,
    section: str | None = None,
    keyword: str | None = None,
    max_chars: int = 4096,
) -> tuple[str, dict[str, Any]]:
    """Select a bounded section/keyword excerpt from the complete article text.

    Section matching is heading-aware and never treats a table-of-contents link
    as the section body.  Offsets in the returned metadata are relative to the
    complete provider text, while evidence offsets remain relative to the
    persisted selected snapshot.
    """
    if not isinstance(source, str) or not source:
        return "", {"mode": "none", "matched": False, "reason": "empty_source", "source_length": 0}
    limit = max(1, int(max_chars))
    target = section.strip() if isinstance(section, str) and section.strip() else None
    term = keyword.strip() if isinstance(keyword, str) and keyword.strip() else None
    if target:
        # Jina's Markdown converter commonly emits Setext headings (a title
        # line followed by ``---``) for the same sections that may be ATX
        # headings elsewhere.  Keep both forms in one ordered list so section
        # boundaries and offsets continue to refer to the complete provider
        # text.  The title line must be non-empty, which avoids treating a
        # standalone horizontal rule as a heading.
        heading_matches: list[tuple[int, int, str, int]] = []
        for match in re.finditer(r"(?im)^(#{1,6})[ \t]+(.+?)\s*$", source):
            heading_matches.append((match.start(), match.end(), match.group(2), len(match.group(1))))
        for match in re.finditer(r"(?im)^(\S[^\n]*)\n([=-]{3,})[ \t]*$", source):
            heading_matches.append((match.start(), match.end(), match.group(1), 1 if match.group(2)[0] == "=" else 2))
        heading_matches.sort(key=lambda item: item[0])
        for index, (heading_start, _heading_end, raw_heading, level) in enumerate(heading_matches):
            heading = re.sub(r"[ \t]+#+[ \t]*$", "", raw_heading).strip()
            if _normalize_heading(heading) != _normalize_heading(target):
                continue
            start = heading_start
            end = len(source)
            for following_start, _following_end, _following_heading, following_level in heading_matches[index + 1 :]:
                if following_level <= level:
                    end = following_start
                    break
            selected = source[start:end].strip()
            if not selected:
                break
            return selected[:limit], {
                "mode": "section",
                "target": target,
                "matched": True,
                "source_start": start,
                "source_end": end,
                "source_length": len(source),
                "snapshot_truncated": len(selected) > limit,
            }
        return "", {
            "mode": "section",
            "target": target,
            "matched": False,
            "reason": "target_not_found",
            "source_length": len(source),
        }
    if term:
        match = re.search(re.escape(term), source, flags=re.IGNORECASE)
        if match is None:
            return "", {
                "mode": "keyword",
                "target": term,
                "matched": False,
                "reason": "target_not_found",
                "source_length": len(source),
            }
        half = max(0, (limit - len(term)) // 2)
        start = max(0, match.start() - half)
        end = min(len(source), start + limit)
        start = max(0, end - limit)
        return source[start:end], {
            "mode": "keyword",
            "target": term,
            "matched": True,
            "source_start": start,
            "source_end": end,
            "source_length": len(source),
            "snapshot_truncated": start > 0 or end < len(source),
        }
    selected = source[:limit]
    return selected, {
        "mode": "full",
        "matched": True,
        "source_start": 0,
        "source_end": len(selected),
        "source_length": len(source),
        "snapshot_truncated": len(source) > limit,
    }


def build_web_evidence(url: str, title: str, snapshot: str, *, extraction: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Build a serializable snapshot and deterministic paragraph evidence."""
    if not isinstance(url, str) or not url.strip():
        raise ValueError("web evidence URL must be non-empty")
    if not isinstance(snapshot, str) or not snapshot:
        raise ValueError("web evidence snapshot must be non-empty")
    normalized_url = url.strip()
    normalized_title = title.strip() if isinstance(title, str) else ""
    snapshot_id = f"web-snap-{_digest(normalized_url, snapshot)}"
    records: list[dict[str, Any]] = []
    for start, end, excerpt in _paragraphs(snapshot):
        evidence_id = f"web-evidence-{_digest(snapshot_id, str(start), str(end), excerpt)}"
        records.append(
            {
                "evidence_id": evidence_id,
                "ref": evidence_ref(evidence_id),
                "snapshot_id": snapshot_id,
                "start": start,
                "end": end,
                "excerpt": excerpt,
                "located": True,
                "supports_claim": "unknown",
            }
        )
    result = {
        "version": EVIDENCE_VERSION,
        "source_type": "web_fetch",
        "url": normalized_url,
        "title": normalized_title or normalized_url,
        "snapshot_id": snapshot_id,
        "snapshot_sha256": hashlib.sha256(snapshot.encode("utf-8")).hexdigest(),
        "snapshot": snapshot,
        "evidence": records,
        "evidence_refs": {record["ref"]: record["evidence_id"] for record in records},
    }
    if isinstance(extraction, Mapping):
        result["extraction"] = dict(extraction)
    return result


def render_model_evidence_index(
    artifact: Mapping[str, Any], *, max_records: int = 16, related_ids: set[str] | None = None
) -> str:
    """Expose a bounded, relevant index without rewriting the fetched正文."""
    records = artifact.get("evidence") if isinstance(artifact, Mapping) else None
    if not isinstance(records, list) or not records:
        return ""
    limit = max(1, int(max_records))
    lines = ["\n\n[Web evidence index — cite ref or exact web-evidence ID; location does not prove a claim]"]
    candidates = [record for record in records if isinstance(record, Mapping)]
    if related_ids:
        candidates.sort(key=lambda record: 0 if record.get("evidence_id") in related_ids or record.get("ref") in related_ids else 1)
    shown = 0
    total = len(candidates)
    for record in candidates[:limit]:
        excerpt = " ".join(str(record.get("excerpt") or "").split())[:180]
        lines.append(f"- {record.get('ref') or evidence_ref(str(record.get('evidence_id')))} -> {record.get('evidence_id')} (chars {record.get('start')}–{record.get('end')}) | {excerpt}")
        shown += 1
    if total > shown:
        lines.append(f"({total - shown} additional records omitted; saved snapshots remain available.)")
    return "\n".join(lines)


def evidence_reference_map(artifacts: Iterable[Mapping[str, Any]]) -> dict[str, str]:
    """Return unambiguous short-ref and real-ID mappings for saved artifacts."""
    mapping: dict[str, str] = {}
    conflicts: set[str] = set()
    for artifact in artifacts:
        if not isinstance(artifact, Mapping):
            continue
        declared = artifact.get("evidence_refs")
        if isinstance(declared, Mapping):
            pairs = [(ref, evidence_id) for ref, evidence_id in declared.items()]
        else:
            pairs = []
        for record in artifact.get("evidence", []):
            if not isinstance(record, Mapping) or not isinstance(record.get("evidence_id"), str):
                continue
            pairs.append((record.get("ref") or evidence_ref(record["evidence_id"]), record["evidence_id"]))
        for ref, evidence_id in pairs:
            if not isinstance(ref, str) or not isinstance(evidence_id, str):
                continue
            previous = mapping.get(ref)
            if previous is not None and previous != evidence_id:
                conflicts.add(ref)
            else:
                mapping[ref] = evidence_id
            mapping[evidence_id] = evidence_id
    for ref in conflicts:
        mapping.pop(ref, None)
    return mapping


def _iter_evidence(artifacts: Iterable[Mapping[str, Any]]) -> Iterable[tuple[dict[str, Any], dict[str, Any]]]:
    for artifact in artifacts:
        if not isinstance(artifact, Mapping) or artifact.get("source_type") != "web_fetch":
            continue
        snapshot = artifact.get("snapshot")
        records = artifact.get("evidence")
        if not isinstance(snapshot, str) or not isinstance(records, list):
            continue
        for record in records:
            if isinstance(record, dict):
                yield artifact, record


def validate_evidence_citations(report_text: str, artifacts: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Resolve IDs and re-check each excerpt against its persisted snapshot."""
    cited: list[str] = []
    for match in _ID_RE.finditer(report_text if isinstance(report_text, str) else ""):
        evidence_id = match.group(1)
        if evidence_id not in cited:
            cited.append(evidence_id)
    by_id = {record.get("evidence_id"): (artifact, record) for artifact, record in _iter_evidence(artifacts)}
    resolved: list[str] = []
    unknown: list[str] = []
    invalid: list[dict[str, str]] = []
    resolved_records: list[dict[str, Any]] = []
    for evidence_id in cited:
        pair = by_id.get(evidence_id)
        if pair is None:
            unknown.append(evidence_id)
            continue
        artifact, record = pair
        snapshot = artifact["snapshot"]
        start, end, excerpt = record.get("start"), record.get("end"), record.get("excerpt")
        located = (
            isinstance(start, int)
            and isinstance(end, int)
            and isinstance(excerpt, str)
            and 0 <= start <= end <= len(snapshot)
            and snapshot[start:end] == excerpt
        )
        if not located:
            invalid.append({"id": evidence_id, "reason": "excerpt_not_found_at_recorded_offsets"})
            continue
        resolved.append(evidence_id)
        resolved_records.append(
            {
                **record,
                "url": artifact.get("url"),
                "title": artifact.get("title"),
                "located": True,
                "supports_claim": "unknown",
            }
        )
    return {"cited": cited, "resolved": resolved, "unknown": unknown, "invalid": invalid, "resolved_records": resolved_records}


def render_evidence_appendix(verdict: Mapping[str, Any]) -> str:
    """Render a bounded Markdown appendix without asserting claim correctness."""
    records = verdict.get("resolved_records") if isinstance(verdict, Mapping) else None
    lines = ["## Web evidence", "Location checks only; they do not prove that a conclusion is correct."]
    if not isinstance(records, list) or not records:
        lines.append("No web evidence citations were resolved.")
    else:
        for record in records:
            lines.extend(
                [
                    f"- `{record.get('evidence_id')}` — [{record.get('title')}]({record.get('url')})",
                    f"  - snapshot: `{record.get('snapshot_id')}`; location: chars {record.get('start')}–{record.get('end')}; located: yes; supports_claim: unknown",
                    f"  - excerpt: {record.get('excerpt')}",
                ]
            )
    unknown = verdict.get("unknown") if isinstance(verdict, Mapping) else None
    invalid = verdict.get("invalid") if isinstance(verdict, Mapping) else None
    if unknown:
        lines.append(f"- unresolved IDs: {', '.join(str(item) for item in unknown)}")
    if invalid:
        lines.append(f"- invalid locations: {', '.join(str(item.get('id')) for item in invalid if isinstance(item, Mapping))}")
    return "\n".join(lines)


def web_evidence_artifacts_from_messages(messages: Iterable[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    artifacts: list[Mapping[str, Any]] = []
    for message in messages:
        if not isinstance(message, Mapping) or message.get("type") != "tool":
            continue
        artifact = message.get("artifact")
        candidate = artifact.get("web_evidence") if isinstance(artifact, Mapping) else None
        if isinstance(candidate, Mapping):
            sources = candidate.get("sources")
            if isinstance(sources, list):
                artifacts.extend(item for item in sources if isinstance(item, Mapping))
            else:
                artifacts.append(candidate)
    return artifacts


def cited_web_evidence_artifact(
    messages: Iterable[Mapping[str, Any]],
    content: str,
    *,
    include_uncited: bool = False,
) -> dict[str, Any] | None:
    """Forward only web snapshots whose evidence IDs occur in ``content``."""
    artifacts = web_evidence_artifacts_from_messages(messages)
    verdict = validate_evidence_citations(content, artifacts)
    if not verdict["resolved_records"] and not include_uncited:
        return None
    selected_ids = set(verdict["resolved"])
    snapshots: list[dict[str, Any]] = []
    seen_snapshots: set[str] = set()
    for artifact in artifacts:
        snapshot_id = artifact.get("snapshot_id")
        if not isinstance(snapshot_id, str) or snapshot_id in seen_snapshots:
            continue
        records = [
            record
            for record in artifact.get("evidence", [])
            if isinstance(record, dict) and (include_uncited or record.get("evidence_id") in selected_ids)
        ]
        if not records:
            continue
        seen_snapshots.add(snapshot_id)
        snapshots.append({**dict(artifact), "evidence": records})
    return {
        "version": EVIDENCE_VERSION,
        "sources": snapshots,
        "unresolved_ids": verdict["unknown"],
        "invalid": verdict["invalid"],
        "uncited": include_uncited,
    }
