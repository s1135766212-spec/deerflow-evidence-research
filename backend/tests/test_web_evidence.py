from __future__ import annotations

from deerflow.community.web_evidence import (
    build_web_evidence,
    cited_web_evidence_artifact,
    evidence_reference_map,
    evidence_ref,
    extract_target_excerpt,
    render_evidence_appendix,
    render_model_evidence_index,
    validate_evidence_citations,
)


def test_extract_target_excerpt_finds_heading_after_legacy_limit() -> None:
    source = "Intro\n" + ("filler\n" * 700) + "## Running in threads\nTarget definition.\n## Next\nOther."
    excerpt, metadata = extract_target_excerpt(source, section="Running in threads", max_chars=4096)

    assert "Target definition." in excerpt
    assert metadata["matched"] is True
    assert metadata["target"] == "Running in threads"
    assert metadata["source_start"] > 4096
    assert metadata["snapshot_truncated"] is False


def test_extract_target_excerpt_does_not_treat_fragment_or_missing_heading_as_match() -> None:
    source = "# Contents\n- [Running in threads](#running-in-threads)\n\n## Other\nBody."
    excerpt, metadata = extract_target_excerpt(source, section="Running in threads", max_chars=4096)

    assert excerpt == ""
    assert metadata["matched"] is False
    assert metadata["reason"] == "target_not_found"


def test_extract_target_excerpt_accepts_provider_heading_anchor_decoration() -> None:
    source = "## Running Blocking Code [¶](#running-blocking-code)\nBlocking body.\n## Next\nOther."
    excerpt, metadata = extract_target_excerpt(source, section="Running Blocking Code")

    assert "Blocking body." in excerpt
    assert metadata["matched"] is True


def test_extract_target_excerpt_accepts_jina_setext_heading() -> None:
    source = (
        "Concurrency and Multithreading[¶](#concurrency-and-multithreading)\n"
        "-------------------------------------------------------------------\n"
        "Intro.\n\n"
        "Running Blocking Code[¶](#running-blocking-code)\n"
        "--------------------------------------------------\n"
        "Blocking body.\n\n"
        "Logging\n-------\nOther."
    )
    excerpt, metadata = extract_target_excerpt(source, section="Running Blocking Code")

    assert "Blocking body." in excerpt
    assert "Other." not in excerpt
    assert metadata["matched"] is True
from deerflow.community.ragflow.sources import cited_source_artifact, durable_source_artifact


def test_build_web_evidence_is_deterministic_and_locates_paragraphs() -> None:
    first = build_web_evidence("https://example.test/a", "Example", "First fact.\n\nSecond fact.")
    second = build_web_evidence("https://example.test/a", "Example", "First fact.\n\nSecond fact.")

    assert first["snapshot_id"] == second["snapshot_id"]
    assert first["evidence"] == second["evidence"]
    assert first["evidence"][0]["start"] == 0
    assert first["evidence"][0]["excerpt"] == "First fact."
    assert first["evidence"][0]["evidence_id"] in render_model_evidence_index(first)
    assert first["evidence"][0]["ref"] == evidence_ref(first["evidence"][0]["evidence_id"])
    assert first["evidence_refs"][first["evidence"][0]["ref"]] == first["evidence"][0]["evidence_id"]


def test_evidence_reference_map_is_stable_across_duplicate_child_artifacts_and_index_is_bounded() -> None:
    artifact = build_web_evidence("https://example.test/a", "Example", "\n".join(f"fact {i}" for i in range(30)))
    mapping = evidence_reference_map([artifact, artifact])
    assert len([key for key in mapping if key.startswith("ref-")]) == 30
    index = render_model_evidence_index(artifact, max_records=5)
    assert index.count(" -> web-evidence-") == 5
    assert "additional records omitted" in index


def test_build_web_evidence_preserves_extraction_metadata() -> None:
    artifact = build_web_evidence(
        "https://example.test/a",
        "Example",
        "Target fact.",
        extraction={"mode": "section", "target": "Target", "source_start": 5000},
    )

    assert artifact["extraction"]["source_start"] == 5000


def test_validate_evidence_citations_distinguishes_unknown_and_unlocated() -> None:
    artifact = build_web_evidence("https://example.test/a", "Example", "A fact.")
    evidence_id = artifact["evidence"][0]["evidence_id"]
    unknown_id = "web-evidence-" + "f" * 32

    verdict = validate_evidence_citations(
        f"Conclusion [{evidence_id}] and [{unknown_id}]",
        [artifact],
    )

    assert verdict["resolved"] == [evidence_id]
    assert verdict["unknown"] == [unknown_id]
    assert verdict["invalid"] == []
    assert verdict["resolved_records"][0]["located"] is True
    assert verdict["resolved_records"][0]["supports_claim"] == "unknown"


def test_same_url_content_change_gets_new_snapshot_and_old_id_does_not_resolve() -> None:
    old = build_web_evidence("https://example.test/a", "Example", "Old fact.")
    new = build_web_evidence("https://example.test/a", "Example", "New fact.")
    old_id = old["evidence"][0]["evidence_id"]

    assert old["snapshot_id"] != new["snapshot_id"]
    verdict = validate_evidence_citations(f"[{old_id}]", [new])
    assert verdict["unknown"] == [old_id]


def test_fetch_failure_has_no_evidence_and_appendix_is_explicit() -> None:
    verdict = validate_evidence_citations("A claim without a source.", [])
    appendix = render_evidence_appendix(verdict)

    assert verdict["cited"] == []
    assert "No web evidence citations were resolved" in appendix


def test_cited_source_artifact_forwards_snapshot_for_report_delivery() -> None:
    snapshot = build_web_evidence("https://example.test/a", "Example", "A fact.")
    evidence_id = snapshot["evidence"][0]["evidence_id"]
    messages = [{"type": "tool", "name": "web_fetch", "artifact": {"web_evidence": snapshot}}]

    artifact = cited_source_artifact(messages, f"Conclusion [{evidence_id}]")

    assert artifact is not None
    assert artifact["web_evidence"]["sources"][0]["snapshot"] == "A fact."
    assert artifact["web_evidence"]["sources"][0]["evidence"][0]["evidence_id"] == evidence_id


def test_uncited_web_artifact_can_be_forwarded_from_subagent() -> None:
    snapshot = build_web_evidence("https://example.test/a", "Example", "A fact.")
    messages = [{"type": "tool", "name": "web_fetch", "artifact": {"web_evidence": snapshot}}]

    artifact = cited_web_evidence_artifact(messages, "A summarized result without an ID", include_uncited=True)

    assert artifact is not None
    assert artifact["sources"][0]["evidence"][0]["evidence_id"] == snapshot["evidence"][0]["evidence_id"]


def test_durable_source_artifact_keeps_web_snapshot_when_budget_allows() -> None:
    snapshot = build_web_evidence("https://example.test/a", "Example", "A fact.")
    evidence_id = snapshot["evidence"][0]["evidence_id"]
    messages = [{"type": "tool", "name": "web_fetch", "artifact": {"web_evidence": snapshot}}]

    artifact = durable_source_artifact(messages, f"Conclusion [{evidence_id}]", max_chars=20_000)

    assert artifact is not None
    assert artifact["web_evidence"]["sources"][0]["snapshot"] == "A fact."
