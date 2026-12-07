# Web Evidence Traceability Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Add a minimal, restart-safe evidence loop for `web_fetch` results without changing model input strategy or tool execution.

**Architecture:** A pure evidence module derives deterministic snapshot and evidence IDs from the fetched URL, title, body, and character offsets. The active Jina `web_fetch` returns the original body unchanged plus a structured `web_evidence` artifact; report/source assembly validates cited IDs and emits a Markdown evidence appendix. Existing checkpoint/artifact persistence carries the artifact across restarts; no new table or store is added.

**Tech Stack:** Python, LangChain `ToolMessage` artifacts, existing RAGFlow/source artifact helpers, pytest.

---

### Task 1: Define the evidence record and validators

**Files:**
- Create: `backend/packages/harness/deerflow/community/web_evidence.py`
- Test: `backend/tests/test_web_evidence.py`

- [ ] Write failing tests for deterministic snapshot/evidence IDs, offset validation, unknown IDs, and changed content.
- [ ] Run `pytest backend/tests/test_web_evidence.py -q` and confirm failure because the module is absent.
- [ ] Implement bounded pure functions to build a snapshot record, derive paragraph evidence records, collect citations, validate location, and render a Markdown appendix. Keep `supports_claim` separate from `located` and default it to `unknown`.
- [ ] Run the focused tests and confirm green.

### Task 2: Attach snapshots to the active web_fetch result

**Files:**
- Modify: `backend/packages/harness/deerflow/community/jina_ai/tools.py`
- Test: `backend/tests/test_jina_tools.py` (or the existing Jina/web-fetch owning suite)

- [ ] Add a failing test asserting a successful simulated fetch returns the unchanged body and a structured `web_evidence` artifact containing URL, title, snapshot, and evidence records.
- [ ] Add a failing test asserting fetch errors return no evidence artifact.
- [ ] Run the focused tests to observe the expected failures.
- [ ] Call the pure evidence builder after article extraction; preserve the existing body string and return it with the artifact. Do not add retries, truncation, summarization, or prompt changes.
- [ ] Run the focused Jina tests and confirm green.

### Task 3: Forward and validate web evidence in report delivery

**Files:**
- Modify: `backend/packages/harness/deerflow/community/ragflow/sources.py`
- Modify: `backend/packages/harness/deerflow/tools/builtins/task_tool.py` only at existing source-artifact assembly boundary if required
- Test: `backend/tests/test_web_evidence.py`

- [ ] Add failing tests for a report citing a valid evidence ID, an unknown ID, and a source whose same URL has a changed snapshot.
- [ ] Implement source collection that reads only `web_evidence` artifacts from `web_fetch`/`task` messages, validates that the cited ID exists and its excerpt matches the stored snapshot offsets, and keeps `supports_claim` as `unknown`.
- [ ] Render a Markdown evidence appendix containing evidence ID, title, URL, location, excerpt, and explicit location/support status; omit unknown IDs from the appendix and list them as unresolved.
- [ ] Run the focused source/evidence tests and confirm green.

### Task 4: Regression verification

**Files:**
- Existing targeted test files only.

- [ ] Run `pytest backend/tests/test_web_evidence.py backend/tests/test_batch_rag_evidence.py -q`.
- [ ] Run the existing Jina/web-fetch test file selected by repository discovery.
- [ ] Inspect `git diff` and `git status`; confirm no config, database, deployment, prompt, or unrelated files changed.
