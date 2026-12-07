"""Callback handler that collects LLM token usage within a subagent.

Each subagent execution creates its own collector. After the subagent
finishes, the collected records are transferred to the parent RunJournal
via :meth:`RunJournal.record_external_llm_usage_records`.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime
from threading import Lock
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import BaseMessage

from deerflow.runtime.journal import _REQUEST_CATEGORY_FIELDS, _rendered_request_size


class SubagentTokenCollector(BaseCallbackHandler):
    """Lightweight callback handler that collects LLM token usage within a subagent."""

    def __init__(self, caller: str):
        super().__init__()
        self.caller = caller
        self._records: list[dict[str, int | str | None]] = []
        self._counted_run_ids: set[str] = set()
        self._request_measurements: dict[str, dict[str, int | str | None]] = {}
        self._request_call_indexes: dict[str, int] = {}
        self._next_call_index = 0
        self._lock = Lock()

    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[BaseMessage]],
        *,
        run_id: Any,
        parent_run_id: Any = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Capture the child request using the lead journal's shared counter."""
        del serialized, parent_run_id, tags
        rid = str(run_id)
        try:
            measurement = _rendered_request_size(messages, kwargs.get("invocation_params"))
        except Exception:
            measurement = {field: None for field in _REQUEST_CATEGORY_FIELDS}
            measurement.update(
                {
                    "request_chars": None,
                    "request_message_chars": None,
                    "request_tools_chars": None,
                    "request_message_count": None,
                }
            )
        measurement["request_started_at"] = datetime.now(UTC).isoformat()
        measurement["provider"] = _first_string(metadata, "ls_provider")
        measurement["requested_model"] = _first_string(metadata, "ls_model_name")
        with self._lock:
            if rid not in self._request_measurements:
                self._next_call_index += 1
                self._request_call_indexes[rid] = self._next_call_index
            measurement["llm_call_index"] = self._request_call_indexes[rid]
            self._request_measurements[rid] = measurement

    def on_llm_end(
        self,
        response: Any,
        *,
        run_id: Any,
        tags: list[str] | None = None,
        **kwargs: Any,
    ) -> None:
        rid = str(run_id)
        with self._lock:
            if rid in self._counted_run_ids:
                return

        for generation in response.generations:
            for gen in generation:
                if not hasattr(gen, "message"):
                    continue
                usage = getattr(gen.message, "usage_metadata", None)
                usage_dict = dict(usage) if usage else {}
                input_tk = usage_dict.get("input_tokens", 0) or 0
                output_tk = usage_dict.get("output_tokens", 0) or 0
                total_tk = usage_dict.get("total_tokens", 0) or 0
                if total_tk <= 0:
                    total_tk = input_tk + output_tk
                if total_tk <= 0:
                    continue
                # Prompt-cache hits (needed for cache-aware cost accounting)
                details = usage_dict.get("input_token_details") or {}
                cache_read_tk = 0
                if isinstance(details, Mapping):
                    try:
                        cache_read_tk = max(int(details.get("cache_read") or 0), 0)
                    except (TypeError, ValueError):
                        cache_read_tk = 0
                # Capture the model that actually produced this response so the
                # parent journal can bucket tokens by real model rather than the
                # lead agent's resolved model
                response_metadata = getattr(gen.message, "response_metadata", None) or {}
                model_name: str | None = None
                if isinstance(response_metadata, Mapping):
                    model_name = response_metadata.get("model_name") or response_metadata.get("model")
                with self._lock:
                    self._counted_run_ids.add(rid)
                    measurement = dict(self._request_measurements.pop(rid, {}))
                    call_index = self._request_call_indexes.pop(rid, None)
                record: dict[str, int | str | None] = {
                    "source_run_id": rid,
                    "caller": self.caller,
                    "model_name": model_name,
                    "input_tokens": input_tk,
                    "output_tokens": output_tk,
                    "total_tokens": total_tk,
                    "provider": measurement.get("provider"),
                    "request_started_at": measurement.get("request_started_at"),
                    "llm_call_index": call_index,
                }
                for field in _REQUEST_CATEGORY_FIELDS:
                    record[field] = measurement.get(field)
                for field in ("request_chars", "request_message_chars", "request_tools_chars", "request_message_count"):
                    record[field] = measurement.get(field)
                # Sparse, matching the journal's per-model buckets: the key is
                # only present when the provider actually reported cache hits.
                if cache_read_tk > 0:
                    record["cache_read_tokens"] = cache_read_tk
                with self._lock:
                    self._records.append(record)
                return

    def on_llm_error(self, error: BaseException, *, run_id: Any, **kwargs: Any) -> None:
        """Drop an unfinished request pairing when the child model errors."""
        del error, kwargs
        rid = str(run_id)
        with self._lock:
            self._request_measurements.pop(rid, None)
            self._request_call_indexes.pop(rid, None)

    def clear_pending_measurements(self) -> None:
        """Release request snapshots that never received a usable response."""
        with self._lock:
            self._request_measurements.clear()
            self._request_call_indexes.clear()

    def snapshot_records(self) -> list[dict[str, int | str | None]]:
        """Return a copy of the accumulated usage records."""
        with self._lock:
            return list(self._records)


def _first_string(mapping: Any, *keys: str) -> str | None:
    if not isinstance(mapping, Mapping):
        return None
    for key in keys:
        value = mapping.get(key)
        if isinstance(value, str) and value:
            return value
    return None
