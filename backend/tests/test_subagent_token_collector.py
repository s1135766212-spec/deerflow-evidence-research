"""Tests for SubagentTokenCollector callback handler."""

from copy import deepcopy
from unittest.mock import MagicMock
from uuid import uuid4

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from deerflow.subagents.token_collector import SubagentTokenCollector


def _make_llm_response(content="Hello", usage=None, response_metadata=None):
    """Create a mock LLM response with a message."""
    msg = MagicMock()
    msg.content = content
    msg.usage_metadata = usage
    msg.response_metadata = response_metadata or {}

    gen = MagicMock()
    gen.message = msg

    response = MagicMock()
    response.generations = [[gen]]
    return response


def _make_llm_response_from_usages(usages):
    """Create a mock LLM response with one generation per usage entry."""
    generations = []
    for usage in usages:
        msg = MagicMock()
        msg.content = "chunk"
        msg.usage_metadata = usage

        gen = MagicMock()
        gen.message = msg
        generations.append([gen])

    response = MagicMock()
    response.generations = generations
    return response


class TestSubagentTokenCollector:
    def test_collects_request_categories_using_shared_journal_measurement(self):
        collector = SubagentTokenCollector(caller="subagent:test")
        run_id = uuid4()
        messages = [[SystemMessage(content="sys"), HumanMessage(content="user"), AIMessage(content="assistant"), ToolMessage(content="tool", tool_call_id="call-1")]]
        collector.on_chat_model_start(
            {},
            messages,
            run_id=run_id,
            invocation_params={"tools": [{"name": "search", "description": "desc"}]},
        )
        collector.on_llm_end(_make_llm_response("Hi", usage={"input_tokens": 10, "output_tokens": 2, "total_tokens": 12}), run_id=run_id)

        record = collector.snapshot_records()[0]
        assert record["system_chars"] == len("sys")
        assert record["user_chars"] == len("user")
        assert record["assistant_chars"] == len("assistant")
        assert record["tool_chars"] == len("tool")
        assert record["tool_definition_chars"] > 0
        assert record["unclassified_chars"] == 0

    def test_interleaved_runs_keep_request_measurements_paired(self):
        collector = SubagentTokenCollector(caller="subagent:test")
        first, second = uuid4(), uuid4()
        collector.on_chat_model_start({}, [[HumanMessage(content="first")]], run_id=first)
        collector.on_chat_model_start({}, [[HumanMessage(content="second-longer")]], run_id=second)
        collector.on_llm_end(_make_llm_response("B", usage={"input_tokens": 2, "output_tokens": 1, "total_tokens": 3}), run_id=second)
        collector.on_llm_end(_make_llm_response("A", usage={"input_tokens": 4, "output_tokens": 1, "total_tokens": 5}), run_id=first)

        records = {record["source_run_id"]: record for record in collector.snapshot_records()}
        assert records[str(first)]["user_chars"] == len("first")
        assert records[str(second)]["user_chars"] == len("second-longer")

    def test_missing_start_records_unavailable_category_fields(self):
        collector = SubagentTokenCollector(caller="subagent:test")
        collector.on_llm_end(_make_llm_response("Hi", usage={"input_tokens": 10, "output_tokens": 2, "total_tokens": 12}), run_id=uuid4())

        record = collector.snapshot_records()[0]
        assert all(record[field] is None for field in ("system_chars", "user_chars", "assistant_chars", "tool_chars", "tool_definition_chars"))
        assert record["unclassified_chars"] is None
        assert record["unclassified_message_count"] is None

    def test_measurement_failure_is_fail_soft_and_request_is_unchanged(self, monkeypatch):
        collector = SubagentTokenCollector(caller="subagent:test")
        run_id = uuid4()
        messages = [[SystemMessage(content="sys"), HumanMessage(content="user")]]
        invocation_params = {"tools": [{"name": "search", "parameters": {"type": "object"}}]}
        messages_before = deepcopy(messages)
        invocation_before = deepcopy(invocation_params)

        def raise_measurement(*args, **kwargs):
            raise RuntimeError("measurement failure")

        monkeypatch.setattr(
            "deerflow.subagents.token_collector._rendered_request_size",
            raise_measurement,
        )
        collector.on_chat_model_start(
            {},
            messages,
            run_id=run_id,
            invocation_params=invocation_params,
        )
        collector.on_llm_end(
            _make_llm_response(
                "Hi",
                usage={"input_tokens": 10, "output_tokens": 2, "total_tokens": 12},
            ),
            run_id=run_id,
        )

        record = collector.snapshot_records()[0]
        assert record["system_chars"] is None
        assert record["user_chars"] is None
        assert messages == messages_before
        assert invocation_params == invocation_before

    def test_collects_usage_from_response(self):
        collector = SubagentTokenCollector(caller="subagent:test")
        usage = {"input_tokens": 100, "output_tokens": 50, "total_tokens": 150}
        collector.on_llm_end(_make_llm_response("Hi", usage=usage), run_id=uuid4())
        records = collector.snapshot_records()
        assert len(records) == 1
        assert records[0]["caller"] == "subagent:test"
        assert records[0]["input_tokens"] == 100
        assert records[0]["output_tokens"] == 50
        assert records[0]["total_tokens"] == 150
        assert "source_run_id" in records[0]

    def test_collects_model_name_from_response_metadata(self):
        collector = SubagentTokenCollector(caller="subagent:test")
        usage = {"input_tokens": 100, "output_tokens": 50, "total_tokens": 150}
        collector.on_llm_end(
            _make_llm_response("Hi", usage=usage, response_metadata={"model_name": "subagent-model"}),
            run_id=uuid4(),
        )

        records = collector.snapshot_records()

        assert len(records) == 1
        assert records[0]["model_name"] == "subagent-model"

    def test_collects_model_name_from_response_metadata_model_fallback(self):
        collector = SubagentTokenCollector(caller="subagent:test")
        usage = {"input_tokens": 100, "output_tokens": 50, "total_tokens": 150}
        collector.on_llm_end(
            _make_llm_response("Hi", usage=usage, response_metadata={"model": "provider-model"}),
            run_id=uuid4(),
        )

        records = collector.snapshot_records()

        assert len(records) == 1
        assert records[0]["model_name"] == "provider-model"

    def test_total_tokens_zero_uses_input_plus_output(self):
        collector = SubagentTokenCollector(caller="subagent:test")
        usage = {"input_tokens": 200, "output_tokens": 100, "total_tokens": 0}
        collector.on_llm_end(_make_llm_response("Hi", usage=usage), run_id=uuid4())
        records = collector.snapshot_records()
        assert len(records) == 1
        assert records[0]["total_tokens"] == 300

    def test_total_tokens_missing_uses_input_plus_output(self):
        collector = SubagentTokenCollector(caller="subagent:test")
        usage = {"input_tokens": 30, "output_tokens": 20}
        collector.on_llm_end(_make_llm_response("Hi", usage=usage), run_id=uuid4())
        records = collector.snapshot_records()
        assert len(records) == 1
        assert records[0]["total_tokens"] == 50

    def test_dedup_same_run_id(self):
        collector = SubagentTokenCollector(caller="subagent:test")
        run_id = uuid4()
        usage = {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}
        collector.on_llm_end(_make_llm_response("A", usage=usage), run_id=run_id)
        collector.on_llm_end(_make_llm_response("A", usage=usage), run_id=run_id)
        records = collector.snapshot_records()
        assert len(records) == 1

    def test_no_usage_no_record(self):
        collector = SubagentTokenCollector(caller="subagent:test")
        collector.on_llm_end(_make_llm_response("Hi", usage=None), run_id=uuid4())
        records = collector.snapshot_records()
        assert len(records) == 0

    def test_zero_usage_no_record(self):
        collector = SubagentTokenCollector(caller="subagent:test")
        usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
        collector.on_llm_end(_make_llm_response("Hi", usage=usage), run_id=uuid4())
        records = collector.snapshot_records()
        assert len(records) == 0

    def test_skips_empty_generation_and_records_later_usage(self):
        collector = SubagentTokenCollector(caller="subagent:test")
        response = _make_llm_response_from_usages(
            [
                None,
                {"input_tokens": 20, "output_tokens": 10, "total_tokens": 30},
            ]
        )

        collector.on_llm_end(response, run_id=uuid4())

        records = collector.snapshot_records()
        assert len(records) == 1
        assert records[0]["total_tokens"] == 30

    def test_snapshot_returns_copy(self):
        collector = SubagentTokenCollector(caller="subagent:test")
        usage = {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}
        collector.on_llm_end(_make_llm_response("Hi", usage=usage), run_id=uuid4())
        snap1 = collector.snapshot_records()
        snap2 = collector.snapshot_records()
        assert snap1 == snap2
        assert snap1 is not snap2
        # Mutating snapshot does not affect internal records
        snap1.append({"source_run_id": "fake"})
        assert len(collector.snapshot_records()) == 1

    def test_multiple_calls_accumulate(self):
        collector = SubagentTokenCollector(caller="subagent:test")
        usage = {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}
        collector.on_llm_end(_make_llm_response("A", usage=usage), run_id=uuid4())
        collector.on_llm_end(_make_llm_response("B", usage=usage), run_id=uuid4())
        records = collector.snapshot_records()
        assert len(records) == 2

    def test_different_run_ids_accumulate_separately(self):
        collector = SubagentTokenCollector(caller="subagent:test")
        usage1 = {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}
        usage2 = {"input_tokens": 20, "output_tokens": 10, "total_tokens": 30}
        collector.on_llm_end(_make_llm_response("A", usage=usage1), run_id=uuid4())
        collector.on_llm_end(_make_llm_response("B", usage=usage2), run_id=uuid4())
        records = collector.snapshot_records()
        assert len(records) == 2
        assert records[0]["total_tokens"] == 15
        assert records[1]["total_tokens"] == 30

    def test_message_without_usage_metadata_skipped(self):
        """A response where message has no usage_metadata attribute must be skipped."""
        collector = SubagentTokenCollector(caller="subagent:test")

        msg = MagicMock(spec=[])  # object without usage_metadata
        gen = MagicMock()
        gen.message = msg
        response = MagicMock()
        response.generations = [[gen]]

        collector.on_llm_end(response, run_id=uuid4())
        records = collector.snapshot_records()
        assert len(records) == 0

    def test_generation_without_message_skipped(self):
        """A generation without a message attribute must be skipped."""
        collector = SubagentTokenCollector(caller="subagent:test")

        gen = MagicMock(spec=[])  # object without message
        response = MagicMock()
        response.generations = [[gen]]

        collector.on_llm_end(response, run_id=uuid4())
        records = collector.snapshot_records()
        assert len(records) == 0
