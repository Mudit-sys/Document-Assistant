"""Tests for the answer-evaluation capture harness and judge helpers."""

import json

import pytest

from eval import answers, judge


def _question(**overrides):
    row = {
        "id": "q001",
        "split": "dev",
        "type": "fact",
        "question": "What is RAG?",
        "chat_history": "",
        "reference": "Retrieval augmented generation.",
        "gold": [["paper.pdf", 1]],
    }
    row.update(overrides)
    return row


def _result(**overrides):
    result = {
        "answer": "Answer [C2].",
        "suggestions": [],
        "citations": [{"chunk_id": "sha1:a", "source_file": "a.pdf", "page": 0}],
        "trace": [{"step": "generate", "decision": "answered", "detail": {}}],
        "usage": {"llm_calls": 1, "retries": 0},
        "latency_ms": 12,
        "captured_context": [
            {
                "chunk_id": "sha1:a",
                "source_file": "a.pdf",
                "page": 0,
                "page_content": "first context",
            },
            {
                "chunk_id": "sha1:b",
                "source_file": "paper.pdf",
                "page": 1,
                "page_content": "second context",
            },
        ],
    }
    result.update(overrides)
    return result


def _attempt(flags=None, error=None):
    return {
        "attempt": 1,
        "wall_latency_ms": 12.5,
        "pipeline_latency_ms": 12,
        "ok": True,
        "error": error,
        "system_error_flags": flags or [],
    }


def test_inline_citations_parse_markers_from_answer_not_fallback_citations():
    markers, inline, invalid = answers.parse_inline_markers(
        "See [C2], then [C1], again [C2], and [C9].",
        _result()["captured_context"],
    )

    assert markers == [2, 1, 2, 9]
    assert [item["index"] for item in inline] == [2, 1]
    assert inline[0]["source_file"] == "paper.pdf"
    assert inline[0]["page"] == 1
    assert inline[0]["valid"] is True
    assert invalid == [{"marker": "[C9]", "index": 9, "reason": "out_of_range"}]


def test_detect_system_errors_flags_all_error_categories():
    trace = [
        {"step": "sparse", "decision": "0 candidates", "detail": {"error": "bm25 down"}},
        {"step": "rerank", "decision": "fallback", "detail": {"error": "model down"}},
        {"step": "retrieve", "decision": "x", "detail": {"sparse_error": "s", "rerank_error": "r"}},
        {"step": "timeout", "decision": "agent timed out", "detail": {}},
        {"step": "error", "decision": "agent failed", "detail": {"error": "boom"}},
    ]

    flags = answers.detect_system_errors(_result(trace=trace))

    assert flags == ["error", "rerank_error", "sparse_error", "timeout"]
    assert answers.detect_system_errors(None, RuntimeError("boom")) == ["error"]
    assert answers.detect_system_errors(_result()) == []


def test_run_question_records_attempts_errors_and_wall_latency():
    calls = []

    def runner(mode, question):
        calls.append((mode, question["id"]))
        if len(calls) == 1:
            raise RuntimeError("transient failure")
        return _result()

    result, attempts, total_wall_ms = answers.run_question(
        "advanced", _question(), attempts=2, runner=runner
    )

    assert calls == [("advanced", "q001"), ("advanced", "q001")]
    assert result is not None
    assert len(attempts) == 2
    assert attempts[0]["ok"] is False
    assert attempts[0]["error"] == "RuntimeError: transient failure"
    assert attempts[0]["system_error_flags"] == ["error"]
    assert attempts[1]["ok"] is True
    assert attempts[1]["system_error_flags"] == []
    assert all(item["wall_latency_ms"] >= 0 for item in attempts)
    assert total_wall_ms >= sum(item["wall_latency_ms"] for item in attempts) * 0.9


def test_build_row_captures_full_context_citations_and_errors():
    row = answers.build_row(
        _question(),
        "advanced",
        _result(
            trace=[
                {
                    "step": "rerank",
                    "decision": "fallback to fused",
                    "detail": {"error": "RuntimeError: reranker down"},
                },
                {"step": "generate", "decision": "answered", "detail": {}},
            ]
        ),
        [
            _attempt(
                flags=["rerank_error"],
                error="rerank: RuntimeError: reranker down",
            )
        ],
        12.5,
        provider="groq",
        model="test-model",
    )

    assert row["completed"] is True
    assert row["id"] == "q001"
    assert row["mode"] == "advanced"
    assert row["answer"] == "Answer [C2]."
    assert row["context"] == _result()["captured_context"]
    assert row["citations"] == _result()["citations"]
    assert row["trace"]
    assert row["usage"] == {"llm_calls": 1, "retries": 0}
    assert row["attempts"][0]["wall_latency_ms"] == 12.5
    assert row["total_wall_latency_ms"] == 12.5
    assert row["system_error"] is True
    assert row["system_error_flags"] == ["rerank_error"]
    assert row["errors"] == ["rerank: RuntimeError: reranker down"]
    assert [item["index"] for item in row["inline_citations"]] == [2]
    assert row["gold_pages"] == [{"source_file": "paper.pdf", "page": 1}]
    assert row["provider"] == "groq"
    assert row["model"] == "test-model"


def test_run_pipeline_passes_eval_safe_params(monkeypatch):
    captured = {}

    def fake_advanced(request):
        captured.update(request)
        return _result()

    monkeypatch.setattr(answers.advanced, "run", fake_advanced)
    answers.run_pipeline("advanced-top3", _question())

    assert captured["chat_id"] == "eval"
    assert captured["prompt_suffix"] == ""
    assert captured["allow_web_fallback"] is False
    assert captured["capture_context"] is True
    assert captured["rerank_k"] == 3
    assert captured["query"] == "What is RAG?"


def test_resume_skips_completed_rows(tmp_path, monkeypatch):
    questions_path = tmp_path / "questions.jsonl"
    rows = [
        _question(id="q1"),
        _question(id="q2", question="Second question?"),
    ]
    questions_path.write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
    )
    run_dir = tmp_path / "run1"
    run_dir.mkdir()
    completed_row = {
        "id": "q1",
        "mode": "no-retrieval",
        "completed": True,
        "answer": "already done",
    }
    rows_path = run_dir / "answers.jsonl"
    rows_path.write_text(json.dumps(completed_row) + "\n", encoding="utf-8")

    calls = []

    def fake_run_question(mode, question, attempts=1):
        calls.append((mode, question["id"]))
        return (
            _result(answer="Fresh answer."),
            [_attempt()],
            10.0,
        )

    monkeypatch.setattr(answers, "run_question", fake_run_question)
    exit_code = answers.main(
        [
            "--mode",
            "no-retrieval",
            "--questions",
            str(questions_path),
            "--out-dir",
            str(tmp_path),
            "--run-id",
            "run1",
        ]
    )

    assert exit_code == 0
    assert calls == [("no-retrieval", "q2")]
    written = [
        json.loads(line)
        for line in rows_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert [row["id"] for row in written] == ["q1", "q2"]
    assert written[0]["answer"] == "already done"
    assert written[1]["answer"] == "Fresh answer."
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["judge_config"]["model"] == judge.load_config()["model"]
    assert summary["summary"]["no-retrieval"]["n"] == 2


def test_judge_config_and_request_record_model_and_prompt():
    config = judge.load_config()
    metadata = judge.judge_metadata(config)
    assert metadata["model"] == config["model"]
    assert metadata["provider"] == config["provider"]
    assert metadata["prompt_version"] == config["prompt_version"]
    assert len(metadata["prompt_sha256"]) == 64

    request = judge.build_judge_request(
        {
            **_question(),
            "mode": "advanced",
            "group": "main",
            "answer": "Answer [C1].",
            "context": _result()["captured_context"],
        },
        config,
    )
    assert request["judge"] == metadata
    assert "What is RAG?" in request["prompt"]
    assert "Answer [C1]." in request["prompt"]
    assert "[C1] a.pdf p.0" in request["prompt"]


def test_judge_parse_response_and_metrics():
    parsed = judge.parse_judge_response(
        '```json\n{"correctness": 1, "faithfulness": 0, "refusal": false, "rationale": "x"}\n```'
    )
    assert parsed == {
        "correctness": 1,
        "faithfulness": 0,
        "refusal": False,
        "rationale": "x",
    }
    for bad in (
        "",
        "not json",
        '{"correctness": 2, "faithfulness": 0, "refusal": false}',
        '{"correctness": 1, "faithfulness": 0, "refusal": "no"}',
    ):
        with pytest.raises(ValueError):
            judge.parse_judge_response(bad)

    row = answers.build_row(
        _question(),
        "advanced",
        _result(answer="Answer [C2]."),
        [_attempt()],
        12.5,
    )
    citations = judge.citation_metrics(row)
    assert citations["has_inline_citation"] is True
    assert citations["inline_citation_count"] == 1
    assert citations["cites_gold_page"] is True
    assert citations["cited_gold_page_recall"] == 1.0
    assert judge.is_refusal("I don't know based on the provided documents.") is True
    assert judge.is_refusal("Answer [C2].") is False

    judge_records = {
        "advanced:q001": {
            "correctness": 1,
            "faithfulness": 0,
            "refusal": False,
            "judge": judge.judge_metadata(judge.load_config()),
        }
    }
    record = judge.make_judge_record(
        row,
        {"correctness": 1, "faithfulness": 0, "refusal": False, "rationale": "x"},
    )
    assert record["judge"]["model"] == judge.load_config()["model"]
    assert record["correctness"] == 1
    summary = judge.summarize_rows([row], judge_records=judge_records)
    advanced = summary["modes"]["advanced"]
    assert advanced["correctness"] == 1.0
    assert advanced["faithfulness"] == 0.0
    assert advanced["refusal_rate"] == 0.0
    assert advanced["refusal_accuracy"] == 1.0
    assert advanced["judge"]["model"] == judge.load_config()["model"]
