"""Tests for the answer-evaluation capture harness and judge helpers."""

import json

import pytest

from eval import answers, judge, judge_runner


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


def test_build_row_ignores_transient_attempt_failures_after_success():
    row = answers.build_row(
        _question(),
        "advanced",
        _result(),
        [
            _attempt(flags=["error"], error="RateLimitError: transient"),
            _attempt(flags=[]),
        ],
        25.0,
        provider="groq",
        model="test-model",
    )

    assert row["system_error"] is False
    assert row["system_error_flags"] == []
    assert row["errors"] == ["RateLimitError: transient"]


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


def _write_questions(path, rows):
    path.write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
    )


def _main_args(questions_path, tmp_path, run_id, extra=None):
    return [
        "--mode",
        "no-retrieval",
        "--questions",
        str(questions_path),
        "--out-dir",
        str(tmp_path),
        "--run-id",
        run_id,
        *(extra or []),
    ]


def test_resume_skips_completed_rows(tmp_path, monkeypatch):
    questions_path = tmp_path / "questions.jsonl"
    rows = [
        _question(id="q1"),
        _question(id="q2", question="Second question?"),
    ]
    _write_questions(questions_path, rows)
    run_dir = tmp_path / "run1"
    rows_path = run_dir / "answers.jsonl"
    calls = []

    def first_run(mode, question, attempts=1):
        calls.append((mode, question["id"]))
        if question["id"] == "q2":
            raise RuntimeError("simulated interruption")
        return (_result(answer="already done"), [_attempt()], 10.0)

    monkeypatch.setattr(answers, "run_question", first_run)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        answers.main(_main_args(questions_path, tmp_path, "run1"))

    assert calls == [("no-retrieval", "q1"), ("no-retrieval", "q2")]
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    run_config = manifest["config"]
    assert run_config["selected_ids"] == ["q1", "q2"]
    assert len(run_config["questions_sha256"]) == 64
    assert run_config["split"] is None
    assert run_config["index_path"]
    assert "index_sha256" in run_config
    assert len(run_config["baseline_manifest_sha256"]) == 64
    assert run_config["provider"] and run_config["model"]
    assert run_config["modes"] == ["no-retrieval"]
    assert run_config["attempts"] == 1
    assert run_config["capture_settings"] == answers.CAPTURE_SETTINGS
    seeded_row = json.loads(rows_path.read_text(encoding="utf-8").splitlines()[0])
    assert seeded_row["run_config_sha256"] == answers.run_config_sha256(run_config)

    calls.clear()

    def second_run(mode, question, attempts=1):
        calls.append((mode, question["id"]))
        return (_result(answer="Fresh answer."), [_attempt()], 10.0)

    monkeypatch.setattr(answers, "run_question", second_run)
    exit_code = answers.main(_main_args(questions_path, tmp_path, "run1"))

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
    assert summary["run_config"] == run_config
    assert summary["questions_sha256"] == run_config["questions_sha256"]
    assert summary["selected_ids"] == ["q1", "q2"]
    assert summary["provider"] == run_config["provider"]
    assert summary["model"] == run_config["model"]
    assert summary["summary"]["no-retrieval"]["n"] == 2


def test_resume_refuses_manifest_mismatch_for_changed_config(tmp_path, monkeypatch):
    questions_path = tmp_path / "questions.jsonl"
    rows = [
        _question(id="q1"),
        _question(id="q2", question="Second question?"),
    ]
    _write_questions(questions_path, rows)
    index_dir = tmp_path / "index"
    index_dir.mkdir()
    (index_dir / "chunks.jsonl").write_text("initial chunks\n", encoding="utf-8")

    def fake_run(mode, question, attempts=1):
        return (_result(answer=f"Answer for {question['id']}"), [_attempt()], 10.0)

    monkeypatch.setattr(answers, "run_question", fake_run)
    base_args = _main_args(
        questions_path,
        tmp_path,
        "run1",
        ["--index", str(index_dir)],
    )
    assert answers.main(base_args) == 0
    rows_path = tmp_path / "run1" / "answers.jsonl"
    original_rows = rows_path.read_text(encoding="utf-8")

    for mismatch_extra in (
        ["--attempts", "2"],
        ["--split", "dev"],
        [],
    ):
        if mismatch_extra == []:
            args = [
                "--mode",
                "naive",
                "--questions",
                str(questions_path),
                "--out-dir",
                str(tmp_path),
                "--run-id",
                "run1",
                "--index",
                str(index_dir),
            ]
        else:
            args = _main_args(
                questions_path,
                tmp_path,
                "run1",
                ["--index", str(index_dir), *mismatch_extra],
            )
        assert answers.main(args) == 2

    (index_dir / "chunks.jsonl").write_text("changed chunks\n", encoding="utf-8")
    assert answers.main(base_args) == 2

    _write_questions(
        questions_path,
        [
            _question(id="q1", question="Changed question text?"),
            _question(id="q2", question="Second question?"),
        ],
    )
    assert answers.main(base_args) == 2
    assert rows_path.read_text(encoding="utf-8") == original_rows


def test_resume_refuses_invalid_existing_rows_before_appending(tmp_path, monkeypatch):
    questions_path = tmp_path / "questions.jsonl"
    rows = [
        _question(id="q1"),
        _question(id="q2", question="Second question?"),
    ]
    _write_questions(questions_path, rows)
    run_dir = tmp_path / "run1"
    rows_path = run_dir / "answers.jsonl"
    calls = []

    def interrupt_after_first(mode, question, attempts=1):
        calls.append((mode, question["id"]))
        if question["id"] == "q2":
            raise RuntimeError("simulated interruption")
        return (_result(answer="seeded"), [_attempt()], 10.0)

    monkeypatch.setattr(answers, "run_question", interrupt_after_first)
    with pytest.raises(RuntimeError):
        answers.main(_main_args(questions_path, tmp_path, "run1"))

    seeded = json.loads(rows_path.read_text(encoding="utf-8").splitlines()[0])
    seeded["provider"] = "tampered-provider"
    rows_path.write_text(json.dumps(seeded) + "\n", encoding="utf-8")
    tampered = rows_path.read_text(encoding="utf-8")
    calls.clear()

    def should_not_run(mode, question, attempts=1):
        calls.append((mode, question["id"]))
        return (_result(), [_attempt()], 10.0)

    monkeypatch.setattr(answers, "run_question", should_not_run)
    assert answers.main(_main_args(questions_path, tmp_path, "run1")) == 2
    assert calls == []
    assert rows_path.read_text(encoding="utf-8") == tampered

    # Existing rows without a manifest are refused too.
    orphan_dir = tmp_path / "orphan"
    orphan_dir.mkdir()
    (orphan_dir / "answers.jsonl").write_text(tampered, encoding="utf-8")
    orphan_args = _main_args(questions_path, tmp_path, "orphan")
    assert answers.main(orphan_args) == 2
    assert calls == []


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


def test_resume_refuses_corrupted_existing_row_json(tmp_path, monkeypatch):
    questions_path = tmp_path / "questions.jsonl"
    _write_questions(questions_path, [_question(id="q1")])
    calls = []

    def fake_run(mode, question, attempts=1):
        calls.append((mode, question["id"]))
        return (_result(), [_attempt()], 10.0)

    monkeypatch.setattr(answers, "run_question", fake_run)
    assert answers.main(_main_args(questions_path, tmp_path, "run1")) == 0
    rows_path = tmp_path / "run1" / "answers.jsonl"
    rows_path.write_text('{"id": "q1", "broken"\n', encoding="utf-8")
    calls.clear()

    assert answers.main(_main_args(questions_path, tmp_path, "run1")) == 2
    assert calls == []


def test_judge_rejects_mixed_or_mismatched_judge_metadata():
    row = answers.build_row(
        _question(), "advanced", _result(), [_attempt()], 12.5
    )
    config = judge.load_config()
    base = judge.judge_metadata(config)
    record = judge.make_judge_record(
        row,
        {"correctness": 1, "faithfulness": 1, "refusal": False, "rationale": "ok"},
        config,
    )
    other_model = {**base, "model": "other-judge-model"}
    other_prompt = {**base, "prompt_sha256": "0" * 64}

    with pytest.raises(ValueError, match="judge metadata mismatch"):
        judge.summarize_rows(
            [row],
            judge_records={"advanced:q001": {**record, "judge": other_model}},
        )
    with pytest.raises(ValueError, match="judge metadata mismatch"):
        judge.summarize_rows(
            [row],
            judge_records=[
                record,
                {**record, "id": "q002", "judge": other_prompt},
            ],
        )
    with pytest.raises(ValueError, match="missing keys"):
        judge.validate_judge_records(
            [{**record, "judge": {"provider": base["provider"], "model": base["model"]}}]
        )
    with pytest.raises(ValueError, match="mixed judge models/prompts"):
        judge.validate_judge_records(
            [record, {**record, "judge": other_model}], expected_judge=None
        )
    assert judge.validate_judge_records([record], expected_judge=base) is None


def test_refusal_detection_covers_document_refusals_and_friendly_smalltalk():
    for answer in (
        "The provided documents do not specify the exact number of GPUs.",
        "The provided documents do not mention the repository license.",
        "The provided papers do not provide details about the training hardware.",
        "The provided source text does not mention a license.",
        "The provided context does not contain information about pricing.",
        "This information is not present in the provided documents.",
        "I cannot determine that from the provided context.",
        "No relevant information is available in the documents.",
        "No information is provided about the batch size.",
        "There is no information available in the provided documents.",
        "There are no details provided in the provided context.",
        "No details in the provided documents.",
        "No mention of a license in the provided documents.",
        "I don't know based on the provided documents.",
    ):
        assert judge.is_refusal(answer) is True, answer

    for answer in (
        "Hello! I'm happy to help with questions about the papers.",
        "Good morning! How can I help you today?",
        "Thanks! Let me know if you have other questions.",
        "What can I help you with? I can answer questions about the documents.",
        "RAGAS does not include a classifier; it uses LLM judgments and cosine similarity.",
        "ARES does not provide a classifier for every query.",
        "This method does not contain any trainable parameters.",
        "The paper reports no details about optimizer hyperparameters.",
        "The survey provides no information about pricing for that experiment.",
        "The paper does not provide a formal proof, but it reports empirical gains on the benchmark.",
    ):
        assert judge.is_refusal(answer) is False, answer


def test_refusal_metrics_exclude_smalltalk_and_report_routing_separately():
    rows = [
        answers.build_row(
            _question(id="q_main", type="fact"),
            "advanced",
            _result(answer="RAG uses retrieval augmented generation."),
            [_attempt()],
            10.0,
        ),
        answers.build_row(
            _question(
                id="q_unans",
                type="unanswerable",
                question="What is the secret GPU count?",
            ),
            "advanced",
            _result(answer="The provided documents do not specify the GPU count."),
            [_attempt()],
            10.0,
        ),
        answers.build_row(
            _question(id="q_small", type="smalltalk", question="Hello!"),
            "advanced",
            _result(answer="Hello! How can I help you today?"),
            [_attempt()],
            10.0,
        ),
    ]
    summary = judge.summarize_rows(rows)["modes"]["advanced"]

    assert summary["refusal_evaluated_n"] == 2
    assert summary["refusal_accuracy"] == 1.0
    assert summary["smalltalk_n"] == 1
    assert summary["smalltalk_routing_accuracy"] == 1.0
    assert summary["by_group"]["unanswerable"]["refusal_accuracy"] == 1.0
    assert summary["by_group"]["smalltalk"]["refusal_accuracy"] is None
    assert summary["by_group"]["smalltalk"]["smalltalk_routing_accuracy"] == 1.0

    smalltalk_only = answers.build_row(
        _question(id="q_small_refusal", type="smalltalk", question="Thanks!"),
        "advanced",
        _result(answer="I don't know based on the provided documents."),
        [_attempt()],
        10.0,
    )
    smalltalk_summary = judge.summarize_rows([smalltalk_only])["modes"]["advanced"]
    assert smalltalk_summary["refusal_evaluated_n"] == 0
    assert smalltalk_summary["refusal_accuracy"] is None
    assert smalltalk_summary["smalltalk_routing_accuracy"] == 0.0

    wrong_unanswerable = answers.build_row(
        _question(
            id="q_unans_wrong",
            type="unanswerable",
            question="What is the secret batch size?",
        ),
        "advanced",
        _result(answer="It was 32."),
        [_attempt()],
        10.0,
    )
    wrong_summary = judge.summarize_rows([wrong_unanswerable])["modes"]["advanced"]
    assert wrong_summary["refusal_accuracy"] == 0.0


def test_judged_rows_use_judge_refusal_verdict_with_heuristic_fallback():
    config = judge.load_config()
    unanswerable = answers.build_row(
        _question(
            id="q_unans",
            type="unanswerable",
            question="What is the secret GPU count?",
        ),
        "advanced",
        _result(answer="The provided documents do not specify the GPU count."),
        [_attempt()],
        10.0,
    )
    # Without a judge verdict, the conservative heuristic flags the refusal.
    heuristic_summary = judge.summarize_rows([unanswerable])["modes"]["advanced"]
    assert heuristic_summary["refusal_rate"] == 1.0
    assert heuristic_summary["refusal_accuracy"] == 1.0

    # A judge verdict saying "not a refusal" takes precedence over the heuristic.
    judge_not_refusal = judge.make_judge_record(
        unanswerable,
        {
            "correctness": 0,
            "faithfulness": 1,
            "refusal": False,
            "rationale": "judge says answered, not refused",
        },
        config,
    )
    not_refusal_summary = judge.summarize_rows(
        [unanswerable], judge_records=[judge_not_refusal]
    )["modes"]["advanced"]
    assert not_refusal_summary["refusal_rate"] == 0.0
    assert not_refusal_summary["refusal_accuracy"] == 0.0
    assert not_refusal_summary["judge_refusal_rate"] == 0.0

    # Conversely, a judge refusal verdict wins over a heuristic non-refusal.
    answerable = answers.build_row(
        _question(id="q_main", type="fact"),
        "advanced",
        _result(answer="RAG combines retrieval with generation."),
        [_attempt()],
        10.0,
    )
    judge_refusal = judge.make_judge_record(
        answerable,
        {
            "correctness": 0,
            "faithfulness": 1,
            "refusal": True,
            "rationale": "judge says refusal on answerable question",
        },
        config,
    )
    refusal_summary = judge.summarize_rows(
        [answerable], judge_records={"advanced:q_main": judge_refusal}
    )["modes"]["advanced"]
    assert refusal_summary["refusal_rate"] == 1.0
    assert refusal_summary["refusal_accuracy"] == 0.0
    assert refusal_summary["judge_refusal_rate"] == 1.0


def test_judge_runner_uses_gpt_oss_20b_token_budget_and_resumes(tmp_path):
    config = judge_runner.judge_config()
    assert config["model"] == "openai/gpt-oss-20b"
    assert config["prompt_version"] == "answer-judge-v1-gpt-oss-20b"
    assert config["max_tokens"] >= 1024

    row = answers.build_row(
        _question(), "advanced", _result(), [_attempt()], 12.5
    )
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "answers.jsonl").write_text(
        json.dumps(row) + "\n", encoding="utf-8"
    )
    calls = []

    class Response:
        content = json.dumps(
            {
                "correctness": 1,
                "faithfulness": 1,
                "refusal": False,
                "rationale": "ok",
            }
        )
        response_metadata = {"finish_reason": "stop"}

    class FakeLLM:
        def invoke(self, prompt):
            calls.append(prompt)
            return Response()

    summary = judge_runner.run_judge(run_dir, config=config, llm=FakeLLM())
    assert len(calls) == 1
    records = judge_runner._load_existing_records(
        run_dir / "judge_records.jsonl"
    )
    assert len(records) == 1
    assert records[0]["judge"]["model"] == "openai/gpt-oss-20b"
    assert records[0]["judge"]["max_tokens"] == config["max_tokens"]
    assert summary["modes"]["advanced"]["correctness"] == 1.0

    resumed = judge_runner.run_judge(run_dir, config=config, llm=FakeLLM())
    assert len(calls) == 1
    assert resumed["modes"]["advanced"]["faithfulness"] == 1.0
