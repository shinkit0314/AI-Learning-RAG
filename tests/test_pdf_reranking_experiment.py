"""Controlled checks for the fixed PDF reranking experiment."""

import json
import sys
from copy import deepcopy
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
from test_retrieval_evaluation import (
    make_case,
    make_dataset,
    make_identity,
    make_inventory,
    make_manifest,
    make_result,
)

from ai_learning_rag.document_index import SearchResult
from ai_learning_rag.retrieval_evaluation import EvaluationCaseType, evaluate_retrieval


@pytest.fixture
def experiment(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    return SimpleNamespace(
        runner=import_module("pdf_reranking_experiment"),
        report=import_module("pdf_reranking_report"),
    )


@pytest.fixture
def fixed_run() -> SimpleNamespace:
    manifest = make_manifest()
    identities = [make_identity(str(position)) for position in range(1, 52)]
    inventory = make_inventory(*identities)
    formal = make_case("formal", identities[0], identities[4], identities[49], identities[50])
    diagnostic = make_case("diagnostic", case_type=EvaluationCaseType.AMBIGUOUS)
    dataset = make_dataset(inventory, formal, diagnostic)
    records = [
        make_result(identity, score=1 / position, content=f"passage {position}")
        for position, identity in enumerate(identities, 1)
    ]
    baseline_rankings = {case.query_id: records[:5] for case in dataset.cases}
    reference = evaluate_retrieval(
        dataset=dataset,
        inventory=inventory,
        index_manifest=manifest,
        results_by_query=baseline_rankings,
    ).to_payload()
    return SimpleNamespace(
        dataset=dataset,
        inventory=inventory,
        manifest=manifest,
        identities=identities,
        records=records,
        active={hit.record.record_id: hit.record for hit in records},
        baseline_rankings=baseline_rankings,
        reference=reference,
    )


def replay_retriever(records: list[SearchResult]) -> Mock:
    retriever = Mock()

    def search(query: str, *, top_k: int) -> list[SearchResult]:
        # The independent Top-5 path is for timing. Quality uses the ordered Top-50 prefix.
        return list(reversed(records[:top_k])) if top_k == 5 else records[:top_k]

    retriever.search.side_effect = search
    return retriever


def test_paired_report_tracks_coverage_losses_and_diagnostic_queries(
    experiment: SimpleNamespace, fixed_run: SimpleNamespace, tmp_path: Path
) -> None:
    runner, report = experiment.runner, experiment.report
    log = report.RunLog()
    retriever = replay_retriever(fixed_run.records)
    scorer = Mock()
    scores = [1 / position for position in range(1, 51)]
    scores[49] = 2.0
    scorer.score.return_value = scores

    runner.collect_runs(fixed_run.dataset, retriever, scorer, fixed_run.active, log)
    reports = runner.evaluate_runs(
        fixed_run.dataset, fixed_run.inventory, fixed_run.manifest, fixed_run.reference, log
    )
    report.write_comparison(tmp_path, fixed_run.dataset, log, reports)

    payload = json.loads((tmp_path / "comparison.json").read_text(encoding="utf-8"))
    markdown = (tmp_path / "comparison.md").read_text(encoding="utf-8")
    [formal] = payload["formal_queries"]
    [diagnostic] = payload["diagnostic_queries"]

    assert payload["status"] == "complete"
    assert payload["metrics"]["vector"]["scored_query_count"] == 1
    assert payload["metrics"]["vector"]["diagnostic_query_count"] == 1
    assert payload["metrics"]["vector"]["recall_at_k"]["5"] == 0.5
    assert payload["metrics"]["reranked"]["recall_at_k"]["5"] == 0.5
    assert payload["metrics"]["reranked"]["mrr"] == 1.0
    assert diagnostic["metrics"] == {"vector": None, "reranked": None}
    assert formal["candidate_coverage"] == {"found": 3, "total": 4}
    assert formal["first_relevant_rank"] == {"top5_before": 1, "top5_after": 1}
    assert formal["observation_round"] == 1
    assert formal["gained_in_top5"][0]["candidate_rank"] == 50
    assert formal["gained_in_top5"][0]["top5_after"] == 1
    assert formal["lost_from_top5"][0]["top5_before"] == 5
    assert formal["lost_from_top5"][0]["rerank_rank"] == 6
    assert formal["evidence"][-1]["candidate_rank"] is None
    assert len(formal["vector_candidates"]) == len(formal["reranked_candidates"]) == 50
    assert formal["reranked_candidates"][0]["vector_rank"] == 50
    assert set(payload["timing"]["summary_ms"]) == {"vector_top5", "reranked_top5", "reranking"}
    assert all(row["count"] == 6 for row in payload["timing"]["summary_ms"].values())
    assert [sample["round"] for sample in payload["timing"]["samples_ms"]["formal"]] == [1, 2, 3]
    assert payload["quality_gate"]["decision"] == "regressed"
    assert payload["quality_gate"]["improvements"] == ["formal"]
    assert "诊断题（不计分）" in markdown
    assert "3/4" in markdown
    assert "候选 50 → 重排 1" in markdown
    assert "| diagnostic | — |" in markdown
    assert "存在退步" in markdown

    expected_calls = [
        call(case.query, top_k=depth) for case in fixed_run.dataset.cases for depth in (5, 50)
    ]
    assert retriever.search.call_args_list == expected_calls * 4
    assert len(scorer.score.call_args_list) == 8
    assert scorer.score.call_args_list[0].args[1][-1] == "passage 50"


def test_promoting_existing_evidence_can_pass_the_quality_gate(
    experiment: SimpleNamespace, fixed_run: SimpleNamespace
) -> None:
    log = experiment.report.RunLog()
    scorer = Mock()
    scores = [1 / position for position in range(1, 51)]
    scores[4] = 0.75
    scorer.score.return_value = scores
    runner = experiment.runner
    runner.collect_runs(
        fixed_run.dataset, replay_retriever(fixed_run.records), scorer, fixed_run.active, log
    )

    reports = runner.evaluate_runs(
        fixed_run.dataset, fixed_run.inventory, fixed_run.manifest, fixed_run.reference, log
    )
    payload = experiment.report.build_payload(fixed_run.dataset, log, reports)

    assert payload["quality_gate"] == {
        "decision": "improved",
        "regressions": [],
        "improvements": ["formal"],
    }
    [formal] = payload["formal_queries"]
    assert formal["gained_in_top5"] == []
    assert formal["evidence"][1]["top5_before"] == 5
    assert formal["evidence"][1]["top5_after"] == 2


@pytest.mark.parametrize("drift", ["unretrieved_label", "nonrelevant_order"])
def test_reference_rejects_label_and_order_drift_even_if_metrics_match(
    experiment: SimpleNamespace, fixed_run: SimpleNamespace, drift: str
) -> None:
    changed = deepcopy(fixed_run.reference)
    query = changed["queries"][0]
    if drift == "unretrieved_label":
        query["relevant_chunks"][-1]["source_block_ids"] = ["changed-block"]
        reason = "validated relevance labels changed"
    else:
        query["hits"][1], query["hits"][2] = query["hits"][2], query["hits"][1]
        reason = "validated vector Top-5 order changed"

    with pytest.raises(RuntimeError, match=reason):
        experiment.runner.check_reranking_control(changed, fixed_run.reference)


def test_query_failure_retains_other_results_without_formal_scores(
    experiment: SimpleNamespace, fixed_run: SimpleNamespace, tmp_path: Path
) -> None:
    runner, report = experiment.runner, experiment.report
    log = report.RunLog()
    scorer = Mock()
    scorer.score.side_effect = [RuntimeError("failed to score a batch"), [0.5] * 50] * 4

    runner.collect_runs(
        fixed_run.dataset, replay_retriever(fixed_run.records), scorer, fixed_run.active, log
    )
    reports = runner.evaluate_runs(
        fixed_run.dataset, fixed_run.inventory, fixed_run.manifest, fixed_run.reference, log
    )
    report.write_comparison(tmp_path, fixed_run.dataset, log, reports)

    payload = json.loads((tmp_path / "comparison.json").read_text(encoding="utf-8"))
    markdown = (tmp_path / "comparison.md").read_text(encoding="utf-8")
    assert payload["status"] == "incomplete"
    assert payload["metrics"] is payload["quality_gate"] is None
    assert len(payload["failures"]) == 4
    assert payload["failures"][1] == {
        "stage": "reranking",
        "query_id": "formal",
        "round": 1,
        "error": "RuntimeError",
        "message": "failed to score a batch",
    }
    assert payload["formal_queries"][0]["candidate_coverage"]["found"] == 3
    assert payload["formal_queries"][0]["gained_in_top5"] is None
    assert payload["formal_queries"][0]["lost_from_top5"] is None
    assert payload["formal_queries"][0]["reranked_candidates"] == []
    assert payload["diagnostic_queries"][0]["reranking_completed"] is True
    assert "failed to score a batch" in markdown
    assert "## 正式指标" not in markdown


@pytest.mark.parametrize("failure_stage", ["reranker_load", "baseline_validation"])
def test_cli_writes_incomplete_report_for_load_or_live_baseline_failure(
    experiment: SimpleNamespace,
    fixed_run: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    failure_stage: str,
) -> None:
    runner = experiment.runner
    dataset = tmp_path / "dataset.json"
    preview = tmp_path / "preview.json"
    reference = tmp_path / "reference.json"
    output = tmp_path / "reports"
    dataset.write_text(json.dumps(fixed_run.dataset.to_payload()), encoding="utf-8")
    preview.write_text("{}", encoding="utf-8")
    reference.write_text(json.dumps(fixed_run.reference), encoding="utf-8")
    monkeypatch.setattr(runner, "FIXED_DATASET", dataset)
    monkeypatch.setattr(
        runner,
        "evaluation_inputs_from_preview",
        Mock(return_value=(fixed_run.inventory, fixed_run.manifest, fixed_run.baseline_rankings)),
    )
    db = Mock()
    engine = Mock()
    db.create_engine.return_value = engine
    monkeypatch.setattr(runner.DatabaseSettings, "from_env", Mock(return_value=db))
    monkeypatch.setattr(runner, "read_verified_records", Mock(return_value=fixed_run.active))
    monkeypatch.setattr(runner, "load_baseline_embedder", Mock())
    records = fixed_run.records.copy()
    records[1], records[2] = records[2], records[1]
    retrieval = replay_retriever(records)
    monkeypatch.setattr(runner, "PdfRetriever", Mock(return_value=retrieval))
    scorer = Mock()
    scorer.score.return_value = [0.5] * 50
    load_scorer = Mock(return_value=scorer)
    if failure_stage == "reranker_load":
        load_scorer.side_effect = OSError("checkpoint unavailable")
    monkeypatch.setattr(runner, "Qwen3PdfReranker", load_scorer)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "pdf_reranking_experiment.py",
            "--preview",
            str(preview),
            "--reference-report",
            str(reference),
            "--output-dir",
            str(output),
            "--reranker-local-files-only",
        ],
    )

    assert runner.main() == 1
    engine.dispose.assert_called_once()
    payload = json.loads((output / "comparison.json").read_text(encoding="utf-8"))
    assert payload["status"] == "incomplete"
    assert payload["metrics"] is None
    assert payload["failures"][0]["stage"] == failure_stage
    markdown = (output / "comparison.md").read_text(encoding="utf-8")
    if failure_stage == "reranker_load":
        assert payload["failures"][0]["message"] == "checkpoint unavailable"
        assert payload["timing"]["samples_ms"] == {}
        assert "checkpoint unavailable" in markdown
        retrieval.search.assert_not_called()
    else:
        assert "validated vector Top-5 order changed" in payload["failures"][0]["message"]
        assert payload["formal_queries"][0]["reranking_completed"] is True
        assert "validated vector Top-5 order changed" in markdown
