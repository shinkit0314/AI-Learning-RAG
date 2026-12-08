"""Render the fixed reranking experiment, including incomplete runs."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median

from pdf_embedding_experiment import write_json
from pdf_hybrid_experiment import hit_trace

from ai_learning_rag.document_index import SearchResult
from ai_learning_rag.pdf_reranking import RERANK_OUTPUT_LIMIT, PdfRerankingResult
from ai_learning_rag.retrieval_evaluation import (
    ChunkIdentity,
    EvaluationCaseType,
    RetrievalEvaluationCase,
    RetrievalEvaluationDataset,
    RetrievalEvaluationReport,
)

TIMING_LABELS = {
    "vector_top5": "向量 Top-5",
    "reranked_top5": "Top-50 重排全程",
    "reranking": "重排阶段",
}
MODEL_LOAD_LABELS = {"embedding_load": "Embedding", "reranker_load": "重排器"}


@dataclass(frozen=True, slots=True)
class QueryObservation:
    round_number: int
    candidates: tuple[SearchResult, ...]
    reranking: PdfRerankingResult | None


@dataclass(slots=True)
class RunLog:
    """Retain successful observations and failures even when formal scoring is blocked."""

    settings: dict = field(default_factory=dict)
    observations: dict[str, QueryObservation] = field(default_factory=dict)
    samples_ms: dict[str, list[dict[str, int | float]]] = field(default_factory=dict)
    model_load_ms: dict[str, float] = field(default_factory=dict)
    failures: list[dict] = field(default_factory=list)

    def observe(
        self,
        query_id: str,
        round_number: int,
        candidates: tuple[SearchResult, ...],
        reranking: PdfRerankingResult | None = None,
    ) -> None:
        previous = self.observations.get(query_id)
        prefer_timed = previous is not None and previous.round_number < 1 <= round_number
        if previous is None or (
            reranking is not None and (previous.reranking is None or prefer_timed)
        ):
            self.observations[query_id] = QueryObservation(round_number, candidates, reranking)

    def fail(
        self,
        stage: str,
        error: Exception,
        *,
        query_id: str | None = None,
        round_number: int | None = None,
    ) -> None:
        self.failures.append(
            {
                "stage": stage,
                "query_id": query_id,
                "round": round_number,
                "error": type(error).__name__,
                "message": str(error),
            }
        )


def _ranks(hits: Sequence[SearchResult]) -> dict[ChunkIdentity, int]:
    return {
        ChunkIdentity(hit.record.document_id, hit.record.chunk_fingerprint): rank
        for rank, hit in enumerate(hits, 1)
    }


def _visible_rank(rank: int | None) -> int | None:
    return rank if rank is not None and rank <= RERANK_OUTPUT_LIMIT else None


def _query_trace(case: RetrievalEvaluationCase, observation: QueryObservation | None) -> dict:
    candidates = observation.candidates if observation is not None else ()
    result = observation.reranking if observation is not None else None
    reranked_hits = [hit.result for hit in result.ranked_candidates] if result else []
    vector_ranks, reranked_ranks = _ranks(candidates), _ranks(reranked_hits)
    evidence = []
    for reference in case.relevant_chunks:
        vector_rank = vector_ranks.get(reference.identity)
        reranked_rank = reranked_ranks.get(reference.identity)
        evidence.append(
            {
                **reference.identity.to_payload(),
                "sample_id": reference.sample_id,
                "page_start": reference.page_start,
                "page_end": reference.page_end,
                "source_block_ids": list(reference.source_block_ids),
                "candidate_rank": vector_rank,
                "rerank_rank": reranked_rank,
                "top5_before": _visible_rank(vector_rank),
                "top5_after": _visible_rank(reranked_rank),
            }
        )

    reranked_trace = hit_trace(reranked_hits)
    if result is not None:
        for row, hit in zip(reranked_trace, result.ranked_candidates, strict=True):
            row["vector_rank"] = hit.vector_rank

    observed_gain = (
        [row for row in evidence if row["top5_before"] is None and row["top5_after"] is not None]
        if result is not None
        else None
    )
    return {
        "query_id": case.query_id,
        "query": case.query,
        "case_type": case.case_type.value,
        "observation_round": observation.round_number if observation else None,
        "reranking_completed": result is not None,
        "candidate_coverage": {
            "found": sum(row["candidate_rank"] is not None for row in evidence)
            if observation
            else None,
            "total": len(evidence),
        },
        "first_relevant_rank": {
            field: min((row[field] for row in evidence if row[field] is not None), default=None)
            for field in ("top5_before", "top5_after")
        },
        "gained_in_top5": observed_gain,
        "lost_from_top5": (
            [
                row
                for row in evidence
                if row["top5_before"] is not None and row["top5_after"] is None
            ]
            if result is not None
            else None
        ),
        "evidence": evidence,
        "vector_candidates": hit_trace(candidates),
        "reranked_candidates": reranked_trace,
    }


def _quality_gate(queries: list[dict]) -> dict:
    regressions = []
    improvements = []
    for row in queries:
        if row["first_relevant_rank"]["top5_after"] != 1 or row["lost_from_top5"]:
            regressions.append(
                {
                    "query_id": row["query_id"],
                    "first_result_relevant": row["first_relevant_rank"]["top5_after"] == 1,
                    "lost_direct_evidence": row["lost_from_top5"],
                }
            )
        if row["gained_in_top5"] or any(
            evidence["top5_before"] in (4, 5)
            and evidence["top5_after"] is not None
            and evidence["top5_after"] <= 3
            for evidence in row["evidence"]
        ):
            improvements.append(row["query_id"])
    decision = "regressed" if regressions else "improved" if improvements else "unchanged"
    return {"decision": decision, "regressions": regressions, "improvements": improvements}


def _timing_summary(samples: Sequence[dict[str, int | float]]) -> dict:
    timings = {}
    for key in TIMING_LABELS:
        values = [sample[key] for sample in samples if key in sample]
        if values:
            timings[key] = {
                "count": len(values),
                "median": median(values),
                "min": min(values),
                "max": max(values),
            }
    return timings


def build_payload(
    dataset: RetrievalEvaluationDataset | None,
    log: RunLog,
    reports: dict[str, RetrievalEvaluationReport],
) -> dict:
    """Share the same evidence and status between the JSON and Markdown reports."""
    per_method = {name: report.to_payload() for name, report in reports.items()}
    query_metrics = {
        name: {row["query_id"]: row["metrics"] for row in payload["queries"]}
        for name, payload in per_method.items()
    }
    formal, diagnostic = [], []
    for case in dataset.cases if dataset else ():
        row = _query_trace(case, log.observations.get(case.query_id))
        row["metrics"] = {name: metrics[case.query_id] for name, metrics in query_metrics.items()}
        rows = formal if case.case_type is EvaluationCaseType.ANSWERABLE else diagnostic
        rows.append(row)

    return {
        "schema_version": "pdf-reranking-comparison-v1",
        "status": "complete" if reports else "incomplete",
        "dataset": (
            {
                "dataset_id": dataset.dataset_id,
                "version": dataset.dataset_version,
                "corpus": dataset.corpus.to_payload(),
            }
            if dataset
            else None
        ),
        "settings": log.settings,
        "metrics": {name: report["metrics"] for name, report in per_method.items()} or None,
        "quality_gate": _quality_gate(formal) if reports else None,
        "timing": {
            "model_load_ms": log.model_load_ms,
            "summary_ms": _timing_summary(
                [sample for samples in log.samples_ms.values() for sample in samples]
            ),
            "samples_ms": log.samples_ms,
        },
        "formal_queries": formal,
        "diagnostic_queries": diagnostic,
        "failures": log.failures,
    }


def _rank_text(rank: int | float | None) -> str:
    return "—" if rank is None else str(rank)


def _evidence_text(rows: list[dict] | None) -> str:
    if rows is None:
        return "未完成"
    return (
        "、".join(
            f"{row['sample_id']} p.{row['page_start']} {row['chunk_fingerprint'][:12]} "
            f"（候选 {_rank_text(row['candidate_rank'])} → 重排 {_rank_text(row['rerank_rank'])}）"
            for row in rows
        )
        or "—"
    )


def _query_table(rows: list[dict]) -> list[str]:
    lines = [
        "| 题目 | 候选覆盖 | 首个相关名次（前 → 后） | 前五新增 | 前五丢失 |",
        "| --- | ---: | --- | --- | --- |",
    ]
    for row in rows:
        coverage = row["candidate_coverage"]
        first = row["first_relevant_rank"]
        found = "—"
        if coverage["found"] is not None and coverage["total"]:
            found = f"{coverage['found']}/{coverage['total']}"
        after = _rank_text(first["top5_after"]) if row["reranking_completed"] else "未完成"
        lines.append(
            f"| {row['query_id']} | {found} | {_rank_text(first['top5_before'])} → {after} | "
            f"{_evidence_text(row['gained_in_top5'])} | {_evidence_text(row['lost_from_top5'])} |"
        )
    return lines


def render_markdown(payload: dict) -> str:
    complete = payload["status"] == "complete"
    lines = ["# 5.4 · PDF 检索重排对照", "", f"状态：{'完整' if complete else '未完成'}", ""]
    if payload["settings"].get("fixture"):
        lines += ["此报告使用可控输入和固定打分演示，计时及分数仅供核对报告结构。", ""]
    if payload["dataset"] is not None:
        dataset = payload["dataset"]
        lines += [
            f"- 题集 {dataset['dataset_id']}@{dataset['version']}",
            f"- 语料指纹 {dataset['corpus']['chunk_set_fingerprint']}",
            "",
        ]
    if complete:
        lines += [
            "## 正式指标",
            "",
            "| 路径 | 正式题 | 诊断题 | Recall@1 | Recall@3 | Recall@5 | MRR@5 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for name, metrics in payload["metrics"].items():
            recall = metrics["recall_at_k"]
            lines.append(
                f"| {name} | {metrics['scored_query_count']} | "
                f"{metrics['diagnostic_query_count']} | "
                f"{recall['1']:.4f} | {recall['3']:.4f} | {recall['5']:.4f} | "
                f"{metrics['mrr']:.4f} |"
            )
        decision = {"improved": "改善", "unchanged": "未达到改善门槛", "regressed": "存在退步"}
        gate = payload["quality_gate"]
        regressed = "、".join(row["query_id"] for row in gate["regressions"]) or "—"
        improved = "、".join(gate["improvements"]) or "—"
        lines += [
            "",
            f"逐题门槛（固定标注自动判定）：{decision[gate['decision']]}。",
            f"发现退步的题：{regressed}。找回或提前直接证据的题：{improved}。",
            "可能等价的证据按原 PDF 人工复核。",
            "",
        ]
    else:
        lines += ["正式指标待完整有效的评测。本报告保留已取得的结果。", ""]

    lines += ["## 正式题逐题证据", "", *_query_table(payload["formal_queries"]), ""]
    lines += ["## 诊断题（不计分）", "", *_query_table(payload["diagnostic_queries"]), ""]
    timing = payload["timing"]
    lines += ["## 耗时（毫秒）", ""]
    for name, elapsed in timing["model_load_ms"].items():
        lines.append(f"- {MODEL_LOAD_LABELS[name]} 首次加载 {elapsed:.2f} 毫秒")
    lines += [
        "",
        "| 路径 | 样本数 | 中位数 | 最小至最大 |",
        "| --- | ---: | ---: | --- |",
    ]
    for name, summary in timing["summary_ms"].items():
        lines.append(
            f"| {TIMING_LABELS[name]} | {summary['count']} | {summary['median']:.2f} | "
            f"{summary['min']:.2f}–{summary['max']:.2f} |"
        )
    if timing["samples_ms"]:
        lines += [
            "",
            "| 题目 | 向量 Top-5 中位数 | 重排全程中位数 | 重排阶段中位数 |",
            "| --- | ---: | ---: | ---: |",
        ]
    for query_id, samples in timing["samples_ms"].items():
        summaries = _timing_summary(samples)
        cells = [
            f"{summaries[name]['median']:.2f}" if name in summaries else "—"
            for name in TIMING_LABELS
        ]
        lines.append(f"| {query_id} | {' | '.join(cells)} |")

    lines += ["", "## 失败记录", ""]
    if payload["failures"]:
        lines += ["| 阶段 | 题目 | 轮次 | 原因 |", "| --- | --- | --- | --- |"]
        for failure in payload["failures"]:
            message = " ".join(failure["message"].splitlines()).replace("|", r"\|")
            round_number = failure["round"]
            label = "热身" if round_number == 0 else _rank_text(round_number)
            lines.append(
                f"| {failure['stage']} | {failure['query_id'] or '—'} | {label} | "
                f"{failure['error']} {message} |"
            )
    else:
        lines.append("无。")
    lines += ["", "候选完整名次、PDF 来源和原始计时见 [comparison.json](comparison.json)。", ""]
    return "\n".join(lines)


def write_comparison(
    output_dir: Path,
    dataset: RetrievalEvaluationDataset | None,
    log: RunLog,
    reports: dict[str, RetrievalEvaluationReport],
) -> None:
    payload = build_payload(dataset, log, reports)
    markdown = render_markdown(payload)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "comparison.json", payload)
    (output_dir / "comparison.md").write_text(markdown, encoding="utf-8")
