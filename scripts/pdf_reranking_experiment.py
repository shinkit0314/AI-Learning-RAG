"""Compare exact-vector and Qwen reranked Top-5 on the fixed PDF v1.0.0 dataset."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from math import isfinite
from pathlib import Path
from time import perf_counter

from pdf_embedding_experiment import check_control, load_baseline_embedder, records_by_chunk
from pdf_reranking_report import RunLog, write_comparison

from ai_learning_rag.database import DatabaseSettings
from ai_learning_rag.document_index import (
    IndexStatus,
    SearchResult,
    VectorIndexManifest,
    VectorRecord,
)
from ai_learning_rag.pdf_reranking import (
    QWEN_RERANKER_MODEL_ID,
    QWEN_RERANKER_REVISION,
    RERANK_OUTPUT_LIMIT,
    PdfRelevanceScorer,
    Qwen3PdfReranker,
    rerank_pdf_candidates,
)
from ai_learning_rag.pdf_retrieval import PdfRetriever
from ai_learning_rag.postgres_vector_index import PostgresVectorIndex
from ai_learning_rag.retrieval_evaluation import (
    CorpusInventory,
    RetrievalEvaluationDataset,
    RetrievalEvaluationReport,
    evaluate_retrieval,
    load_retrieval_evaluation_dataset,
)
from ai_learning_rag.retrieval_evaluation_preview import evaluation_inputs_from_preview

CANDIDATE_LIMIT = 50
WARMUP_RUNS = 1
TIMED_RUNS = 3
RERANKER_BATCH_SIZE = 4
FIXED_DATASET = Path(__file__).resolve().parents[1] / "configs/pdf-retrieval-evaluation-v1.json"


def check_reranking_control(actual: dict, reference: dict) -> None:
    """Verify labeled evidence and the ordered Top-5 chunk identities against v1.0.0."""
    check_control(actual, reference)
    for original, observed in zip(reference["queries"], actual["queries"], strict=True):
        query_id = original["query_id"]
        if original["relevant_chunks"] != observed["relevant_chunks"]:
            raise RuntimeError(f"the validated relevance labels changed for {query_id}")
        expected = [(hit["document_id"], hit["chunk_fingerprint"]) for hit in original["hits"]]
        found = [(hit["document_id"], hit["chunk_fingerprint"]) for hit in observed["hits"]]
        if expected != found:
            raise RuntimeError(f"the validated vector Top-5 order changed for {query_id}")


def read_verified_records(
    index: PostgresVectorIndex, manifest: VectorIndexManifest, inventory: CorpusInventory
) -> dict[str, VectorRecord]:
    """Read the active corpus before and after the paired run."""
    if (
        manifest.status is not IndexStatus.ACTIVE
        or index.get_manifest(manifest.index_id) != manifest
    ):
        raise ValueError("the active database manifest differs from the preview")
    records, _ = index.read_active_records(manifest.index_id)
    if set(records_by_chunk(records)) != set(inventory.chunks):
        raise ValueError("the active database corpus differs from the preview")
    return {record.record_id: record for record in records}


def check_vector_hits(
    hits: Sequence[SearchResult], active_records: dict[str, VectorRecord], top_k: int
) -> None:
    """Reject incomplete or duplicate rankings and records outside the verified generation."""
    record_ids = {hit.record.record_id for hit in hits}
    if len(hits) != min(top_k, len(active_records)) or len(hits) != len(record_ids):
        raise RuntimeError(f"invalid number of distinct hits for vector Top-{top_k}")
    if any(hit.record != active_records.get(hit.record.record_id) for hit in hits):
        raise RuntimeError("retrieval returned a record outside the verified active snapshot")
    if any(not isfinite(hit.score) for hit in hits):
        raise RuntimeError("retrieval returned a non-finite vector score")


def collect_runs(
    dataset: RetrievalEvaluationDataset,
    retriever: PdfRetriever,
    scorer: PdfRelevanceScorer,
    active_records: dict[str, VectorRecord],
    log: RunLog,
) -> None:
    """Run one warmup and three timed passes in the same order for both paths."""
    for pass_index in range(WARMUP_RUNS + TIMED_RUNS):
        round_number = pass_index - WARMUP_RUNS + 1
        for case in dataset.cases:
            sample: dict[str, int | float] = {"round": round_number}
            if round_number > 0:
                log.samples_ms.setdefault(case.query_id, []).append(sample)

            stage = "vector_top5"
            try:
                started = perf_counter()
                baseline = retriever.search(case.query, top_k=RERANK_OUTPUT_LIMIT)
                baseline_ms = (perf_counter() - started) * 1000
                check_vector_hits(baseline, active_records, RERANK_OUTPUT_LIMIT)
                sample["vector_top5"] = baseline_ms

                stage = "vector_top50"
                search_started = perf_counter()
                candidates = tuple(retriever.search(case.query, top_k=CANDIDATE_LIMIT))
                check_vector_hits(candidates, active_records, CANDIDATE_LIMIT)
                log.observe(case.query_id, round_number, candidates)

                stage = "reranking"
                rerank_started = perf_counter()
                result = rerank_pdf_candidates(case.query, candidates, scorer=scorer)
                # Qwen copies the scores to CPU before returning, synchronizing its GPU work.
                finished = perf_counter()
                sample["reranking"] = (finished - rerank_started) * 1000
                sample["reranked_top5"] = (finished - search_started) * 1000
                log.observe(case.query_id, round_number, candidates, result)
            except Exception as error:
                log.fail(stage, error, query_id=case.query_id, round_number=round_number)


def evaluate_runs(
    dataset: RetrievalEvaluationDataset,
    inventory: CorpusInventory,
    manifest: VectorIndexManifest,
    reference: dict,
    log: RunLog,
) -> dict[str, RetrievalEvaluationReport]:
    """Score both Top-5 orders only after the full experiment completes without failures."""
    if log.failures:
        return {}
    if any(
        query.round_number != 1 or query.reranking is None for query in log.observations.values()
    ):
        raise RuntimeError("the first timed pass is incomplete")
    vector = evaluate_retrieval(
        dataset=dataset,
        inventory=inventory,
        index_manifest=manifest,
        results_by_query={
            query_id: observation.candidates[:RERANK_OUTPUT_LIMIT]
            for query_id, observation in log.observations.items()
        },
    )
    check_reranking_control(vector.to_payload(), reference)

    reranked = evaluate_retrieval(
        dataset=dataset,
        inventory=inventory,
        index_manifest=manifest,
        results_by_query={
            query_id: [hit.result for hit in observation.reranking.hits]
            for query_id, observation in log.observations.items()
            if observation.reranking is not None
        },
    )
    return {"vector": vector, "reranked": reranked}


def run_experiment(
    args: argparse.Namespace, log: RunLog
) -> tuple[RetrievalEvaluationDataset | None, dict[str, RetrievalEvaluationReport]]:
    """Prepare the fixed corpus and models, retaining a report for setup or runtime failures."""
    dataset = None
    engine = None
    stage = "inputs"
    try:
        dataset = load_retrieval_evaluation_dataset(args.dataset)
        if args.dataset.resolve() != FIXED_DATASET and dataset != load_retrieval_evaluation_dataset(
            FIXED_DATASET
        ):
            raise ValueError("the dataset must match the fixed PDF retrieval v1.0.0 dataset")
        reference = json.loads(args.reference_report.read_text(encoding="utf-8"))
        preview = json.loads(args.preview.read_text(encoding="utf-8"))
        inventory, manifest, preview_rankings = evaluation_inputs_from_preview(preview)
        preview_report = evaluate_retrieval(
            dataset=dataset,
            inventory=inventory,
            index_manifest=manifest,
            results_by_query=preview_rankings,
        )
        check_reranking_control(preview_report.to_payload(), reference)
        log.settings["index"] = preview_report.to_payload()["index"]

        stage = "active_corpus"
        engine = DatabaseSettings.from_env().create_engine()
        index = PostgresVectorIndex(engine)
        active_records = read_verified_records(index, manifest, inventory)

        stage = "embedding_load"
        started = perf_counter()
        embedder = load_baseline_embedder(manifest)
        log.model_load_ms[stage] = (perf_counter() - started) * 1000
        retriever = PdfRetriever(index=index, manifest=manifest, embedder=embedder)

        stage = "reranker_load"
        started = perf_counter()
        scorer = Qwen3PdfReranker(
            device=args.reranker_device,
            cache_dir=args.reranker_cache_dir,
            local_files_only=args.reranker_local_files_only,
            batch_size=RERANKER_BATCH_SIZE,
        )
        log.model_load_ms[stage] = (perf_counter() - started) * 1000

        stage = "collect_runs"
        collect_runs(dataset, retriever, scorer, active_records, log)

        stage = "active_corpus"
        if read_verified_records(index, manifest, inventory) != active_records:
            raise RuntimeError("active corpus changed during the experiment")

        stage = "baseline_validation"
        return dataset, evaluate_runs(dataset, inventory, manifest, reference, log)
    except Exception as error:
        log.fail(stage, error)
        return dataset, {}
    finally:
        if engine is not None:
            engine.dispose()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=FIXED_DATASET)
    parser.add_argument("--preview", type=Path, required=True)
    parser.add_argument("--reference-report", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--reranker-device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--reranker-cache-dir", type=Path)
    parser.add_argument("--reranker-local-files-only", action="store_true")
    args = parser.parse_args()

    log = RunLog(
        settings={
            "candidate_limit": CANDIDATE_LIMIT,
            "output_limit": RERANK_OUTPUT_LIMIT,
            "warmups": WARMUP_RUNS,
            "timed_runs": TIMED_RUNS,
            "reranker": {
                "model_id": QWEN_RERANKER_MODEL_ID,
                "revision": QWEN_RERANKER_REVISION,
                "device": args.reranker_device,
                "batch_size": RERANKER_BATCH_SIZE,
            },
        }
    )
    dataset, reports = run_experiment(args, log)
    write_comparison(args.output_dir, dataset, log, reports)
    print(f"status={'complete' if reports else 'incomplete'} -> {args.output_dir}")
    return 0 if reports else 1


if __name__ == "__main__":
    raise SystemExit(main())
