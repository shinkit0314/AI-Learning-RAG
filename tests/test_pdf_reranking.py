"""Tests for scoring and reranking an unchanged batch of PDF candidates."""

from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from ai_learning_rag.document_index import SearchResult, VectorRecord
from ai_learning_rag.pdf_reranking import (
    QWEN_RERANKER_MODEL_ID,
    QWEN_RERANKER_REVISION,
    PdfRelevanceScorer,
    Qwen3PdfReranker,
    rerank_pdf_candidates,
)


def candidate(rank: int) -> SearchResult:
    identity = f"chunk-{rank}"
    fingerprint = sha256(identity.encode()).hexdigest()
    return SearchResult(
        record=VectorRecord(
            record_id=identity,
            index_id="index",
            generation_id="generation",
            document_id="pdf-paper",
            chunk_fingerprint=fingerprint,
            chunk_index=rank - 1,
            content=f"PDF passage {rank}",
            content_type="body_text",
            section_path=("Methods",),
            page_start=rank,
            page_end=rank,
            embedding_input_hash=fingerprint,
            embedding_input_token_count=3,
            vector=(1.0, 0.0),
            provenance={"schema_version": 1, "source_block_ids": [f"page-{rank}-block-1"]},
        ),
        score=1 / rank,
    )


def test_rerank_scores_the_same_candidates_and_preserves_source_and_tie_order() -> None:
    candidates = [candidate(rank) for rank in range(1, 8)]
    scorer = Mock(spec=PdfRelevanceScorer)
    scorer.score.return_value = [0.3, 0.9, 0.2, 0.9, 0.1, 0.5, 0.8]

    result = rerank_pdf_candidates("どの方法を使いましたか？", candidates, scorer=scorer)

    scorer.score.assert_called_once_with(
        "どの方法を使いましたか？", tuple(item.record.content for item in candidates)
    )
    assert result.vector_candidates == tuple(candidates)
    assert [item.vector_rank for item in result.ranked_candidates] == [2, 4, 7, 6, 1, 3, 5]
    assert [item.rerank_rank for item in result.hits] == [1, 2, 3, 4, 5]
    assert [item.result.score for item in result.hits] == [0.9, 0.9, 0.8, 0.5, 0.3]
    assert result.hits[0].result.record is candidates[1].record
    assert result.hits[0].result.record.page_start == 2
    assert result.hits[0].result.record.provenance["source_block_ids"] == ["page-2-block-1"]


def test_rerank_empty_candidates_skips_scoring() -> None:
    scorer = Mock(spec=PdfRelevanceScorer)

    result = rerank_pdf_candidates("question", [], scorer=scorer)

    assert result.vector_candidates == result.hits == ()
    scorer.score.assert_not_called()


def test_rerank_returns_all_candidates_when_fewer_than_five() -> None:
    candidates = [candidate(1), candidate(2)]
    scorer = Mock(spec=PdfRelevanceScorer)
    scorer.score.return_value = [0.2, 0.9]

    result = rerank_pdf_candidates("question", candidates, scorer=scorer)

    assert [item.result.record for item in result.hits] == [
        candidates[1].record,
        candidates[0].record,
    ]


@pytest.mark.parametrize(
    ("scores", "message"),
    [
        ([], "number of scores"),
        ([0.2, 0.1], "number of scores"),
        ([float("nan")], "non-finite score"),
        ([float("inf")], "non-finite score"),
    ],
)
def test_rerank_rejects_incomplete_or_invalid_scoring(scores: list[float], message: str) -> None:
    scorer = Mock(spec=PdfRelevanceScorer)
    scorer.score.return_value = scores

    with pytest.raises(RuntimeError, match=message):
        rerank_pdf_candidates("question", [candidate(1)], scorer=scorer)


def test_rerank_propagates_scoring_failure() -> None:
    scorer = Mock(spec=PdfRelevanceScorer)
    scorer.score.side_effect = RuntimeError("inference failed")

    with pytest.raises(RuntimeError, match="inference failed"):
        rerank_pdf_candidates("question", [candidate(1)], scorer=scorer)


def test_qwen_uses_pinned_template_and_scores_answer_tokens_in_batches(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    tokenizer = Mock()
    tokenizer.convert_tokens_to_ids.return_value = [1, 2]
    first_batch = transformers.BatchEncoding(
        {
            "input_ids": torch.tensor([[0, 5, 6], [4, 5, 6]]),
            "attention_mask": torch.tensor([[0, 1, 1], [1, 1, 1]]),
        }
    )
    second_batch = transformers.BatchEncoding(
        {"input_ids": torch.tensor([[4, 7]]), "attention_mask": torch.tensor([[1, 1]])}
    )
    tokenizer.apply_chat_template.side_effect = [first_batch, second_batch]
    load_tokenizer = Mock(return_value=tokenizer)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", load_tokenizer)
    model = Mock(
        side_effect=[
            SimpleNamespace(logits=torch.tensor([[[20.0, 0.0, 1.0]], [[20.0, 0.0, 0.0]]])),
            SimpleNamespace(logits=torch.tensor([[[20.0, 1.0, 0.0]]])),
        ]
    )
    model.to.return_value = model
    model.eval.return_value = model
    load_model = Mock(return_value=model)
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", load_model)

    scorer = Qwen3PdfReranker(device="cpu", batch_size=2, cache_dir=tmp_path, local_files_only=True)
    query = "什么是可维护性？"

    assert scorer.score(query, ["one", "two", "three"]) == pytest.approx(
        [0.7310586, 0.5, 0.2689414]
    )

    options = {
        "revision": QWEN_RERANKER_REVISION,
        "cache_dir": tmp_path,
        "local_files_only": True,
    }
    load_tokenizer.assert_called_once_with(QWEN_RERANKER_MODEL_ID, padding_side="left", **options)
    load_model.assert_called_once_with(QWEN_RERANKER_MODEL_ID, dtype=torch.float32, **options)
    model.to.assert_called_once_with(torch.device("cpu"))
    model.eval.assert_called_once_with()
    tokenizer.convert_tokens_to_ids.assert_called_once_with(["no", "yes"])
    template_options = {
        "tokenize": True,
        "padding": True,
        "truncation": False,
        "return_dict": True,
        "return_tensors": "pt",
    }
    question = {"role": "query", "content": query}
    assert tokenizer.apply_chat_template.call_args_list == [
        call(
            [
                [question, {"role": "document", "content": "one"}],
                [question, {"role": "document", "content": "two"}],
            ],
            **template_options,
        ),
        call([[question, {"role": "document", "content": "three"}]], **template_options),
    ]
    assert model.call_count == 2
    for run, batch in zip(model.call_args_list, (first_batch, second_batch), strict=True):
        assert run.kwargs["logits_to_keep"] == 1
        assert run.kwargs["use_cache"] is False
        assert torch.equal(run.kwargs["attention_mask"], batch["attention_mask"])


def test_qwen_reports_missing_checkpoint_without_retry(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    load_tokenizer = Mock(side_effect=OSError("checkpoint unavailable"))
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", load_tokenizer)

    with pytest.raises(OSError, match="checkpoint unavailable"):
        Qwen3PdfReranker(device="cpu", cache_dir=tmp_path, local_files_only=True)

    load_tokenizer.assert_called_once()
