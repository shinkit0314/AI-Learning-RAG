"""Score and rerank the existing candidates for one PDF retrieval query."""

from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import Protocol

from ai_learning_rag.document_index import SearchResult
from ai_learning_rag.embedding import default_model_cache_dir

RERANK_OUTPUT_LIMIT = 5
QWEN_RERANKER_MODEL_ID = "Qwen/Qwen3-Reranker-0.6B"
QWEN_RERANKER_REVISION = "e61197ed45024b0ed8a2d74b80b4d909f1255473"
QWEN_RERANKER_MAX_INPUT_TOKENS = 8192


class PdfRelevanceScorer(Protocol):
    """Return one relevance score per passage, in the given order."""

    def score(self, query: str, passages: Sequence[str]) -> Sequence[float]: ...


@dataclass(frozen=True, slots=True)
class RerankedPdfHit:
    """The original candidate's identity and both positions in the comparison."""

    result: SearchResult
    vector_rank: int
    rerank_rank: int


@dataclass(frozen=True, slots=True)
class PdfRerankingResult:
    """The shared candidate batch and the completed reranking."""

    vector_candidates: tuple[SearchResult, ...]
    ranked_candidates: tuple[RerankedPdfHit, ...]

    @property
    def hits(self) -> tuple[RerankedPdfHit, ...]:
        """Return at most five hits while retaining deeper ranks for diagnosis."""
        return self.ranked_candidates[:RERANK_OUTPUT_LIMIT]


def rerank_pdf_candidates(
    query: str,
    candidates: Sequence[SearchResult],
    *,
    scorer: PdfRelevanceScorer,
) -> PdfRerankingResult:
    """Score candidate text and preserve its vector order when scores tie."""
    if not query.strip():
        raise ValueError("query must not be blank")

    vector_candidates = tuple(candidates)
    if not vector_candidates:
        return PdfRerankingResult(vector_candidates=(), ranked_candidates=())

    passages = tuple(candidate.record.content for candidate in vector_candidates)
    scores = tuple(scorer.score(query, passages))
    if len(scores) != len(vector_candidates):
        raise RuntimeError("reranker returned a different number of scores than candidates")
    if not all(isfinite(score) for score in scores):
        raise RuntimeError("reranker returned a non-finite score")

    by_relevance = sorted(enumerate(scores, start=1), key=lambda pair: -pair[1])
    ranked_candidates = tuple(
        RerankedPdfHit(
            result=SearchResult(record=vector_candidates[vector_rank - 1].record, score=score),
            vector_rank=vector_rank,
            rerank_rank=rerank_rank,
        )
        for rerank_rank, (vector_rank, score) in enumerate(by_relevance, start=1)
    )
    return PdfRerankingResult(
        vector_candidates=vector_candidates,
        ranked_candidates=ranked_candidates,
    )


class Qwen3PdfReranker:
    """Score PDF passages with the pinned Qwen reranker's yes/no token logits."""

    def __init__(
        self,
        *,
        device: str = "cuda",
        batch_size: int = 4,
        cache_dir: Path | None = None,
        local_files_only: bool = False,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("reranker batch_size must be greater than zero")
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as error:
            raise RuntimeError("The reranker requires the local-embedding extra.") from error

        self._torch = torch
        self._device = torch.device(device)
        self._batch_size = batch_size
        options = {
            "revision": QWEN_RERANKER_REVISION,
            "cache_dir": cache_dir if cache_dir is not None else default_model_cache_dir(),
            "local_files_only": local_files_only,
        }
        self._tokenizer = AutoTokenizer.from_pretrained(
            QWEN_RERANKER_MODEL_ID, padding_side="left", **options
        )
        self._answer_ids = self._tokenizer.convert_tokens_to_ids(["no", "yes"])
        dtype = torch.float32 if self._device.type == "cpu" else torch.float16
        self._model = (
            AutoModelForCausalLM.from_pretrained(QWEN_RERANKER_MODEL_ID, dtype=dtype, **options)
            .to(self._device)
            .eval()
        )

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        """Use the checkpoint's chat template and normalize its two answer logits."""
        scores: list[float] = []
        for offset in range(0, len(passages), self._batch_size):
            batch = [
                [{"role": "query", "content": query}, {"role": "document", "content": passage}]
                for passage in passages[offset : offset + self._batch_size]
            ]
            inputs = self._tokenizer.apply_chat_template(
                batch,
                tokenize=True,
                padding=True,
                truncation=False,
                return_dict=True,
                return_tensors="pt",
            )
            if inputs["input_ids"].shape[-1] > QWEN_RERANKER_MAX_INPUT_TOKENS:
                raise ValueError(f"reranker input exceeds {QWEN_RERANKER_MAX_INPUT_TOKENS} tokens")

            with self._torch.inference_mode():
                logits = self._model(
                    **inputs.to(self._device), logits_to_keep=1, use_cache=False
                ).logits
                answer_logits = logits[:, -1, self._answer_ids].float()
                batch_scores = answer_logits.softmax(dim=-1)[:, 1].tolist()

            if len(batch_scores) != len(batch):
                raise RuntimeError("Qwen reranker returned an unexpected batch size")
            scores.extend(batch_scores)

        return scores
