"""Multi-signal semantic similarity engine using SBERT + Key-Point Coverage + Keyword Recall."""

from __future__ import annotations

import importlib.util
import logging
import re
from typing import List, Optional

import nltk
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from sage.config import settings
from sage.schemas import KeyPointMatch, SemanticBreakdown

logger = logging.getLogger(__name__)

_EMBED_BACKEND = None
_EMBED_BACKEND_TYPE = None
_STOPWORDS = None
_NLTK_INITIALIZED = False


def _ensure_nltk() -> None:
    global _NLTK_INITIALIZED
    if _NLTK_INITIALIZED:
        return
    _NLTK_INITIALIZED = True
    local_nltk = str(settings.sage_models_dir / "nltk_data")
    if local_nltk not in nltk.data.path:
        nltk.data.path.insert(0, local_nltk)
    for pkg, resource in [
        ("punkt", "tokenizers/punkt"),
        ("punkt_tab", "tokenizers/punkt_tab"),
        ("stopwords", "corpora/stopwords"),
    ]:
        try:
            nltk.data.find(resource)
        except LookupError:
            try:
                nltk.download(pkg, download_dir=local_nltk, quiet=True)
            except Exception:
                pass


def _get_stopwords() -> set[str]:
    global _STOPWORDS
    if _STOPWORDS is None:
        _ensure_nltk()
        try:
            from nltk.corpus import stopwords

            _STOPWORDS = set(stopwords.words("english"))
        except Exception:
            _STOPWORDS = {
                "the", "a", "an", "is", "are", "was", "were", "in", "on", "at",
                "to", "of", "for", "and", "or", "with", "by", "that", "this", "it",
            }
    return _STOPWORDS


class _FastEmbedWrapper:
    """Adapter exposing a SentenceTransformer-compatible .encode() API over ONNX FastEmbed."""

    def __init__(self, model_name: str, cache_dir: str):
        from fastembed import TextEmbedding

        hf_name = model_name if "/" in model_name else f"sentence-transformers/{model_name}"
        self._model = TextEmbedding(model_name=hf_name, cache_dir=cache_dir)

    def encode(self, texts: List[str], convert_to_numpy: bool = True, normalize_embeddings: bool = True):
        vecs = np.array(list(self._model.embed(texts)), dtype=np.float32)
        if normalize_embeddings and len(vecs) > 0:
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            vecs = vecs / np.maximum(norms, 1e-12)
        return vecs


def get_sbert_model():
    """Lazy-load embedding model: prefers SentenceTransformer if installed, otherwise ONNX FastEmbed."""
    global _EMBED_BACKEND, _EMBED_BACKEND_TYPE
    if _EMBED_BACKEND is None:
        settings.ensure_dirs()
        if importlib.util.find_spec("sentence_transformers") is not None and importlib.util.find_spec("torch") is not None:
            import torch
            from sentence_transformers import SentenceTransformer

            device = (
                "cuda"
                if torch.cuda.is_available()
                else ("mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu")
            )
            try:
                _EMBED_BACKEND = SentenceTransformer(
                    settings.sage_embed_model,
                    cache_folder=str(settings.sage_models_dir),
                    device=device,
                    local_files_only=True,
                )
            except Exception:
                _EMBED_BACKEND = SentenceTransformer(
                    settings.sage_embed_model,
                    cache_folder=str(settings.sage_models_dir),
                    device=device,
                )
            _EMBED_BACKEND_TYPE = "sentence_transformers"
        elif importlib.util.find_spec("fastembed") is not None:
            _EMBED_BACKEND = _FastEmbedWrapper(settings.sage_embed_model, str(settings.sage_models_dir))
            _EMBED_BACKEND_TYPE = "fastembed"
        else:
            raise RuntimeError("No embedding backend installed (install sentence-transformers or fastembed)")
    return _EMBED_BACKEND


def split_into_clauses(text: str) -> List[str]:
    """Split text into meaningful sentences/clauses for fine-grained semantic matching."""
    _ensure_nltk()
    if not text.strip():
        return []
    try:
        from nltk.tokenize import sent_tokenize

        sents = sent_tokenize(text)
    except Exception:
        sents = re.split(r"(?<=[\.\!\?])\s+|\n+", text)

    clauses: List[str] = []
    for sent in sents:
        parts = re.split(r"\s*;\s*|\n+|(?=\b\d+\s*[\.\):\-]\s)", sent)
        for part in parts:
            cleaned = part.strip(" \t\n-•")
            if len(cleaned) >= 6:
                clauses.append(cleaned)
    return clauses or [text.strip()]


def extract_key_points_from_reference(reference_answer: str, rubric_points: Optional[List[str]] = None) -> List[str]:
    """Return explicit rubric points if given, otherwise decompose the reference answer into atomic key points."""
    if rubric_points:
        cleaned = [p.strip() for p in rubric_points if p.strip()]
        if cleaned:
            return cleaned

    clauses = split_into_clauses(reference_answer)
    # Also expand comma-separated enumerations like "7 layers: Physical, Data Link, Network, ..."
    expanded: List[str] = []
    for c in clauses:
        colon_match = re.match(r"^(.+?):\s*(.+)$", c)
        if colon_match and colon_match.group(2).count(",") >= 2:
            prefix = colon_match.group(1).strip()
            items = [i.strip(" .") for i in colon_match.group(2).split(",") if i.strip(" .")]
            for item in items:
                expanded.append(f"{prefix}: {item}")
        else:
            expanded.append(c)
    return expanded or [reference_answer.strip()]


def _keyword_recall(student_answer: str, reference_answer: str) -> float:
    """Compute technical/content-word recall between student and reference answers."""
    stops = _get_stopwords()
    ref_tokens = {
        tok for tok in re.findall(r"[A-Za-z0-9\-]{2,}", reference_answer.lower()) if tok not in stops
    }
    if not ref_tokens:
        return 1.0
    stu_tokens = {
        tok for tok in re.findall(r"[A-Za-z0-9\-]{2,}", student_answer.lower()) if tok not in stops
    }
    return float(len(ref_tokens & stu_tokens) / len(ref_tokens))


def evaluate_semantic_signals(
    student_answer: str,
    reference_answer: str,
    rubric_points: Optional[List[str]] = None,
) -> SemanticBreakdown:
    """Compute whole-answer SBERT cosine similarity, key-point coverage, and keyword recall."""
    if not student_answer.strip() or not reference_answer.strip():
        return SemanticBreakdown(
            whole_similarity=0.0,
            keypoint_coverage=0.0,
            keyword_recall=0.0,
            combined_semantic_score=0.0,
            keypoint_matches=[],
        )

    model = get_sbert_model()

    # 1. Whole-answer SBERT cosine similarity
    embs = model.encode([student_answer, reference_answer], convert_to_numpy=True, normalize_embeddings=True)
    whole_sim = float(np.clip(np.dot(embs[0], embs[1]), 0.0, 1.0))

    # 2. Key-point coverage via sentence-level similarity matrix
    key_points = extract_key_points_from_reference(reference_answer, rubric_points=rubric_points)
    student_clauses = split_into_clauses(student_answer)

    kp_embs = model.encode(key_points, convert_to_numpy=True, normalize_embeddings=True)
    stu_embs = model.encode(student_clauses, convert_to_numpy=True, normalize_embeddings=True)
    sim_matrix = cosine_similarity(kp_embs, stu_embs)

    kp_matches: List[KeyPointMatch] = []
    soft_scores: List[float] = []
    hit_count = 0

    for idx, kp in enumerate(key_points):
        row = sim_matrix[idx]
        best_j = int(np.argmax(row))
        best_sim = float(np.clip(row[best_j], 0.0, 1.0))
        matched = best_sim >= settings.sage_keypoint_threshold
        if matched:
            hit_count += 1
        # Soft credit maps [0.25, 0.80] -> [0.0, 1.0] smoothly so partial phrasing counts fairly
        soft = float(np.clip((best_sim - 0.25) / 0.55, 0.0, 1.0))
        soft_scores.append(soft)
        kp_matches.append(
            KeyPointMatch(
                key_point=kp,
                best_similarity=round(best_sim, 4),
                matched=matched,
                best_student_sentence=student_clauses[best_j],
            )
        )

    binary_recall = hit_count / max(len(key_points), 1)
    soft_coverage = float(np.mean(soft_scores)) if soft_scores else 0.0
    keypoint_coverage = float(np.clip(0.5 * binary_recall + 0.5 * soft_coverage, 0.0, 1.0))

    # 3. Lexical / technical keyword recall
    kw_recall = _keyword_recall(student_answer, reference_answer)

    # Combined semantic score (used standalone in offline mode or diagnostics)
    combined = float(np.clip(0.45 * whole_sim + 0.45 * keypoint_coverage + 0.10 * kw_recall, 0.0, 1.0))

    return SemanticBreakdown(
        whole_similarity=round(whole_sim, 4),
        keypoint_coverage=round(keypoint_coverage, 4),
        keyword_recall=round(kw_recall, 4),
        combined_semantic_score=round(combined, 4),
        keypoint_matches=kp_matches,
    )
