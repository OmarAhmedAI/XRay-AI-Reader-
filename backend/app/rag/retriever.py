"""Offline-safe Hybrid Medical RAG Retriever (TF-IDF word+char + Arabic-English clinical expansion)."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .knowledge_base import KBChunk, load_kb_chunks
from .schemas import MedicalEvidence, RAGResponse

# Bilingual Arabic -> English clinical term bridge so Arabic queries retrieve English guidelines accurately
_AR_TO_EN_TERMS: list[tuple[re.Pattern, str]] = [
    (re.compile(r"التهاب\s*رئوي|رئة|صدر"), "chest pneumonia consolidation opacity radiograph"),
    (re.compile(r"كح[ةه]|سعال|بلغم"), "cough sputum lower respiratory infection"),
    (re.compile(r"سخون[يةه]|حرار[ةه]|حم[ىي]"), "fever infection clinical correlation"),
    (re.compile(r"ضيق\s*(?:في\s*)?(?:ال)?تنفس|صعوب[ةه]\s*(?:في\s*)?(?:ال)?تنفس"), "dyspnea shortness of breath emergency red flag"),
    (re.compile(r"ألم\s*(?:في\s*)?(?:ال)?صدر|وجع\s*(?:في\s*)?(?:ال)?صدر"), "chest pain emergency escalation"),
    (re.compile(r"كسر|كسور|عظم|عظام|شرخ"), "fracture bone cortex trabecular occult"),
    (re.compile(r"معصم|يد|ذراع|كتف|مرفق|ساق|رجل|كاحل|إصبع|اصبع"), "extremity wrist hand elbow shoulder ankle multi-region"),
    (re.compile(r"خريطة|تفسير|نموذج|ذكاء\s*اصطناعي|ثقة"), "grad-cam shap heatmap explainability threshold uncertain"),
    (re.compile(r"خصوصية|بيانات|قانون"), "privacy law 151 metadata scrubbing consent"),
    (re.compile(r"طبيعي|سليم|لا\s*يوجد"), "normal no finding false negative borderline uncertain"),
]


def expand_bilingual_query(query: str) -> str:
    """Append English clinical terms for any Arabic medical concepts in the query."""
    additions: list[str] = []
    for pattern, en_terms in _AR_TO_EN_TERMS:
        if pattern.search(query):
            additions.append(en_terms)
    if not additions:
        return query
    return f"{query} {' '.join(additions)}"


class MedicalRAGRetriever:
    """Hybrid TF-IDF word + character-ngram retriever over curated medical knowledge chunks."""

    def __init__(self, kb_dir: str | Path) -> None:
        self.kb_dir = Path(kb_dir)
        self.chunks: list[KBChunk] = load_kb_chunks(self.kb_dir)
        self._word_vec: TfidfVectorizer | None = None
        self._char_vec: TfidfVectorizer | None = None
        self._word_mat = None
        self._char_mat = None
        self._build_index()

    def _build_index(self) -> None:
        if not self.chunks:
            return
        corpus = [c.searchable_text for c in self.chunks]
        self._word_vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True)
        self._char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        self._word_mat = self._word_vec.fit_transform(corpus)
        self._char_mat = self._char_vec.fit_transform(corpus)

    def retrieve(
        self,
        query: str,
        modality: str | None = None,
        top_k: int = 3,
    ) -> RAGResponse:
        expanded = expand_bilingual_query(query or "")
        if not self.chunks or self._word_vec is None or self._char_vec is None:
            return RAGResponse(query=query, expanded_query=expanded, evidence=[], total_chunks_indexed=0)

        q_word = self._word_vec.transform([expanded])
        q_char = self._char_vec.transform([expanded])

        word_sim = cosine_similarity(q_word, self._word_mat)[0]
        char_sim = cosine_similarity(q_char, self._char_mat)[0]
        scores = 0.72 * word_sim + 0.28 * char_sim

        # Modality affinity boost (keep general docs available, downweight mismatched modality)
        mod_norm = (modality or "").lower().strip()
        if mod_norm in ("chest", "fracture"):
            for i, chunk in enumerate(self.chunks):
                if chunk.modality == mod_norm:
                    scores[i] += 0.12
                elif chunk.modality == "general":
                    scores[i] += 0.03
                else:
                    scores[i] *= 0.45

        max_score = float(np.max(scores)) if len(scores) else 1.0
        norm_denom = max(max_score, 1e-6)

        ranked_indices = np.argsort(-scores)[:top_k]
        evidence: list[MedicalEvidence] = []
        for idx in ranked_indices:
            chunk = self.chunks[int(idx)]
            raw_s = float(scores[int(idx)])
            rel = round(min(1.0, max(0.0, raw_s / norm_denom if max_score > 0 else 0.0)), 4)
            evidence.append(
                MedicalEvidence(
                    evidence_id=chunk.evidence_id,
                    source_title=chunk.source_title,
                    organization=chunk.organization,
                    modality=chunk.modality,
                    section=chunk.section,
                    content=chunk.content,
                    url=chunk.url,
                    relevance_score=rel,
                    tags=chunk.tags,
                )
            )

        return RAGResponse(
            query=query,
            expanded_query=expanded,
            evidence=evidence,
            total_chunks_indexed=len(self.chunks),
        )
