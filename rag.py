"""Retrieval-Augmented Generation (RAG) for MediAssist AI.

Loads the local medical text collection, builds sentence embeddings,
and retrieves relevant passages with a hybrid semantic/keyword check.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


BASE_DIR = Path(__file__).resolve().parent
KNOWLEDGE_FILE = BASE_DIR / "medical_documents" / "medical_knowledge.txt"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 120
CHUNK_OVERLAP = 25
MIN_SIMILARITY = 0.18

STOP_WORDS = {
    "a", "about", "after", "again", "all", "am", "an", "and", "any",
    "are", "as", "at", "be", "because", "been", "before", "being",
    "below", "between", "both", "but", "by", "can", "could", "did",
    "do", "does", "doing", "down", "during", "each", "few", "for",
    "from", "further", "had", "has", "have", "having", "he", "her",
    "here", "hers", "him", "his", "how", "i", "if", "in", "into",
    "is", "it", "its", "me", "more", "most", "my", "no", "nor",
    "not", "of", "off", "on", "once", "only", "or", "other", "our",
    "out", "over", "own", "please", "same", "she", "should", "so",
    "some", "such", "than", "that", "the", "their", "them", "then",
    "there", "these", "they", "this", "those", "through", "to", "too",
    "under", "until", "up", "very", "was", "we", "were", "what",
    "when", "where", "which", "while", "who", "whom", "why", "will",
    "with", "would", "you", "your", "people", "person", "common",
    "cause", "causes", "symptom", "symptoms", "experience", "experiences",
    "experiencing", "information", "tell", "explain", "about", "do",
}

SYNONYMS = {
    "tired": {"fatigue"},
    "tiredness": {"fatigue"},
    "fatigued": {"fatigue"},
    "exhausted": {"fatigue"},
    "exhaustion": {"fatigue"},
    "headaches": {"headache"},
    "migraines": {"migraine", "headache"},
    "coughing": {"cough"},
    "coughed": {"cough"},
    "coughs": {"cough"},
    "sprains": {"sprain"},
    "feverish": {"fever"},
    "adults": {"adult"},
    "tummy": {"stomach"},
    "belly": {"stomach"},
    "abdominal": {"stomach"},
    "stomachache": {"stomach", "ache"},
    "sleeplessness": {"insomnia", "sleep"},
    "insomniac": {"insomnia", "sleep"},
    "asleep": {"sleep"},
    "sleeping": {"sleep"},
    "sneezing": {"sneeze"},
}


def normalize_terms(text: str) -> set[str]:
    """Return basic normalized content terms for keyword matching."""
    tokens = re.findall(r"[a-z]+", text.lower())
    terms: set[str] = set()

    for original in tokens:
        word = original

        if word in STOP_WORDS:
            continue

        if word in SYNONYMS:
            terms.add(word)
            terms.update(SYNONYMS[word])
            continue

        # Lightweight plural normalization.
        if len(word) > 4 and word.endswith("ies"):
            word = word[:-3] + "y"
        elif len(word) > 4 and word.endswith("s") and not word.endswith("ss"):
            word = word[:-1]

        # Common verb endings: coughing -> cough, sleeping -> sleep.
        if len(word) > 5 and word.endswith("ing"):
            stem = word[:-3]
            if stem.endswith(stem[-1:]) and len(stem) > 3:
                stem = stem[:-1]
            word = stem

        if word and word not in STOP_WORDS:
            terms.add(word)
            terms.update(SYNONYMS.get(word, set()))

    return terms


class MedicalRAG:
    """Small local RAG engine backed by Sentence Transformers and FAISS."""

    def __init__(self) -> None:
        if not KNOWLEDGE_FILE.exists():
            raise FileNotFoundError(
                f"Medical knowledge file not found: {KNOWLEDGE_FILE}"
            )

        self.documents = self._load_documents()
        if not self.documents:
            raise ValueError("No usable medical documents were found.")

        self.document_titles = [doc["title"] for doc in self.documents]

        print("Loading sentence-transformer embedding model...")
        self.model = SentenceTransformer(EMBEDDING_MODEL)

        self.chunks = self._make_chunks(self.documents)
        if not self.chunks:
            raise ValueError("No text passages were created from the documents.")

        texts = [f"{c['title']}. {c['text']}" for c in self.chunks]
        vectors = self.model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        vectors = np.asarray(vectors, dtype="float32")

        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)
        print(f"MediAssist RAG ready: {len(self.documents)} documents, {len(self.chunks)} passages.")

    def _load_documents(self) -> list[dict[str, str]]:
        """Parse documents separated by a line containing three hyphens."""
        raw = KNOWLEDGE_FILE.read_text(encoding="utf-8")
        blocks = re.split(r"(?m)^\s*---\s*$", raw)
        documents: list[dict[str, str]] = []

        for block in blocks:
            title = "Medical Information"
            source = "Unspecified source"
            url = ""
            body_lines: list[str] = []

            for line in block.strip().splitlines():
                line = line.strip()
                if not line:
                    continue
                if line.startswith("DOCUMENT:"):
                    title = line.split(":", 1)[1].strip()
                elif line.startswith("SOURCE:"):
                    source = line.split(":", 1)[1].strip()
                elif line.startswith("URL:"):
                    url = line.split(":", 1)[1].strip()
                else:
                    body_lines.append(line)

            body = " ".join(body_lines).strip()
            if body:
                documents.append({
                    "title": title,
                    "source": source,
                    "url": url,
                    "text": body,
                })

        return documents

    def _make_chunks(self, documents: list[dict[str, str]]) -> list[dict[str, Any]]:
        """Split each source document into overlapping word passages."""
        chunks: list[dict[str, Any]] = []
        step = max(1, CHUNK_SIZE - CHUNK_OVERLAP)

        for document in documents:
            words = document["text"].split()
            if not words:
                continue

            for start in range(0, len(words), step):
                passage = " ".join(words[start:start + CHUNK_SIZE]).strip()
                if not passage:
                    continue
                chunks.append({
                    "title": document["title"],
                    "source": document["source"],
                    "url": document["url"],
                    "text": passage,
                    "terms": normalize_terms(document["title"] + " " + passage),
                })
                if start + CHUNK_SIZE >= len(words):
                    break

        return chunks

    def retrieve(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        """Hybrid retrieval: semantic similarity plus a keyword-overlap gate.

        The keyword gate prevents a semantically nearby but unrelated topic
        (for example, ankle sprains) from being passed to the language model.
        Scores are retrieval signals, not clinical confidence scores.
        """
        if not isinstance(query, str) or not query.strip():
            return []

        query_terms = normalize_terms(query)
        if not query_terms:
            return []

        query_vector = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        query_vector = np.asarray(query_vector, dtype="float32")

        scores, indices = self.index.search(query_vector, len(self.chunks))
        candidates: list[dict[str, Any]] = []

        for semantic_score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue

            chunk = self.chunks[int(idx)]
            matched = query_terms.intersection(chunk["terms"])
            semantic = float(semantic_score)

            # Require both a minimum semantic match and at least one
            # meaningful overlapping term. This is a simple academic filter.
            if semantic < MIN_SIMILARITY or not matched:
                continue

            # Give title matches a small ranking advantage.
            title_terms = normalize_terms(chunk["title"])
            title_match = bool(query_terms.intersection(title_terms))
            hybrid_score = semantic + (0.08 if title_match else 0.0)

            result = {
                "title": chunk["title"],
                "source": chunk["source"],
                "url": chunk["url"],
                "text": chunk["text"],
                "score": semantic,
                "hybrid_score": hybrid_score,
                "matched_terms": sorted(matched),
            }
            candidates.append(result)

        candidates.sort(key=lambda item: item["hybrid_score"], reverse=True)

        # Avoid returning multiple nearly identical passages from one source
        # unless there are not enough distinct sources.
        selected: list[dict[str, Any]] = []
        seen: set[tuple[str, str]] = set()
        for item in candidates:
            key = (item["title"], item["text"])
            if key in seen:
                continue
            seen.add(key)
            selected.append(item)
            if len(selected) >= max(1, top_k):
                break

        return selected
