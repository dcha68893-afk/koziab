"""Small, deterministic BM25 retrieval over approved local text files."""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path


def _terms(text: str) -> list[str]:
    return re.findall(r"\w+", text.casefold(), flags=re.UNICODE)


@dataclass(frozen=True)
class KnowledgeResult:
    source: str
    text: str
    score: float


class LocalKnowledgeIndex:
    """In-memory lexical index; loading and searching never use the network."""

    def __init__(self, documents: list[tuple[str, str]]) -> None:
        self.documents = []
        for source, text in documents:
            terms = _terms(text)
            if terms:
                self.documents.append({"source": source, "text": text.strip(),
                                       "terms": Counter(terms), "length": len(terms)})
        if not self.documents:
            raise ValueError("knowledge index needs at least one non-empty document")
        self.average_length = sum(item["length"] for item in self.documents) / len(self.documents)
        self.document_frequency = Counter()
        for item in self.documents:
            self.document_frequency.update(item["terms"].keys())

    @classmethod
    def from_directory(cls, directory: str | Path) -> "LocalKnowledgeIndex":
        root = Path(directory).resolve()
        if not root.is_dir():
            raise ValueError(f"knowledge directory not found: {root}")
        documents = []
        for path in sorted(root.rglob("*")):
            if path.is_file() and path.suffix.lower() in {".txt", ".md"}:
                text = path.read_text(encoding="utf-8")
                for paragraph in re.split(r"\n\s*\n", text):
                    if paragraph.strip():
                        documents.append((path.relative_to(root).as_posix(), paragraph.strip()))
        return cls(documents)

    def search(self, query: str, top_k: int = 5) -> list[KnowledgeResult]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be non-empty text")
        if top_k < 1:
            raise ValueError("top_k must be positive")
        query_terms = set(_terms(query))
        if not query_terms:
            return []
        count = len(self.documents)
        k1, b = 1.5, 0.75
        results = []
        for item in self.documents:
            score = 0.0
            for term in query_terms:
                frequency = item["terms"].get(term, 0)
                if not frequency:
                    continue
                df = self.document_frequency[term]
                inverse = math.log(1 + (count - df + 0.5) / (df + 0.5))
                denominator = frequency + k1 * (1 - b + b * item["length"] / self.average_length)
                score += inverse * frequency * (k1 + 1) / denominator
            if score > 0:
                results.append(KnowledgeResult(item["source"], item["text"], score))
        results.sort(key=lambda item: (-item.score, item.source, item.text))
        return results[:top_k]


def build_grounded_prompt(question: str, results: list[KnowledgeResult],
                          max_context_chars: int = 6000) -> str:
    if max_context_chars < 1:
        raise ValueError("max_context_chars must be positive")
    context_parts = []
    used = 0
    for result in results:
        section = f"[Source: {result.source}]\n{result.text}\n"
        if used + len(section) > max_context_chars:
            remaining = max_context_chars - used
            if remaining > 0:
                context_parts.append(section[:remaining])
            break
        context_parts.append(section)
        used += len(section)
    context = "\n".join(context_parts) if context_parts else "(No relevant local source found.)"
    return (
        "Answer the user's question using the local context below. Do not invent facts. "
        "If the context does not contain the answer, say that the local sources do not provide it. "
        "Mention the source when useful.\n\n"
        f"LOCAL CONTEXT:\n{context}\nUSER QUESTION: {question}\nASSISTANT:"
    )
