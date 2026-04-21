from __future__ import annotations

from pathlib import Path
import re


def load_text_file(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix not in {".txt", ".md"}:
        raise ValueError(f"Unsupported file type: {suffix}. Please upload .txt or .md")
    return path.read_text(encoding="utf-8")


def _chunk_segment(text: str, chunk_size: int, overlap: int) -> list[str]:
    normalized = " ".join(text.replace("\r", "\n").split())
    if not normalized:
        return []

    chunks: list[str] = []
    start = 0
    length = len(normalized)
    while start < length:
        end = min(start + chunk_size, length)
        chunk = normalized[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= length:
            break
        start = max(end - overlap, start + 1)
    return chunks


SECTION_HEADING_PATTERN = re.compile(r"(?=^##\s+)", re.MULTILINE)


def chunk_text(text: str, chunk_size: int = 300, overlap: int = 60) -> list[str]:
    if "## " not in text:
        return _chunk_segment(text, chunk_size=chunk_size, overlap=overlap)

    segments: list[str] = []
    for raw_segment in SECTION_HEADING_PATTERN.split(text):
        stripped = raw_segment.strip()
        if not stripped:
            continue
        segments.extend(_chunk_segment(stripped, chunk_size=chunk_size, overlap=overlap))
    return segments


SENTENCE_SPLIT_PATTERN = re.compile(r"(?<=[。！？!?\.])\s+|(?<=[。！？!?\.])")
TOKEN_PATTERN = re.compile(r"[\u4e00-\u9fff]+|[A-Za-z0-9]+")
STOPWORDS = {
    "what", "is", "the", "a", "an", "of", "to", "in", "on", "for", "and", "or",
    "how", "why", "when", "where", "which", "who", "whom", "whose", "define",
    "definition", "does", "do", "did", "are", "was", "were", "be", "being",
    "been", "with", "by", "from", "as", "at", "that", "this", "it", "into",
    "about", "can", "could", "should", "would", "please",
}


def _split_sentences(text: str) -> list[str]:
    normalized = " ".join(text.replace("\r", "\n").split())
    if not normalized:
        return []
    parts = [part.strip() for part in SENTENCE_SPLIT_PATTERN.split(normalized) if part.strip()]
    return parts or [normalized]


def _query_tokens(text: str) -> set[str]:
    return {
        token.lower()
        for token in TOKEN_PATTERN.findall(text)
        if token.lower() not in STOPWORDS and len(token.strip()) > 1
    }


def synthesize_answer(query_text: str, results: list[dict[str, object]], max_sentences: int = 3) -> str:
    if not results:
        return "未检索到可用于回答问题的内容。"

    query_tokens = _query_tokens(query_text)
    candidates: list[tuple[float, str]] = []
    seen: set[str] = set()

    for rank, item in enumerate(results):
        content = str(item.get("content", "")).strip()
        if not content:
            continue
        for sentence_index, sentence in enumerate(_split_sentences(content)):
            normalized = sentence.strip()
            if not normalized or normalized in seen:
                continue
            seen.add(normalized)
            sentence_tokens = _query_tokens(normalized)
            overlap = len(query_tokens & sentence_tokens)
            score = overlap * 14.0
            score += max(0.0, 4.0 - rank)
            score += max(0.0, 2.0 - sentence_index * 0.25)
            if query_tokens and overlap == 0:
                score -= 6.0
            candidates.append((score, normalized))

    if not candidates:
        return "已检索到相关文本，但暂时无法整理出简洁回答。"

    ranked = sorted(candidates, key=lambda item: item[0], reverse=True)
    best_sentences = [sentence for _, sentence in ranked[:max_sentences]]
    answer = " ".join(best_sentences).strip()
    return answer or "已检索到相关文本，但暂时无法整理出简洁回答。"
