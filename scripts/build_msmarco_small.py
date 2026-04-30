from __future__ import annotations

import io
import tarfile
import urllib.request
from pathlib import Path


TOP1000_URL = "https://msmarco.z22.web.core.windows.net/msmarcoranking/top1000.dev.tar.gz"
QRELS_URL = "https://msmarco.z22.web.core.windows.net/msmarcoranking/qrels.dev.tsv"

WORK_DIR = Path(r"D:\tmp_msmarco")
TOP1000_ARCHIVE = WORK_DIR / "top1000.dev.tar.gz"
QRELS_FILE = WORK_DIR / "qrels.dev.tsv"

OUTPUT_CORPUS = Path(__file__).resolve().parents[1] / "data" / "msmarco_passage_corpus_small.md"
OUTPUT_QUERIES = Path(__file__).resolve().parents[1] / "data" / "msmarco_query_claims_small.md"

TARGET_QUERY_COUNT = 50


def download_if_missing(url: str, target: Path) -> None:
    if target.exists():
        print(f"Using existing {target}")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url} -> {target}")
    with urllib.request.urlopen(url) as response, target.open("wb") as sink:
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            sink.write(chunk)


def load_target_qrels(path: Path, target_query_count: int) -> dict[str, list[str]]:
    qrels: dict[str, list[str]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            qid, _, pid, rel = line.rstrip("\n").split()
            if rel != "1":
                continue
            if qid not in qrels and len(qrels) >= target_query_count:
                continue
            qrels.setdefault(qid, []).append(pid)
    return qrels


def extract_subset(top1000_archive: Path, target_qrels: dict[str, list[str]]) -> tuple[dict[str, str], dict[str, str]]:
    target_qids = set(target_qrels.keys())
    queries: dict[str, str] = {}
    passages: dict[str, str] = {}
    counts: dict[str, int] = {qid: 0 for qid in target_qids}

    try:
        with tarfile.open(top1000_archive, "r|gz") as tar:
            member = next((item for item in tar if item.isfile()), None)
            if member is None:
                raise RuntimeError("top1000.dev archive is empty")
            extracted = tar.extractfile(member)
            if extracted is None:
                raise RuntimeError("Failed to open top1000.dev content")
            for raw_line in extracted:
                line = raw_line.decode("utf-8", errors="ignore")
                parts = line.rstrip("\n").split("\t")
                if len(parts) != 4:
                    continue
                qid, pid, query, passage = parts
                if qid not in target_qids:
                    continue
                queries.setdefault(qid, query)
                passages.setdefault(pid, passage)
                counts[qid] += 1
                if all(value >= 1000 for value in counts.values()):
                    break
    except tarfile.ReadError:
        print("top1000.dev archive is truncated; using the portion that was downloaded.")

    if not queries or not passages:
        raise RuntimeError("Failed to extract any MS MARCO query/passage pairs")

    return queries, passages


def filter_queries_with_present_gold(
    queries: dict[str, str],
    passages: dict[str, str],
    qrels: dict[str, list[str]],
) -> tuple[dict[str, str], dict[str, list[str]]]:
    present_pids = set(passages.keys())
    filtered_queries: dict[str, str] = {}
    filtered_qrels: dict[str, list[str]] = {}
    for qid, query in queries.items():
        gold_pids = [pid for pid in qrels.get(qid, []) if pid in present_pids]
        if not gold_pids:
            continue
        filtered_queries[qid] = query
        filtered_qrels[qid] = gold_pids
    return filtered_queries, filtered_qrels


def write_outputs(queries: dict[str, str], passages: dict[str, str], qrels: dict[str, list[str]]) -> None:
    corpus_lines = [
        "# MS MARCO Passage Corpus Small",
        "",
        "Official source: MS MARCO top1000.dev and qrels.dev.tsv.",
        "This file stores a small runnable passage corpus derived from the official passage ranking benchmark.",
        "",
    ]
    for index, (pid, passage) in enumerate(passages.items(), start=1):
        corpus_lines.append(f"## Passage Record {index}")
        corpus_lines.append(f"Doc ID: {pid}")
        corpus_lines.append(f"Passage: {passage}")
        corpus_lines.append("")

    query_lines = [
        "# MS MARCO Query Claims Small",
        "",
        "Official source: MS MARCO qrels.dev.tsv paired with queries from top1000.dev.",
        "This file is intended for batch retrieval evaluation against the passage corpus.",
        "",
    ]
    for qid, query in queries.items():
        gold_pids = qrels[qid]
        query_lines.append(f"## Claim {qid}")
        query_lines.append(f"Claim: {query}")
        query_lines.append("Gold Doc IDs: " + ", ".join(gold_pids))
        query_lines.append("Gold Label: RELEVANT")
        query_lines.append("")

    OUTPUT_CORPUS.write_text("\n".join(corpus_lines), encoding="utf-8")
    OUTPUT_QUERIES.write_text("\n".join(query_lines), encoding="utf-8")
    print(f"Wrote {OUTPUT_CORPUS}")
    print(f"Wrote {OUTPUT_QUERIES}")
    print(f"Queries: {len(queries)}")
    print(f"Passages: {len(passages)}")


def main() -> None:
    download_if_missing(QRELS_URL, QRELS_FILE)
    download_if_missing(TOP1000_URL, TOP1000_ARCHIVE)
    qrels = load_target_qrels(QRELS_FILE, TARGET_QUERY_COUNT)
    queries, passages = extract_subset(TOP1000_ARCHIVE, qrels)
    queries, qrels = filter_queries_with_present_gold(queries, passages, qrels)
    write_outputs(queries, passages, qrels)


if __name__ == "__main__":
    main()
