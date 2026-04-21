from __future__ import annotations

import tarfile
from pathlib import Path


WORK_DIR = Path(r"D:\tmp_msmarco")
TOP1000_ARCHIVE = WORK_DIR / "top1000.dev.tar.gz"
OUTPUT_CORPUS = Path(__file__).resolve().parents[1] / "collected-md" / "MSMARCO-passage-corpus-full.md"


def write_full_corpus(top1000_archive: Path, output_path: Path) -> tuple[int, int]:
    seen_pids: set[str] = set()
    unique_count = 0
    raw_count = 0

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as sink:
        sink.write("# MS MARCO Passage Corpus Full\n\n")
        sink.write("Official source: MS MARCO top1000.dev.\n")
        sink.write("This file stores the full available passage corpus extracted from the local top1000.dev archive.\n\n")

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

                    _qid, pid, _query, passage = parts
                    raw_count += 1
                    if pid in seen_pids:
                        continue
                    seen_pids.add(pid)
                    unique_count += 1

                    sink.write(f"## Passage Record {unique_count}\n")
                    sink.write(f"Doc ID: {pid}\n")
                    sink.write(f"Passage: {passage}\n\n")
        except tarfile.ReadError:
            print("top1000.dev archive is truncated; wrote the available portion.")

    return raw_count, unique_count


def main() -> None:
    if not TOP1000_ARCHIVE.exists():
        raise FileNotFoundError(f"Missing archive: {TOP1000_ARCHIVE}")

    raw_count, unique_count = write_full_corpus(TOP1000_ARCHIVE, OUTPUT_CORPUS)
    print(f"Wrote {OUTPUT_CORPUS}")
    print(f"Raw rows processed: {raw_count}")
    print(f"Unique passages written: {unique_count}")


if __name__ == "__main__":
    main()
