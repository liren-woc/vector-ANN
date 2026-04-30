from __future__ import annotations

import re
from dataclasses import dataclass


CLAIM_BLOCK_PATTERN = re.compile(
    r"##\s*Claim\s+(?P<claim_id>\d+)\s*\n"
    r"Claim:\s*(?P<claim>.+?)\n"
    r"Gold Doc IDs:\s*(?P<doc_ids>.+?)\n"
    r"Gold Label:\s*(?P<label>.+?)(?:\n|$)",
    re.IGNORECASE | re.DOTALL,
)

DOC_ID_PATTERN = re.compile(r"Doc ID:\s*(\d+)", re.IGNORECASE)
DOC_BLOCK_PATTERN = re.compile(r"(?=^##\s+)", re.MULTILINE)


@dataclass(slots=True)
class EvalClaim:
    claim_id: int
    claim_text: str
    gold_doc_ids: list[str]
    gold_label: str


def parse_claim_markdown(text: str) -> list[EvalClaim]:
    claims: list[EvalClaim] = []
    for match in CLAIM_BLOCK_PATTERN.finditer(text):
        doc_ids = [item.strip() for item in match.group("doc_ids").split(",") if item.strip()]
        claims.append(
            EvalClaim(
                claim_id=int(match.group("claim_id")),
                claim_text=match.group("claim").strip(),
                gold_doc_ids=doc_ids,
                gold_label=match.group("label").strip(),
            )
        )
    return claims


def extract_doc_ids_from_content(text: str) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for doc_id in DOC_ID_PATTERN.findall(text):
        if doc_id in seen:
            continue
        seen.add(doc_id)
        ordered.append(doc_id)
    return ordered


def parse_doc_markdown_records(text: str) -> list[dict[str, str]]:
    records: list[dict[str, str]] = []
    blocks = [block.strip() for block in DOC_BLOCK_PATTERN.split(text) if block.strip()]
    for block in blocks:
        doc_ids = extract_doc_ids_from_content(block)
        if not doc_ids:
            continue
        records.append(
            {
                "doc_id": doc_ids[0],
                "content": block,
            }
        )
    return records
