#!/usr/bin/env python3
"""Turn two public-domain US government manuals into corpus documents.

    python scripts/build_manuals_corpus.py --faa AC43-13-1B.pdf --army TC9-524.pdf

Sources:
  FAA AC 43.13-1B, change 1: https://www.faa.gov/documentlibrary/media/advisory_circular/ac_43.13-1b_w-chg1.pdf
  US Army TC 9-524, Fundamentals of Machine Tools (approved for public release)

Each manual section becomes one document and each printed page one citable section, so
an answer can be checked against the page it cites. Needs ``pdftotext`` (poppler).
"""

from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "data" / "corpus_manuals"

# (doc id, title, first PDF page, last PDF page)
FAA = [
    ("MANUAL-FAA-RIVETS", "Rivets and screws", 313, 316),
    ("MANUAL-FAA-BOLTS", "Bolts", 317, 322),
    ("MANUAL-FAA-NUTS", "Nuts, washers and pins", 323, 327),
    ("MANUAL-FAA-SAFETYING", "Safetying", 328, 335),
    ("MANUAL-FAA-CABLES", "Inspection and repair of control cables", 336, 348),
    ("MANUAL-FAA-TURNBUCKLES", "Turnbuckles", 349, 354),
    ("MANUAL-FAA-ENGINES", "Engines", 381, 397),
    ("MANUAL-FAA-FUEL", "Fuel systems", 398, 401),
    ("MANUAL-FAA-EXHAUST", "Exhaust systems", 402, 407),
    ("MANUAL-FAA-GEAR", "Inspection and maintenance of landing gear", 421, 433),
    ("MANUAL-FAA-HYDRAULIC", "Hydraulic systems", 434, 442),
]
ARMY = [
    ("MANUAL-ARMY-PORTABLE", "Portable machine tools", 34, 47),
    ("MANUAL-ARMY-DRILLING", "Drilling machines", 48, 71),
    ("MANUAL-ARMY-GRINDING", "Grinding machines", 72, 94),
    ("MANUAL-ARMY-SAWING", "Sawing machines", 95, 112),
    ("MANUAL-ARMY-LATHES", "Lathes", 113, 180),
    ("MANUAL-ARMY-MILLING", "Milling operations", 181, 211),
]
_FOOTER = re.compile(
    r"^(AC 43\.13-1B(\s+CHG 1)?|TC 9-524|\d+/\d+/\d+|Par \d+-\d+|Page \d+-\d+|\d+-\d+|\d+)$"
)


def page_text(pdf: Path, number: int, layout: bool = False) -> str:
    cmd = ["pdftotext", "-f", str(number), "-l", str(number), "-enc", "UTF-8"]
    cmd += ["-layout"] if layout else []
    return subprocess.run([*cmd, str(pdf), "-"], capture_output=True, text=True, check=True).stdout


def clean_page(pdf: Path, number: int) -> str:
    """One page in reading order; numeric tables keep their row layout."""
    text = page_text(pdf, number)
    text = re.sub("\u00ad\\s?", "", text)  # soft hyphens split words in two
    lines = [ln.strip() for ln in text.replace("\f", "").splitlines()]
    lines = [ln for ln in lines if ln and not _FOOTER.match(ln)]
    # The PDF has no paragraph marks: break at a sentence end once a block is long enough.
    blocks, current = [], []
    for line in lines:
        current.append(line)
        if line.endswith((".", ":")) and sum(map(len, current)) > 350:
            blocks.append("\n".join(current))
            current = []
    if current:
        blocks.append("\n".join(current))
    # A table read column by column loses its rows, so add them back from the page layout.
    rows = [
        " | ".join(re.split(r"\s{2,}", ln.strip()))
        for ln in page_text(pdf, number, layout=True).splitlines()
        if len(re.findall(r"(?:^|\s{2,})[\d./,*-]*\d[\d./,*-]*(?=\s{2,}|$)", ln)) >= 3
    ]
    if re.search(r"^TABLE \d", text, re.M) and len(rows) >= 3:
        title = re.search(r"^TABLE \d.*", text, re.M).group(0)
        for i in range(0, len(rows), 12):
            blocks.append("\n".join([title, *rows[i : i + 12]]))
    return "\n\n".join(blocks)


def printed_page(pdf: Path, number: int) -> str:
    text = page_text(pdf, number, layout=True)
    faa = re.search(r"Page (\d+-\d+)", text)
    if faa:
        return faa.group(1)
    last = [ln.strip() for ln in text.replace("\f", "").splitlines() if ln.strip()]
    for candidate in (last[-1], last[0]) if last else ():
        if re.fullmatch(r"\d+-\d+", candidate):
            return candidate
    return f"pdf{number}"


def write(pdf: Path, manual: str, date: str, revision: str, sections: list) -> None:
    for doc_id, title, first, last in sections:
        body = []
        for number in range(first, last + 1):
            text = clean_page(pdf, number)
            if len(text) > 80:
                body.append(f"## §{printed_page(pdf, number)} {title}\n\n{text}\n")
        header = (
            f'---\ndoc_id: "{doc_id}"\ntitle: "{manual}: {title}"\nasset: ""\n'
            f'doc_type: "manual"\nrevision: "{revision}"\neffective_date: "{date}"\n'
            "supersedes: null\n---\n\n"
        )
        (OUT / f"{doc_id}.md").write_text(header + "\n".join(body), encoding="utf-8")
        print(f"{doc_id}: {len(body)} pages")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--faa", type=Path, required=True)
    ap.add_argument("--army", type=Path, required=True)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    write(args.faa, "FAA AC 43.13-1B", "1998-09-08", "1B", FAA)
    write(args.army, "US Army TC 9-524", "1996-10-04", "1996", ARMY)


if __name__ == "__main__":
    main()
