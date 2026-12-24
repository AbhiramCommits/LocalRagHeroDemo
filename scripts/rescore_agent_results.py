"""Recompute answer matching in saved agent evaluations after a change to the scoring rule.

    python scripts/rescore_agent_results.py results/gpu/agent_*.json

Only the answer-match score is recomputed, from the answers saved in each file. No model runs.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from localrag.evaluate import _aggregate, _normalize, write_agent_markdown

GOLD = {}
for name in ("questions", "questions_manuals"):
    for line in Path(f"data/gold/{name}.jsonl").read_text(encoding="utf-8").splitlines():
        question = json.loads(line)
        GOLD[question["id"]] = question

for path in map(Path, sys.argv[1:]):
    report = json.loads(path.read_text(encoding="utf-8"))
    for block in report["backends"].values():
        for mode in ("agentic", "naive"):
            by_category: dict[str, list[dict]] = {}
            for qid, row in block[mode]["per_question"].items():
                expected = GOLD[qid]["expected_answer_substrings"]
                by_category.setdefault(GOLD[qid]["category"], []).append(row)
                if expected:
                    answer = _normalize(row["answer"])
                    score = sum(_normalize(s) in answer for s in expected) / len(expected)
                    if score != row["substring_match"]:
                        print(f"{path.name} {mode} {qid}: {row['substring_match']} -> {score}")
                    row["substring_match"] = score
            rows = list(block[mode]["per_question"].values())
            block[mode]["overall"] = _aggregate(rows)
            block[mode]["by_category"] = {c: _aggregate(r) for c, r in sorted(by_category.items())}
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_agent_markdown(report, path.with_suffix(".md"))
