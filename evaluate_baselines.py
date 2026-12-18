"""Merge the two annotation sources and evaluate the saved, unchanged rankings.

Run: python3 evaluate_baselines.py
No third-party packages are required.
Refresh the Google Sheets snapshot with: --user-xlsx /path/to/export.xlsx
"""

import argparse
import csv
import hashlib
import json
import math
import posixpath
import zipfile
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "evaluation"
METHODS = ("BM25", "TF-IDF", "Random")
THRESHOLD = 3


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows, columns):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def read_excel(path):
    # The teammate's .csv is actually an XLSX container. Inspect its bytes,
    # rather than changing the original filename or decoding it as text.
    ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    rel_ns = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    with zipfile.ZipFile(path) as archive:
        strings = []
        if "xl/sharedStrings.xml" in archive.namelist():
            shared = ET.fromstring(archive.read("xl/sharedStrings.xml"))
            strings = ["".join(item.itertext()) for item in shared.findall("s:si", ns)]
        workbook = ET.fromstring(archive.read("xl/workbook.xml"))
        sheet = workbook.find("s:sheets/s:sheet", ns)
        relationships = ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
        target = next(r.attrib["Target"] for r in relationships
                      if r.attrib["Id"] == sheet.attrib[f"{{{rel_ns}}}id"])
        sheet_path = target.lstrip("/") if target.startswith("/") else posixpath.normpath("xl/" + target)
        document = ET.fromstring(archive.read(sheet_path))
        values = []
        for row in document.findall("s:sheetData/s:row", ns):
            cells = {}
            for cell in row.findall("s:c", ns):
                letters = "".join(char for char in cell.attrib["r"] if char.isalpha())
                column = 0
                for char in letters:
                    column = column * 26 + ord(char) - ord("A") + 1
                kind = cell.attrib.get("t")
                raw = cell.find("s:v", ns)
                if kind == "inlineStr":
                    value = "".join(t.text or "" for t in cell.findall("s:is//s:t", ns))
                elif raw is None:
                    value = None
                elif kind == "s":
                    value = strings[int(raw.text)]
                elif kind in ("str", "e"):
                    value = raw.text
                else:
                    value = float(raw.text)
                    if value.is_integer():
                        value = int(value)
                cells[column - 1] = value
            if any(value is not None for value in cells.values()):
                values.append([cells.get(i) for i in range(max(cells) + 1)])
    width = max(map(len, values))
    return [row + [None] * (width - len(row)) for row in values]


def grade(value):
    if value in (None, ""):
        return None
    number = float(value)
    if number not in range(5):
        raise ValueError(f"Invalid relevance grade: {value!r}")
    return int(number)


def pair(row):
    return row["query_id"], str(int(row["repo_id"]))


def metrics(ranked_grades, pooled_grades, k=10):
    """AP@k uses all pooled grade>=3 positives as its denominator (map_cut).

    nDCG uses exponential gains, 2**grade-1. A query with zero ideal DCG
    contributes zero; a query with no binary positives has AP=0.
    """
    dcg = sum((2**g - 1) / math.log2(i + 2)
              for i, g in enumerate(ranked_grades[:k]))
    ideal = sorted(pooled_grades, reverse=True)[:k]
    idcg = sum((2**g - 1) / math.log2(i + 2) for i, g in enumerate(ideal))
    total_relevant = sum(g >= THRESHOLD for g in pooled_grades)
    hits, precision_sum = 0, 0.0
    for rank, relevance in enumerate(ranked_grades[:k], 1):
        if relevance >= THRESHOLD:
            hits += 1
            precision_sum += hits / rank
    return {
        "nDCG@10": dcg / idcg if idcg else 0.0,
        "AP@10": precision_sum / total_relevant if total_relevant else 0.0,
        "P@10": hits / k,
    }


def run(user_xlsx=None):
    inputs = OUT / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    user_path = inputs / "user_annotations.csv"
    source_url = "https://docs.google.com/spreadsheets/d/1djrX1j9OoHA0D1OSJdz7kHojpIMuoUXD5--rsjB17QQ/edit?gid=597158817"
    if user_xlsx:
        values = read_excel(user_xlsx)
        assert values[0][10] == "分数", "Expected the verified K-column score header"
        user_rows = [
            {"query_id": row[0], "query": row[1], "repo_id": str(int(row[2])),
             "full_name": row[3], "relevance": grade(row[10])}
            for row in values[1:] if row[0]
        ]
        if any(row["relevance"] is None for row in user_rows):
            raise ValueError("The user annotation source contains missing grades")
        write_csv(user_path, user_rows,
                  ["query_id", "query", "repo_id", "full_name", "relevance"])

    user_rows = read_csv(user_path)
    user_labels = {pair(row): grade(row["relevance"]) for row in user_rows}
    assert len(user_labels) == len(user_rows), "Duplicate user annotation keys"

    first_run = ROOT / "baseline_results/retrieval_results.csv"
    second_run = ROOT / "baseline_results_2/retrieval_results.csv"
    teammate_path = ROOT / "baseline_results_2/retrieval_results_1108.csv"
    first_rankings, second_rankings = read_csv(first_run), read_csv(second_run)
    values = read_excel(teammate_path)
    teammate_rows = [dict(zip(values[0], row)) for row in values[1:] if row[0]]
    identity_fields = ("query_id", "query", "method", "rank", "repo_id", "full_name")
    assert len(teammate_rows) == len(second_rankings)
    assert all(str(a[field]) == str(b[field])
               for a, b in zip(teammate_rows, second_rankings)
               for field in identity_fields), "Teammate rankings differ from the saved run"

    reviewed = read_csv(OUT / "annotation_resolutions.csv")
    resolutions = {pair(row): row for row in reviewed}
    assert len(resolutions) == len(reviewed)
    grouped = defaultdict(list)
    for row in teammate_rows:
        grouped[pair(row)].append(row)

    labels = dict(user_labels)
    audit = []
    for key, rows in grouped.items():
        observed = {grade(row["relevance"]) for row in rows}
        observed.discard(None)
        if len(observed) != 1:
            if key not in resolutions:
                raise ValueError(f"Unresolved conflicting/missing annotation: {key}")
            review = resolutions[key]
            value = grade(review["relevance"])
            assert value is not None
            audit.append({
                "query_id": key[0], "repo_id": key[1], "full_name": rows[0]["full_name"],
                "issue": "conflict" if observed else "missing",
                "original_scores": json.dumps(
                    [{"method": r["method"], "rank": r["rank"],
                      "relevance": grade(r["relevance"])} for r in rows]),
                "relevance": value, "reason": review["reason"],
                "evidence": review["evidence"],
            })
        else:
            assert key not in resolutions, f"Stale resolution entry: {key}"
            value = observed.pop()
        assert key not in labels, f"Overlapping annotation sources: {key}"
        labels[key] = value
    assert len(audit) == len(resolutions), "Unused resolution entry"

    rankings = first_rankings + second_rankings
    ranked_keys = {pair(row) for row in rankings}
    assert ranked_keys == set(labels), "Annotation coverage differs from the run union"
    assert all(value in range(5) for value in labels.values())
    queries = {}
    runs = defaultdict(list)
    for row in rankings:
        qid = row["query_id"]
        assert queries.setdefault(qid, row["query"]) == row["query"]
        runs[qid, row["method"]].append(row)
    assert len(queries) == 40
    for qid in queries:
        assert {method for query, method in runs if query == qid} == set(METHODS)
    for rows in runs.values():
        rows.sort(key=lambda row: int(row["rank"]))
        assert [int(row["rank"]) for row in rows] == list(range(1, 26))
        assert len({pair(row) for row in rows}) == 25

    qrels = [{"query_id": qid, "repo_id": rid, "relevance": value}
             for (qid, rid), value in sorted(labels.items(), key=lambda item: (item[0][0], int(item[0][1])))]
    write_csv(OUT / "qrels.csv", qrels, ["query_id", "repo_id", "relevance"])
    (OUT / "qrels.trec").write_text(
        "".join(f"{r['query_id']} 0 {r['repo_id']} {r['relevance']}\n" for r in qrels))
    annotated = [dict(row, relevance=labels[pair(row)]) for row in rankings]
    write_csv(OUT / "retrieval_results_annotated.csv", annotated,
              list(rankings[0]) + ["relevance"])
    write_csv(OUT / "annotation_review.csv", audit,
              ["query_id", "repo_id", "full_name", "issue", "original_scores",
               "relevance", "reason", "evidence"])

    pooled = defaultdict(list)
    for row in qrels:
        pooled[row["query_id"]].append(row["relevance"])
    per_query = []
    for (qid, method), rows in sorted(runs.items()):
        result = metrics([labels[pair(row)] for row in rows], pooled[qid])
        per_query.append({"query_id": qid, "query": queries[qid], "method": method,
                          **result, "pooled_relevant_ge3": sum(g >= THRESHOLD for g in pooled[qid]),
                          "judged_at_25": len(rows)})
    write_csv(OUT / "metrics_per_query.csv", per_query, list(per_query[0]))
    summary = []
    groups = {"all_40": set(queries), "q01_q20": {q for q in queries if int(q[1:]) <= 20},
              "q21_q40": {q for q in queries if int(q[1:]) > 20}}
    for group, qids in groups.items():
        for method in METHODS:
            records = [r for r in per_query if r["method"] == method and r["query_id"] in qids]
            summary.append({"group": group, "method": method, "queries": len(records),
                            "nDCG@10": mean(r["nDCG@10"] for r in records),
                            "MAP@10": mean(r["AP@10"] for r in records),
                            "P@10": mean(r["P@10"] for r in records)})
    write_csv(OUT / "metrics_summary.csv", summary, list(summary[0]))

    provenance = {"user_sheet": source_url, "user_score_column": "K (分数)",
                  "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                    for p in [user_path, first_run, second_run, teammate_path, OUT / "annotation_resolutions.csv"]},
                  "queries": len(queries), "ranking_rows": len(rankings), "qrels_rows": len(qrels),
                  "user_annotations": len(user_rows), "teammate_unique_annotations": len(grouped),
                  "duplicate_teammate_rows_collapsed": len(teammate_rows) - len(grouped),
                  "conflicts_reviewed": sum(r["issue"] == "conflict" for r in audit),
                  "missing_reviewed": sum(r["issue"] == "missing" for r in audit),
                  "unjudged_ranked_pairs": len(ranked_keys - set(labels)),
                  "zero_graded_relevance_queries": [q for q in sorted(queries) if not any(pooled[q])],
                  "zero_binary_relevance_queries": [q for q in sorted(queries) if not any(g >= THRESHOLD for g in pooled[q])],
                  "grade_distribution": dict(sorted(Counter(labels.values()).items()))}
    (OUT / "provenance.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2) + "\n")

    lines = ["# Baseline retrieval evaluation", "", "40 queries · 3 methods · top 25 pooled and judged per method.", "",
             "| Method | nDCG@10 | MAP@10 | P@10 |", "|---|---:|---:|---:|"]
    for row in summary[:3]:
        lines.append(f"| {row['method']} | {row['nDCG@10']:.4f} | {row['MAP@10']:.4f} | {row['P@10']:.4f} |")
    lines += ["", "## Annotation merge", "",
              f"- {len(user_rows):,} labels from the user's Google Sheet, column K; {len(grouped):,} unique labels from the teammate's ranking workbook.",
              "- Joined by (query_id, repo_id). Repeated results share one relevance label across all methods.",
              "- Reviewed 6 conflicting pairs and 1 missing label using the locally saved description/README. Decisions and original method-specific grades are in annotation_review.csv.",
              "- Every one of the 3,000 ranked rows has a label; no unjudged item was silently converted to zero.",
              "- Original input rankings and annotations were preserved. The teammate file has an XLSX container despite its .csv extension.",
              "", "## Metric definitions", "",
              "- nDCG@10: graded relevance 0–4, gain = 2^relevance − 1, log2(rank+1) discount; ideal order uses all unique judged items for that query across the three top-25 runs.",
              "- P@10 and MAP@10: relevance >= 3 is binary relevant. AP@10 sums precision at relevant hits within ranks 1–10 and divides by the TOTAL number of binary positives in the judged pool (map_cut convention; not min(R,10)). MAP averages AP over queries.",
              "- All 40 queries remain in the macro average. Zero ideal-DCG queries receive nDCG=0; zero binary-positive queries receive AP=0.",
              "- Zero ideal-DCG queries: " + (", ".join(provenance["zero_graded_relevance_queries"]) or "none") + ".",
              "- Zero binary-positive queries: " + (", ".join(provenance["zero_binary_relevance_queries"]) or "none") + ".",
              "- These are pooled top-25 judgments, not exhaustive corpus relevance. Random is one fixed saved random run (seed 42).",
              "- Annotation was not uniformly blinded: the teammate scored visible rankings; only the six observed duplicate disagreements were adjudicated here. No inter-annotator agreement statistic is justified because the two annotators covered different query sets.",
              "", "## By query set", "", "| Set | Method | nDCG@10 | MAP@10 | P@10 |", "|---|---|---:|---:|---:|"]
    for row in summary[3:]:
        lines.append(f"| {row['group']} | {row['method']} | {row['nDCG@10']:.4f} | {row['MAP@10']:.4f} | {row['P@10']:.4f} |")
    lines += ["", "## Re-run", "", "From the project directory: `python3 evaluate_baselines.py` (standard library only).",
              "", "To refresh the user's labels from a newly exported Google Sheet: `python3 evaluate_baselines.py --user-xlsx /absolute/path/to/export.xlsx`.", ""]
    (OUT / "RESULTS.md").write_text("\n".join(lines))
    print(json.dumps({"checks": provenance, "metrics": summary}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--user-xlsx", type=Path)
    args = parser.parse_args()
    run(args.user_xlsx)
