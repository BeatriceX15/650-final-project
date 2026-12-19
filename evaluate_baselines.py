import csv
import math
from collections import defaultdict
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


def run():
    labels = {}
    rankings = []
    for part in ["01-20", "21-40"]:
        path = ROOT / "annotations" / f"queries_{part}_labeled.csv"
        for row in read_csv(path):
            key = pair(row)
            if key in labels:
                raise ValueError(f"Duplicate label: {key}")
            labels[key] = grade(row["relevance"])
    paths = [OUT / f"rankings_{part}.csv" for part in ["01-20", "21-40"]]
    if all(path.exists() for path in paths):
        for path in paths:
            rankings.extend(read_csv(path))
    else:
        rankings = read_csv(OUT / "retrieval_results_annotated.csv")
        for row in rankings:
            row.pop("relevance")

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
    annotated = [dict(row, relevance=labels[pair(row)]) for row in rankings]
    write_csv(OUT / "retrieval_results_annotated.csv", annotated,
              list(rankings[0]) + ["relevance"])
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
    for row in summary[:3]:
        print(row)


if __name__ == "__main__":
    run()
