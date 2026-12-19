import json
from collections import defaultdict
from statistics import mean

from evaluate_baselines import ROOT, OUT, metrics, read_csv, write_csv
from run_baselines import clean_text


MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def load_candidates():
    groups = defaultdict(list)
    for row in read_csv(OUT / "retrieval_results_annotated.csv"):
        if row["method"] == "BM25" and int(row["rank"]) <= 25:
            groups[row["query_id"]].append(row)

    for qid, rows in groups.items():
        rows.sort(key=lambda r: int(r["rank"]))
        if len({r["repo_id"] for r in rows}) != 25 or len(rows) != 25:
            raise ValueError(f"Expected 25 distinct BM25 results for {qid}")
    return groups


def load_documents():
    docs = {}
    with (ROOT / "projects.jsonl").open(encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            repo = json.loads(line)
            description = repo.get("description") or ""
            readme = clean_text(repo.get("readme_raw") or "")
            docs[str(repo["repo_id"])] = description + "\n" + readme[:1800]
    return docs


def run(model, docs):
    groups = load_candidates()
    labels = defaultdict(dict)
    for row in read_csv(OUT / "qrels.csv"):
        labels[row["query_id"]][row["repo_id"]] = int(row["relevance"])
    if not groups or groups.keys() != labels.keys():
        raise ValueError("BM25 and qrels have different query sets")

    results, scores = [], []
    for qid, rows in groups.items():
        pairs = [(r["query"], docs[r["repo_id"]]) for r in rows]
        predictions = model.predict(pairs, batch_size=16, show_progress_bar=False)
        for row, score in zip(rows, predictions, strict=True):
            row["ce_score"] = float(score)
        reranked = sorted(rows, key=lambda r: r["ce_score"], reverse=True)

        # Keep the same judged pool for both rankings.
        pool = labels[qid]
        for method, ranking in [("BM25", rows), ("BM25+CE", reranked)]:
            grades = [pool[r["repo_id"]] for r in ranking]
            scores.append({"query_id": qid, "method": method,
                           **metrics(grades, pool.values())})

        for rank, row in enumerate(reranked[:10], 1):
            results.append({
                "query_id": qid, "query": row["query"], "rank": rank,
                "bm25_rank": row["rank"], "repo_id": row["repo_id"],
                "full_name": row["full_name"], "repo_url": row["repo_url"],
                "ce_score": row["ce_score"], "relevance": pool[row["repo_id"]]
            })

    summary = []
    for method in ["BM25", "BM25+CE"]:
        rows = [r for r in scores if r["method"] == method]
        summary.append({
            "method": method,
            "nDCG@10": mean(r["nDCG@10"] for r in rows),
            "MAP@10": mean(r["AP@10"] for r in rows),
            "P@10": mean(r["P@10"] for r in rows)
        })
        print(summary[-1])

    write_csv(OUT / "reranked_top10.csv", results, results[0].keys())
    write_csv(OUT / "rerank_per_query.csv", scores, scores[0].keys())
    write_csv(OUT / "rerank_summary.csv", summary, summary[0].keys())


if __name__ == "__main__":
    from sentence_transformers import CrossEncoder

    documents = load_documents()
    run(CrossEncoder(MODEL, max_length=512), documents)
