import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from evaluate_baselines import OUT, ROOT, metrics, read_csv, write_csv
from run_baselines import clean_text


TOP_K = 25
BATCH_SIZE = 8
INPUT_FIELDS = {
    "input_ids": "ids",
    "attention_mask": "attention_mask",
    "token_type_ids": "type_ids",
}


class CrossEncoder:
    def __init__(self, model_dir):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        self.session = ort.InferenceSession(
            str(model_dir / "model.onnx"),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        self.tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=512)
        self.tokenizer.enable_padding()
        self.inputs = {tensor.name: INPUT_FIELDS[tensor.name]
                       for tensor in self.session.get_inputs()}

    def predict(self, pairs):
        scores = []
        for start in range(0, len(pairs), BATCH_SIZE):
            batch = self.tokenizer.encode_batch(pairs[start:start + BATCH_SIZE])
            inputs = {
                name: np.array([getattr(item, field) for item in batch], dtype=np.int64)
                for name, field in self.inputs.items()
            }
            logits = self.session.run(None, inputs)[0]
            scores.extend(logits.flatten().tolist())
        if len(scores) != len(pairs) or not np.isfinite(scores).all():
            raise ValueError("Expected one finite cross-encoder score per candidate")
        return scores


def load_candidates():
    groups = defaultdict(list)
    for row in read_csv(OUT / "retrieval_results_annotated.csv"):
        if row["method"] == "BM25" and int(row["rank"]) <= TOP_K:
            groups[row["query_id"]].append(row)

    for query_id, rows in groups.items():
        rows.sort(key=lambda row: int(row["rank"]))
        ranks = [int(row["rank"]) for row in rows]
        repo_ids = {row["repo_id"] for row in rows}
        if ranks != list(range(1, TOP_K + 1)) or len(repo_ids) != TOP_K:
            raise ValueError(f"Expected {TOP_K} distinct BM25 results for {query_id}")
    return groups


def load_documents():
    docs = {}
    with (ROOT / "data" / "projects.jsonl").open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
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

    print(f"Reranking {len(groups)} queries with {TOP_K} candidates each", flush=True)
    results, scores = [], []
    for query_id, rows in groups.items():
        pairs = [(row["query"], docs[row["repo_id"]]) for row in rows]
        for row, score in zip(rows, model.predict(pairs), strict=True):
            row["ce_score"] = score
        reranked = sorted(rows, key=lambda row: row["ce_score"], reverse=True)

        # Evaluate both rankings against the same judged pool.
        pool = labels[query_id]
        for method, ranking in [("BM25", rows), ("BM25+CE", reranked)]:
            grades = [pool[row["repo_id"]] for row in ranking]
            scores.append({
                "query_id": query_id,
                "method": method,
                **metrics(grades, pool.values()),
            })

        for rank, row in enumerate(reranked[:10], 1):
            results.append({
                "query_id": query_id,
                "query": row["query"],
                "rank": rank,
                "bm25_rank": row["rank"],
                "repo_id": row["repo_id"],
                "full_name": row["full_name"],
                "repo_url": row["repo_url"],
                "ce_score": row["ce_score"],
                "relevance": pool[row["repo_id"]],
            })

    summary = []
    for method in ("BM25", "BM25+CE"):
        rows = [row for row in scores if row["method"] == method]
        summary.append({
            "method": method,
            "nDCG@10": mean(row["nDCG@10"] for row in rows),
            "MAP@10": mean(row["AP@10"] for row in rows),
            "P@10": mean(row["P@10"] for row in rows),
        })

    write_csv(OUT / "reranked_top10.csv", results, results[0].keys())
    write_csv(OUT / "rerank_per_query.csv", scores, scores[0].keys())
    write_csv(OUT / "rerank_summary.csv", summary, summary[0].keys())
    for row in summary:
        print(row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Rerank the BM25 results with MiniLM.")
    parser.add_argument("--model-dir", type=Path, default=ROOT / ".models",
                        help="Directory containing model.onnx and tokenizer.json")
    args = parser.parse_args()
    missing = [name for name in ("model.onnx", "tokenizer.json")
               if not (args.model_dir / name).is_file()]
    if missing:
        parser.error(f"Missing {', '.join(missing)} in {args.model_dir}. See README.md.")
    run(CrossEncoder(args.model_dir), load_documents())
