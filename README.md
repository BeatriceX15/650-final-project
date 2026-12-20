# GitHub repository search

The four files in annotations/ are split by query range. Each blank sheet contains one row per query and repository, including a README excerpt. Each labeled sheet contains the matching keys and a final relevance score from 0 to 4.

| Queries | Blank sheet | Reviewed labels | Pairs |
| --- | --- | --- | ---: |
| 01–20 | [Blank](annotations/queries_01-20_blank.csv) | [Labeled](annotations/queries_01-20_labeled.csv) | 1,193 |
| 21–40 | [Blank](annotations/queries_21-40_blank.csv) | [Labeled](annotations/queries_21-40_labeled.csv) | 1,209 |

For queries 21–40, the original worksheet recorded 1,500 rankings. Repeated query–repository pairs share a single label. See [label review](data/label_review.csv) for six conflicts and one missing score. The corpus and stopword list are in data/. Repository descriptions and README excerpts retain their original languages.

## Reproduce the baselines

From the project root, run with Python 3.10 or newer. No additional packages are required.

    python3 run_baselines.py
    python3 evaluate_baselines.py

The first command regenerates the blank sheets and rankings. It leaves the labeled sheets untouched. The second reads both labeled sheets and the rankings, then writes the evaluation files.

## Reproduce cross-encoder reranking

Run the baseline commands above first. Set up the reranker with Python 3.13:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install onnxruntime==1.32.0 tokenizers==0.22.2 numpy==2.5.5
mkdir -p .models
curl -fL https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2/resolve/main/onnx/model.onnx -o .models/model.onnx
curl -fL https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2/resolve/main/tokenizer.json -o .models/tokenizer.json
.venv/bin/python rerank.py
```

The first setup downloads the model. Subsequent runs use the local files. To use
another location for those files, pass `--model-dir PATH` to `rerank.py`.

The cross-encoder scores the BM25 top 25 for each query using each repository's
description and the first 1,800 characters of its cleaned README. The
tokenizer truncates query–document pairs to 512 tokens. Both rankings use the
same relevance judgments for evaluation.

## Results

- [Summary](evaluation/metrics_summary.csv) and [per-query metrics](evaluation/metrics_per_query.csv) compare BM25, TF-IDF and Random.
- [qrels.csv](evaluation/qrels.csv) contains 2,402 unique judgments. AP and precision count grades of 3 or 4 as relevant. AP@10 uses all relevant items in the judged pool as its denominator.
- [Ranked results](evaluation/retrieval_results_annotated.csv) contains 3,000 rows. For reranking, select only BM25 ranks 1–25 per query and evaluate against the full qrels.
- Reranking writes a [summary](evaluation/rerank_summary.csv), [per-query metrics](evaluation/rerank_per_query.csv), and the [top 10 results per query](evaluation/reranked_top10.csv).

## Search interface

A local web page takes a free-text query, retrieves the BM25 top 25, reranks them with the cross-encoder and shows the top 10. Each result lists the repository name, its repository and README links, and the language, owner and topics.

    .venv/bin/python app.py

Then open http://127.0.0.1:8000. The server listens on localhost. Run it with the `.venv` interpreter so the reranking packages are available; set up the cross-encoder as described above first. BM25 alone needs only the standard library, so plain `python3 app.py` also works but shows the BM25 ranking. If its packages or model files in `.models/` are missing, the page still works but shows the plain BM25 ranking and says so. Use `--port` and `--model-dir` to change the port or the model location.
