# Baseline retrieval evaluation

40 queries · 3 methods · top 25 pooled and judged per method.

| Method | nDCG@10 | MAP@10 | P@10 |
|---|---:|---:|---:|
| BM25 | 0.4450 | 0.2601 | 0.1650 |
| TF-IDF | 0.4067 | 0.2259 | 0.1525 |
| Random | 0.0586 | 0.0187 | 0.0225 |

## Annotation merge

- 1,193 labels from the user's Google Sheet, column K; 1,209 unique labels from the teammate's ranking workbook.
- Joined by (query_id, repo_id). Repeated results share one relevance label across all methods.
- Reviewed 6 conflicting pairs and 1 missing label using the locally saved description/README. Decisions and original method-specific grades are in annotation_review.csv.
- Every one of the 3,000 ranked rows has a label; no unjudged item was silently converted to zero.
- Original input rankings and annotations were preserved. The teammate file has an XLSX container despite its .csv extension.

## Metric definitions

- nDCG@10: graded relevance 0–4, gain = 2^relevance − 1, log2(rank+1) discount; ideal order uses all unique judged items for that query across the three top-25 runs.
- P@10 and MAP@10: relevance >= 3 is binary relevant. AP@10 sums precision at relevant hits within ranks 1–10 and divides by the TOTAL number of binary positives in the judged pool (map_cut convention; not min(R,10)). MAP averages AP over queries.
- All 40 queries remain in the macro average. Zero ideal-DCG queries receive nDCG=0; zero binary-positive queries receive AP=0.
- Zero ideal-DCG queries: none.
- Zero binary-positive queries: q13, q24, q29, q31, q36.
- These are pooled top-25 judgments, not exhaustive corpus relevance. Random is one fixed saved random run (seed 42).
- Annotation was not uniformly blinded: the teammate scored visible rankings; only the six observed duplicate disagreements were adjudicated here. No inter-annotator agreement statistic is justified because the two annotators covered different query sets.

## By query set

| Set | Method | nDCG@10 | MAP@10 | P@10 |
|---|---|---:|---:|---:|
| q01_q20 | BM25 | 0.4745 | 0.3323 | 0.1550 |
| q01_q20 | TF-IDF | 0.4760 | 0.3017 | 0.1550 |
| q01_q20 | Random | 0.0517 | 0.0305 | 0.0200 |
| q21_q40 | BM25 | 0.4155 | 0.1880 | 0.1750 |
| q21_q40 | TF-IDF | 0.3375 | 0.1501 | 0.1500 |
| q21_q40 | Random | 0.0654 | 0.0070 | 0.0250 |

## Re-run

From the project directory: `python3 evaluate_baselines.py` (standard library only).

To refresh the user's labels from a newly exported Google Sheet: `python3 evaluate_baselines.py --user-xlsx /absolute/path/to/export.xlsx`.
