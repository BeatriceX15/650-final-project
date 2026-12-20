"""Local search interface: BM25 top 25 -> cross-encoder rerank -> top 10.

Run: python3 app.py            then open http://127.0.0.1:8000
The server uses only the standard library. The cross-encoder needs the
packages and model files described in README.md; without them it falls back to
the plain BM25 ranking and says so in the page.
"""

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from run_baselines import BM25, RepositoryIndex, clean_text, search

ROOT = Path(__file__).resolve().parent
CANDIDATES = 25
TOP_N = 10
MAX_QUERY_CHARS = 200


class SearchEngine:
    def __init__(self, model_dir):
        with (ROOT / "data" / "projects.jsonl").open(encoding="utf-8") as file:
            self.repos = {int(r["repo_id"]): r
                          for r in map(json.loads, filter(str.strip, file))}
        self.stopwords = set((ROOT / "data" / "stopwords.txt")
                             .read_text(encoding="utf-8").splitlines())
        self.stopwords -= {"no", "not", "without"}  # same as the baselines
        documents = {i: clean_text("\n".join([r["name"], r["description"] or "",
                                              " ".join(r["topics"]), r["readme_raw"]]))
                     for i, r in self.repos.items()}
        self.index = RepositoryIndex(documents, self.stopwords)
        self.bm25 = BM25(self.index)
        # Cross-encoder input matches rerank.py: description + first 1,800 README chars.
        self.reranker_text = {i: (r["description"] or "") + "\n" +
                              clean_text(r["readme_raw"] or "")[:1800]
                              for i, r in self.repos.items()}
        self.model, self.reranker_note = self._load_model(model_dir)

    @staticmethod
    def _load_model(model_dir):
        missing = [n for n in ("model.onnx", "tokenizer.json")
                   if not (model_dir / n).is_file()]
        if missing:
            return None, f"Cross-encoder files missing in {model_dir}: {', '.join(missing)}"
        try:
            from rerank import CrossEncoder
            return CrossEncoder(model_dir), ""
        except ImportError as error:
            return None, f"Cross-encoder dependencies not installed ({error.name})"

    def search(self, query):
        ranked = search(query, self.index, self.bm25, self.stopwords)[:CANDIDATES]
        scores = None
        if self.model and ranked:
            pairs = [(query, self.reranker_text[doc_id]) for doc_id, _ in ranked]
            scores = self.model.predict(pairs)
            order = sorted(range(len(ranked)), key=lambda i: -scores[i])
        else:
            order = list(range(len(ranked)))
        results = []
        for new_rank, i in enumerate(order[:TOP_N], 1):
            doc_id, bm25_score = ranked[i]
            repo = self.repos[doc_id]
            results.append({
                "rank": new_rank, "bm25_rank": i + 1,
                "name": repo["full_name"], "repo_url": repo["repo_url"],
                "readme_url": repo.get("readme_url"),
                "description": repo.get("description") or "",
                "language": repo.get("language"), "topics": repo.get("topics") or [],
                "owner": repo.get("owner"),
                "bm25_score": round(bm25_score, 3),
                "ce_score": round(scores[i], 3) if scores else None,
            })
        return {"query": query, "reranked": scores is not None,
                "note": self.reranker_note, "results": results}


def make_handler(engine):
    page = (ROOT / "web" / "index.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def _send(self, status, body, content_type):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            url = urlparse(self.path)
            if url.path == "/":
                self._send(200, page, "text/html; charset=utf-8")
            elif url.path == "/api/search":
                query = " ".join(parse_qs(url.query).get("q", [""])[0].split())
                if not query or len(query) > MAX_QUERY_CHARS:
                    body = {"error": f"Enter a query of 1-{MAX_QUERY_CHARS} characters."}
                    self._send(400, json.dumps(body).encode(), "application/json")
                else:
                    body = json.dumps(engine.search(query), ensure_ascii=False)
                    self._send(200, body.encode(), "application/json; charset=utf-8")
            else:
                self._send(404, b"Not found", "text/plain")

        def log_message(self, fmt, *args):
            pass

    return Handler


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model-dir", type=Path, default=ROOT / ".models")
    args = parser.parse_args()
    engine = SearchEngine(args.model_dir)
    print(f"Indexed {len(engine.repos)} repositories. "
          f"Reranker: {'on' if engine.model else 'off - ' + engine.reranker_note}")
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(engine))
    print(f"Open http://127.0.0.1:{args.port}")
    server.serve_forever()
