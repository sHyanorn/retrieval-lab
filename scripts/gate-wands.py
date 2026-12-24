"""The nDCG@10 of six search systems on each query of Wayfair's WANDS, for cmd/gate's TestVerdictRates (D096).

WANDS (https://github.com/wayfair/WANDS, MIT licence) has 480 queries, 42,994 products and 233,448
judgements. DATA holds its dataset/ files product.csv, query.csv and label.csv, MODEL the files
onnx/model_qint8_avx512_vnni.onnx and tokenizer.json of sentence-transformers/all-MiniLM-L6-v2, each
in one directory, and all five are checked against their SHA-256. WORK gets the qrels in BEIR's layout
and in TREC's, and the six TREC runs of 100 products a query. bin/eval, which `make build` builds,
scores the runs. Writes results/gate-verdicts/wands-queries.tsv (or OUT).

The int8 model's kernels, and so the last digits of the vectors' scores, depend on the CPU.

usage: uv run --no-project --python 3.12 --with bm25s==0.3.17,PyStemmer==3.2.1,onnxruntime==1.32.0,tokenizers==0.23.3,numpy==2.5.5,pandas==3.1.2 \\
    python -I scripts/gate-wands.py DATA MODEL WORK [OUT]
"""

import hashlib
import os
import subprocess
import sys

import bm25s
import numpy as np
import onnxruntime
import pandas as pd
import Stemmer
import tokenizers

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEPTH = 100
GRADES = {"Exact": 2, "Partial": 1, "Irrelevant": 0}
SHA256 = {
    "product.csv": "d993926254572e6eba96c8fd87cc549a17fb91ad3748308036eee4cf92b10ac6",
    "query.csv": "63b61660560fecc33ec490804c7e2b81402ee3e7c31a9cbb5e03736639f68e95",
    "label.csv": "c11fe81ad62f17f56f316b0ec9630ebe8fbe1393578cb0ca4f05c17253a180ef",
    "model_qint8_avx512_vnni.onnx": "4278337fd0ff3c68bfb6291042cad8ab363e1d9fbc43dcb499fe91c871902474",
    "tokenizer.json": "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
}


def checked(directory, name):
    path = os.path.join(directory, name)
    with open(path, "rb") as f:
        got = hashlib.file_digest(f, "sha256").hexdigest()
    if got != SHA256[name]:
        sys.exit(f"{path}: SHA-256 {got}, want {SHA256[name]}")
    return path


def bm25(texts, queries):
    """The best products of each query, as (product, score) lists, best first."""
    stemmer = Stemmer.Stemmer("english")

    def tokens(xs):
        return bm25s.tokenize(xs, stopwords="en", stemmer=stemmer, show_progress=False)

    index = bm25s.BM25(k1=1.2, b=0.75)
    index.index(tokens(texts), show_progress=False)
    docs, scores = index.retrieve(tokens(queries), k=DEPTH, n_threads=4, show_progress=False)
    return [[(int(d), float(s)) for d, s in zip(*row) if s > 0] for row in zip(docs, scores)]


def dense(texts, queries, model, tokenizer):
    tok = tokenizers.Tokenizer.from_file(tokenizer)
    tok.enable_truncation(64)
    tok.enable_padding()
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 4
    session = onnxruntime.InferenceSession(model, options)

    def encode(xs):
        order = np.argsort([len(x) for x in xs], kind="stable")
        out = np.zeros((len(xs), 384), "float32")
        for i in range(0, len(xs), 128):
            batch = order[i : i + 128]
            e = tok.encode_batch([xs[j] for j in batch])
            ids, mask = (np.array([getattr(x, a) for x in e], "int64") for a in ("ids", "attention_mask"))
            hidden = session.run(None, {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)})[0]
            mean = (hidden * mask[..., None]).sum(1) / mask.sum(1)[:, None]
            out[batch] = mean / np.linalg.norm(mean, axis=1, keepdims=True)
        return out

    scores = encode(queries) @ encode(texts).T
    best = np.argsort(-scores, axis=1, kind="stable")[:, :DEPTH]
    return [[(int(d), float(row[d])) for d in top] for row, top in zip(scores, best)]


def rrf(*runs):
    """Reciprocal rank fusion with k 60."""
    out = []
    for lists in zip(*runs):
        scores = {}
        for hits in lists:
            for rank, (d, _) in enumerate(hits, 1):
                scores[d] = scores.get(d, 0) + 1 / (60 + rank)
        out.append(sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:DEPTH])
    return out


def main(data, model, work, out=os.path.join(REPO, "results", "gate-verdicts", "wands-queries.tsv")):
    products, queries, labels = (
        pd.read_csv(checked(data, name), sep="\t", dtype=str, keep_default_na=False) for name in ("product.csv", "query.csv", "label.csv")
    )
    grades = {}
    for q, p, label in zip(labels.query_id, labels.product_id, labels.label):
        grades[q, p] = max(GRADES[label], grades.get((q, p), 0))
    print(len(products), "products,", len(queries), "queries,", len(labels), "judgements of", len(grades), "pairs")
    os.makedirs(os.path.join(work, "qrels"), exist_ok=True)
    with open(os.path.join(work, "qrels", "test.tsv"), "w") as f, open(os.path.join(work, "qrels.txt"), "w") as g:
        f.write("query-id\tcorpus-id\tscore\n")
        for (q, p), grade in grades.items():
            f.write(f"{q}\t{p}\t{grade}\n")
            g.write(f"{q} 0 {p} {grade}\n")

    texts, name = queries["query"].tolist(), products.product_name
    with_class = name + " " + products.product_class
    all_text = with_class + " " + products["category hierarchy"] + " " + products.product_features + " " + products.product_description
    runs = {"title": bm25(name.tolist(), texts), "titleclass": bm25(with_class.tolist(), texts), "alltext": bm25(all_text.tolist(), texts)}
    runs["dense"] = dense(name.tolist(), texts, checked(model, "model_qint8_avx512_vnni.onnx"), checked(model, "tokenizer.json"))
    runs["hybrid"] = rrf(runs["titleclass"], runs["dense"])
    runs["hybrid-all"] = rrf(runs["alltext"], runs["dense"])

    ndcg = {}
    for system, run in runs.items():
        path = os.path.join(work, system + ".run")
        with open(path, "w") as f:
            for q, hits in zip(queries.query_id, run):
                for rank, (d, score) in enumerate(hits, 1):
                    f.write(f"{q} Q0 {products.product_id[d]} {rank} {score!r} {system}\n")
        lines = subprocess.run([os.path.join(REPO, "bin", "eval"), "-data", work, "-run", path, "-per-query"], check=True, capture_output=True, text=True).stdout.splitlines()
        ndcg[system] = {q: v for q, v, *_ in (line.split("\t") for line in lines[1:])}
        print(f"{system}: nDCG@10 {sum(map(float, ndcg[system].values())) / len(ndcg[system]):.4f}")
    with open(out, "w") as f:
        print("qid", *ndcg, sep="\t", file=f)
        for q in ndcg["title"]:
            print(q, *(s[q] for s in ndcg.values()), sep="\t", file=f)


if __name__ == "__main__":
    main(*sys.argv[1:])
