"""The nDCG@10 of six search systems on each query of a product search dataset, for cmd/gate's TestVerdictRates (D096, D098).

SET is wands, Wayfair's WANDS (https://github.com/wayfair/WANDS, MIT licence), whose DATA holds product.csv,
query.csv and label.csv of its dataset/ directory; or esci, the US queries of the test set of Amazon's
Shopping Queries Dataset (https://github.com/amazon-science/esci-data, Apache licence 2.0), whose DATA holds
the four files of the split test of https://huggingface.co/datasets/tasksource/esci as test-0.parquet to
test-3.parquet. MODEL holds onnx/model_qint8_avx512_vnni.onnx and tokenizer.json of
sentence-transformers/all-MiniLM-L6-v2, both in the one directory. All are checked against their SHA-256.
WORK gets the qrels in BEIR's layout and in TREC's, the six TREC runs of at most 100 products a query, the
texts of the queries in queries.json, and the vectors, with which a run that was stopped goes on. bin/eval,
which `make build` builds, scores the runs.

Writes results/gate-verdicts/SET-queries.tsv (or OUT), with - for a query for which a system found nothing.
The int8 model's kernels, and so the last digits of the vectors' scores, depend on the CPU.

usage: uv run --no-project --python 3.12 --with bm25s==0.3.17,PyStemmer==3.2.1,onnxruntime==1.32.0,tokenizers==0.23.3,numpy==2.5.5,pandas==3.1.2,pyarrow==27.0.0 \\
    python -I scripts/gate-products.py SET DATA MODEL WORK [OUT]
"""

import hashlib
import json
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
SHA256 = {
    "product.csv": "d993926254572e6eba96c8fd87cc549a17fb91ad3748308036eee4cf92b10ac6",
    "query.csv": "63b61660560fecc33ec490804c7e2b81402ee3e7c31a9cbb5e03736639f68e95",
    "label.csv": "c11fe81ad62f17f56f316b0ec9630ebe8fbe1393578cb0ca4f05c17253a180ef",
    "test-0.parquet": "01b0da5ffc4d8e414ae1d04e98c89bd06ebb35196796de1fd99032a775b04a8e",
    "test-1.parquet": "05464fbc5b8f52cd3ffdf25ef44934b4f1be3ffd7f9776812641946d6db7dab6",
    "test-2.parquet": "ccdf71514d154d66e1bd6cae9c9260748e738976858a0d604dbdacaf5ca058c4",
    "test-3.parquet": "0327278114a59c6c7815b30477412d44ac36186b426634a4a8828b8cf34d451f",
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


def wands(data):
    """The product IDs, the texts of BM25's three systems, the queries and the graded pairs of WANDS."""
    products, queries, labels = (
        pd.read_csv(checked(data, name), sep="\t", dtype=str, keep_default_na=False) for name in ("product.csv", "query.csv", "label.csv")
    )
    title = products.product_name
    with_class = title + " " + products.product_class
    texts = {
        "title": title,
        "titleclass": with_class,
        "alltext": with_class + " " + products["category hierarchy"] + " " + products.product_features + " " + products.product_description,
    }
    grades = labels.label.map({"Exact": 2, "Partial": 1, "Irrelevant": 0})
    return products.product_id, texts, dict(zip(queries.query_id, queries["query"])), zip(labels.query_id, labels.product_id, grades)


def esci(data):
    """The same of ESCI, whose grades are the task's gains of 1, 0.1, 0.01 and 0 times 100."""
    columns = ["query", "query_id", "product_id", "product_locale", "esci_label",
               "product_title", "product_brand", "product_color", "product_bullet_point", "product_description"]
    rows = pd.concat([pd.read_parquet(checked(data, f"test-{i}.parquet"), columns=columns).query("product_locale == 'us'") for i in range(4)])
    rows["query_id"] = rows.query_id.astype(str)
    products, queries = rows.drop_duplicates("product_id").reset_index(drop=True).fillna(""), rows.drop_duplicates("query_id")
    with_brand = products.product_title + " " + products.product_brand
    texts = {
        "title": products.product_title,
        "titlebrand": with_brand,
        "alltext": with_brand + " " + products.product_color + " " + products.product_bullet_point + " " + products.product_description,
    }
    grades = rows.esci_label.map({"Exact": 100, "Substitute": 10, "Complement": 1, "Irrelevant": 0})
    return products.product_id, texts, dict(zip(queries.query_id, queries["query"])), zip(rows.query_id, rows.product_id, grades)


def bm25(texts, queries):
    """The best products of each query, as (product, score) lists, best first."""
    stemmer = Stemmer.Stemmer("english")

    def tokens(xs):
        return bm25s.tokenize(xs, stopwords="en", stemmer=stemmer, show_progress=False)

    index = bm25s.BM25(k1=1.2, b=0.75)
    index.index(tokens(texts), show_progress=False)
    docs, scores = index.retrieve(tokens(queries), k=DEPTH, n_threads=4, show_progress=False)
    return [[(int(d), float(s)) for d, s in zip(*row) if s > 0] for row in zip(docs, scores)]


def dense(texts, queries, model, tokenizer, work):
    tok = tokenizers.Tokenizer.from_file(tokenizer)
    tok.enable_truncation(64)
    tok.enable_padding()
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 4
    session = onnxruntime.InferenceSession(model, options)

    def encode(xs, name):
        order = np.argsort([len(x) for x in xs], kind="stable")
        out = np.zeros((len(xs), 384), "float32")
        for start in range(0, len(xs), 12800):
            block, path = order[start : start + 12800], os.path.join(work, f"{name}-{start}.npy")
            if not os.path.exists(path):
                vectors = []
                for i in range(0, len(block), 128):
                    e = tok.encode_batch([xs[j] for j in block[i : i + 128]])
                    ids, mask = (np.array([getattr(x, a) for x in e], "int64") for a in ("ids", "attention_mask"))
                    hidden = session.run(None, {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)})[0]
                    mean = (hidden * mask[..., None]).sum(1) / mask.sum(1)[:, None]
                    vectors.append((mean / np.linalg.norm(mean, axis=1, keepdims=True)).astype("float32"))
                np.save(path + ".part.npy", np.concatenate(vectors))
                os.replace(path + ".part.npy", path)
            out[block] = np.load(path)
        return out

    q, d = encode(queries, "queries"), encode(texts, "products")
    run = []
    for i in range(0, len(q), 256):
        for row in q[i : i + 256] @ d.T:
            near = np.flatnonzero(row >= np.partition(row, -DEPTH)[-DEPTH])
            run.append([(int(j), float(row[j])) for j in near[np.argsort(-row[near], kind="stable")][:DEPTH]])
    return run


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


def main(dataset, data, model, work, out=None):
    ids, texts, queries, labels = {"wands": wands, "esci": esci}[dataset](data)
    grades, judgements = {}, 0
    for q, p, grade in labels:
        grades[q, p] = max(grade, grades.get((q, p), 0))
        judgements += 1
    print(len(ids), "products,", len(queries), "queries,", judgements, "judgements of", len(grades), "pairs", flush=True)
    os.makedirs(os.path.join(work, "qrels"), exist_ok=True)
    with open(os.path.join(work, "qrels", "test.tsv"), "w") as f, open(os.path.join(work, "qrels.txt"), "w") as g:
        f.write("query-id\tcorpus-id\tscore\n")
        for (q, p), grade in grades.items():
            f.write(f"{q}\t{p}\t{grade}\n")
            g.write(f"{q} 0 {p} {grade}\n")

    asked = list(queries.values())
    with open(os.path.join(work, "queries.json"), "w", encoding="utf-8") as f:
        json.dump(queries, f)
    runs = {system: bm25(t.tolist(), asked) for system, t in texts.items()}
    _, second, third = texts
    runs["dense"] = dense(texts["title"].tolist(), asked, checked(model, "model_qint8_avx512_vnni.onnx"), checked(model, "tokenizer.json"), work)
    runs["hybrid"] = rrf(runs[second], runs["dense"])
    runs["hybrid-all"] = rrf(runs[third], runs["dense"])

    ndcg = {}
    for system, run in runs.items():
        path = os.path.join(work, system + ".run")
        with open(path, "w") as f:
            for q, hits in zip(queries, run):
                for rank, (d, score) in enumerate(hits, 1):
                    f.write(f"{q} Q0 {ids[d]} {rank} {score!r} {system}\n")
        lines = subprocess.run([os.path.join(REPO, "bin", "eval"), "-data", work, "-run", path, "-per-query"], check=True, capture_output=True, text=True).stdout.splitlines()
        scores = {q: v for q, v, *_ in (line.split("\t") for line in lines[1:])}
        print(f"{system}: nDCG@10 {sum(map(float, scores.values())) / len(scores):.4f}, nothing found for {run.count([])} queries", flush=True)
        ndcg[system] = scores | {q: "-" for q, hits in zip(queries, run) if not hits}
    with open(out or os.path.join(REPO, "results", "gate-verdicts", f"{dataset}-queries.tsv"), "w") as f:
        print("qid", *ndcg, sep="\t", file=f)
        for q in ndcg["title"]:
            print(q, *(s[q] for s in ndcg.values()), sep="\t", file=f)


if __name__ == "__main__":
    main(*sys.argv[1:])
