"""The runs of six search systems on a BEIR dataset, for cmd/gate's TestUnjudgedRates and TestUnjudgedCase (D100).

DATA is the directory of one dataset as scripts/data.sh unpacks it, and MODEL that of scripts/gate-products.py,
whose BM25, dense search and fusion this uses. WORK gets the runs, 100 documents a query, the qrels in TREC's
layout, the texts of the queries in queries.json, and the vectors, with which a run that was stopped goes on. A
document whose ID is the query's is left out, as in the runs of the repository (ArguAna). WANDS' runs are those that scripts/gate-products.py writes.

usage: uv run --no-project --python 3.12 --with bm25s==0.3.17,PyStemmer==3.2.1,onnxruntime==1.32.0,tokenizers==0.23.3,numpy==2.5.5,pandas==3.1.2,pyarrow==27.0.0,scikit-learn==1.9.1 \\
    python -I scripts/gate-unjudged.py DATA MODEL WORK
"""

import importlib.util
import json
import os
import sys

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

spec = importlib.util.spec_from_file_location("products", os.path.join(os.path.dirname(os.path.abspath(__file__)), "gate-products.py"))
products = importlib.util.module_from_spec(spec)
spec.loader.exec_module(products)


def nearest(queries, documents):
    """The documents of the highest scores above 0 for each query, as (document, score) lists, best first."""
    run = []
    for i in range(0, queries.shape[0], 256):
        scores = queries[i : i + 256] @ documents.T
        for row in scores.toarray() if hasattr(scores, "toarray") else scores:
            near = np.argsort(-row, kind="stable")[: products.DEPTH]
            run.append([(int(d), float(row[d])) for d in near if row[d] > 0])
    return run


def main(data, model, work):
    os.makedirs(work, exist_ok=True)
    qrels = {}
    with open(os.path.join(data, "qrels", "test.tsv"), encoding="utf-8") as f:
        next(f)
        for line in f:
            q, d, grade = line.split()
            qrels.setdefault(q, {})[d] = grade
    with open(os.path.join(work, "qrels.txt"), "w", encoding="utf-8") as f:
        for q, judged in qrels.items():
            for d, grade in judged.items():
                print(q, 0, d, grade, file=f)
    with open(os.path.join(data, "corpus.jsonl"), encoding="utf-8") as f:
        corpus = [json.loads(line) for line in f]
    ids, texts = [d["_id"] for d in corpus], [f"{d.get('title', '')} {d['text']}".strip() for d in corpus]
    with open(os.path.join(data, "queries.jsonl"), encoding="utf-8") as f:
        queries = {q["_id"]: q["text"] for q in map(json.loads, f) if q["_id"] in qrels}
    asked = list(queries.values())
    with open(os.path.join(work, "queries.json"), "w", encoding="utf-8") as f:
        json.dump(queries, f)

    tfidf = TfidfVectorizer(stop_words="english", sublinear_tf=True, dtype=np.float32)
    documents = tfidf.fit_transform(texts)
    svd = TruncatedSVD(200, random_state=0)
    reduced = normalize(svd.fit_transform(documents))
    runs = {
        "bm25": products.bm25(texts, asked),
        "tfidf": nearest(tfidf.transform(asked), documents),
        "lsa": nearest(normalize(svd.transform(tfidf.transform(asked))), reduced),
        "dense": products.dense(texts, asked, products.checked(model, "model_qint8_avx512_vnni.onnx"), products.checked(model, "tokenizer.json"), work),
    }
    runs["mix"] = products.rrf(runs["bm25"], runs["tfidf"], runs["lsa"])
    runs["hybrid"] = products.rrf(runs["bm25"], runs["dense"])
    for system, run in runs.items():
        with open(os.path.join(work, system + ".run"), "w", encoding="utf-8") as f:
            for q, hits in zip(queries, run):
                for rank, (d, score) in enumerate(((ids[d], s) for d, s in hits if ids[d] != q), 1):
                    f.write(f"{q} Q0 {d} {rank} {score!r} {system}\n")
        print(f"{system}: {sum(map(len, run))} lines, nothing found for {run.count([])} of {len(run)} queries", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
