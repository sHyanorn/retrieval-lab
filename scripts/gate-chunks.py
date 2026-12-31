"""Three searches over the chunks of Wikipedia articles, cut in three ways, for cmd/gate's tests of -metric (D108, D111).

SQUAD is train-v1.1.json or dev-v1.1.json of https://rajpurkar.github.io/SQuAD-explorer/ (CC BY-SA 4.0), whose
questions have the place of their answer in an article. The articles FIRST to LAST, from 0, are the corpus, and
their questions, or with COUNT that many of them drawn at random, are the queries. MODEL is that of
scripts/gate-products.py, whose BM25, dense search and fusion this uses.

WORK gets questions.tsv, a query ID and its article a line, and for chunks of 400 and 800 characters and for those
of 400 that share 100 with the next, in 400-0, 800-0 and 400-100: qrels.txt, whose relevant chunks hold the whole
answer; bm25.run, dense.run and hybrid.run, 100 chunks a query; and ids.tsv with three IDs of each chunk: the
article and the chunk's number in it, which the other files have, a hash of its text, and the article and the place
where the chunk starts. A question whose answer no chunk holds whole has a line of the grade 0.

usage: uv run --no-project --python 3.12 --with bm25s==0.3.17,PyStemmer==3.2.1,onnxruntime==1.32.0,tokenizers==0.23.3,numpy==2.5.5,pandas==3.1.2,pyarrow==27.0.0 \\
    python -I scripts/gate-chunks.py SQUAD FIRST LAST MODEL WORK [COUNT]
"""

import hashlib
import importlib.util
import json
import os
import random
import sys

spec = importlib.util.spec_from_file_location("products", os.path.join(os.path.dirname(os.path.abspath(__file__)), "gate-products.py"))
products = importlib.util.module_from_spec(spec)
spec.loader.exec_module(products)

products.SHA256 |= {
    "train-v1.1.json": "3527663986b8295af4f7fcdff1ba1ff3f72d07d61a20f487cb238a6ef92fd955",
    "dev-v1.1.json": "95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9",
}


def chunks(text, size, lap):
    """The start and end of each chunk of about size characters, cut at spaces."""
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text) and (space := text.rfind(" ", start, end)) > start:
            end = space
        yield start, end
        if end == len(text):
            return
        start = max(end - lap, start + 1)
        while start < len(text) and text[start - 1] != " ":
            start += 1


def main(squad, first, last, model, work, count=None):
    articles, asked = {}, []
    with open(products.checked(*os.path.split(squad)), encoding="utf-8") as f:
        for article in json.load(f)["data"][int(first) : int(last)]:
            text = ""
            for paragraph in article["paragraphs"]:
                for q in paragraph["qas"]:
                    answer = q["answers"][0]
                    start = len(text) + answer["answer_start"]
                    asked.append((q["id"], article["title"], q["question"], start, start + len(answer["text"])))
                text += paragraph["context"] + "\n\n"
            articles[article["title"]] = text
    if count:
        asked = random.Random(1).sample(asked, int(count))
    os.makedirs(work, exist_ok=True)
    with open(os.path.join(work, "questions.tsv"), "w", encoding="utf-8") as f:
        for q, article, *_ in asked:
            print(q, article, sep="\t", file=f)
    onnx, tokenizer = products.checked(model, "model_qint8_avx512_vnni.onnx"), products.checked(model, "tokenizer.json")
    for size, lap in ((400, 0), (800, 0), (400, 100)):
        out = os.path.join(work, f"{size}-{lap}")
        os.makedirs(out, exist_ok=True)
        corpus = [(f"{a}_{i}", a, s, e) for a, text in articles.items() for i, (s, e) in enumerate(chunks(text, size, lap))]
        texts = [articles[a][s:e] for _, a, s, e in corpus]
        with open(os.path.join(out, "ids.tsv"), "w", encoding="utf-8") as f:
            for (name, a, s, _), text in zip(corpus, texts):
                print(name, hashlib.sha256(text.strip().encode()).hexdigest()[:16], f"{a}:{s}", sep="\t", file=f)
        with open(os.path.join(out, "qrels.txt"), "w", encoding="utf-8") as f:
            for q, article, _, start, end in asked:
                right = [name for name, a, s, e in corpus if a == article and s <= start and end <= e]
                for name in right:
                    print(q, 0, name, 1, file=f)
                if not right:
                    print(q, 0, "none-whole", 0, file=f)
        questions = [q[2] for q in asked]
        runs = {"bm25": products.bm25(texts, questions), "dense": products.dense(texts, questions, onnx, tokenizer, out)}
        runs["hybrid"] = products.rrf(runs["bm25"], runs["dense"])
        for system, run in runs.items():
            with open(os.path.join(out, system + ".run"), "w", encoding="utf-8") as f:
                for (q, *_), hits in zip(asked, run):
                    for rank, (d, score) in enumerate(hits, 1):
                        f.write(f"{q} Q0 {corpus[d][0]} {rank} {score!r} {system}\n")
        print(f"{size}-{lap}: {len(corpus)} chunks, {len(asked)} questions", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
