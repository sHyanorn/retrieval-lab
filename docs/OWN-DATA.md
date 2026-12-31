# Your own data

## Gate a change on your own queries

The gate needs no corpus, only the judged queries and a run of each system on them. The qrels are a TREC qrels file, a line of query ID, 0, document ID and grade for each judged document, and each run a TREC run file from any engine, a line of query ID, Q0, document ID, rank, score and tag for each document retrieved. With `gate` [installed](GATE.md#install):

```bash
gate -qrels qrels.txt -baseline serving.run -candidate candidate.run -out report.json
```

The gate prints its verdict, pass, fail or cannot tell, with the reason, and writes the details to `report.json`. [GATE.md](GATE.md) has its [rules](GATE.md#rules), its [errors](GATE.md#exit-status-and-errors) with what to do about each, and how to read [the summary](GATE.md#the-summary).

## Convert a JSON or CSV file

The gate and `bin/eval` read TREC files, and an error names a run or qrels file that is JSON or CSV. This Python turns a JSON run and JSON qrels, `{"q1": {"d1": 0.9}}` with a score or a grade for each document, into TREC files. The run may also be the answer of Elasticsearch or OpenSearch to an `_msearch`, saved whole. The script stops at a search that timed out or lost a shard or a cluster, since the engine [sends the part that it found](https://www.elastic.co/guide/en/elasticsearch/reference/8.18/search-search.html) without an error. With `"allow_partial_search_results": false` in the header line of each search, the engine sends an error in place of a part. The answer holds no query IDs, so `queries.json` gives them in the order the searches were sent, `{"q1": "text of the query"}`. Save it without sorting its keys: in another order each query gets the answer to another one, and nothing says so:

```python
import json
import os

with open("run.json", encoding="utf-8-sig") as f:
    run = json.load(f)
if "responses" in run:
    with open("queries.json", encoding="utf-8-sig") as f:
        answers = dict(zip(json.load(f), run["responses"], strict=True))
    for q, a in answers.items():
        if "error" in a:
            raise SystemExit(f"query {q} failed: {(a['error'].get('root_cause') or [a['error']])[0]['reason']}")
        shards, clusters = a.get("_shards", {}), a.get("_clusters", {})
        lost = shards.get("failed") or shards.get("successful", 0) < shards.get("total", 0)  # OpenSearch does not count an unassigned shard as failed
        if a.get("timed_out") or lost or any(clusters.get(k) for k in ("skipped", "partial", "failed")):
            raise SystemExit(f"query {q} has only a part of its results, as it timed out or not every shard and cluster answered: send it again once they all do")
    run = {q: {h["_id"]: h["_score"] for h in a["hits"]["hits"]} for q, a in answers.items()}
with open("run.txt", "w", encoding="utf-8") as out:
    for q, docs in run.items():
        for d, score in (docs or {"none": 0}).items():  # no result
            print(q, "Q0", d, 0, score, "run", file=out)

if os.path.exists("qrels.json"):
    with open("qrels.json", encoding="utf-8-sig") as f, open("qrels.txt", "w", encoding="utf-8") as out:
        for q, docs in json.load(f).items():
            for d, grade in docs.items():
                print(q, 0, d, grade, file=out)
else:
    print("run.txt is written; there is no qrels.json, so qrels.txt is not")
```

And this a CSV run and CSV qrels, with the names of their columns in place of `query_id`, `doc_id`, `rank`, `score` and `relevance`:

```python
import csv
import os

with open("run.csv", encoding="utf-8-sig", newline="") as f, open("run.txt", "w", encoding="utf-8") as out:
    for r in csv.DictReader(f):
        print(r["query_id"], "Q0", r["doc_id"], r["rank"], r["score"], "run", file=out)

if os.path.exists("qrels.csv"):
    with open("qrels.csv", encoding="utf-8-sig", newline="") as f, open("qrels.txt", "w", encoding="utf-8") as out:
        for r in csv.DictReader(f):
            print(r["query_id"], 0, r["doc_id"], r["relevance"], file=out)
else:
    print("run.txt is written; there is no qrels.csv, so qrels.txt is not")
```

The line of the document `none` says that a query found nothing. Write 0 for the rank of a run that has none. A higher score must mean a better document: for distances, write the negated distance.

## Run the pipeline on your own corpus

The pipeline reads a directory laid out as a BEIR dataset:

- `corpus.jsonl`: a document per line, `{"_id": "d1", "title": "Espresso", "text": "Espresso forces hot water through ground coffee."}`
- `queries.jsonl`: a query per line, `{"_id": "q1", "text": "how is espresso made"}`
- `qrels/test.tsv`: a header line, then a line of query ID, document ID and grade, separated by tabs, for each judged document

It runs the queries of `qrels/test.tsv`. Each query's hits leave out the document whose ID is the query's, as Pyserini's `--remove-query` does for ArguAna, whose queries are documents of its corpus; `-keep-self` keeps it. `bin/bm25` and the exact run of `bin/dense` say on stderr for how many queries they left it out. When the qrels judge that document relevant, as they may when queries and documents are both numbered from 1, `bin/bm25` and `bin/dense` exit with 1 and name the queries. When your queries are not documents of your corpus but some query IDs are also document IDs, run `bin/bm25` and `bin/dense` with `-keep-self`, or the hits drop a real document and the score can come out too high. From the repository's root, with the directory at `mydata`, on Linux x86-64:

```bash
make build
bin/bm25 -data mydata -index mydata-index -run bm25.run
make dense-assets DENSE_DATASETS=
ort=../retrieval-lab-data/dense/onnxruntime-1.31.1/onnxruntime/capi/libonnxruntime.so.1.31.1
bin/embed -data mydata -out mydata-vectors -model ../retrieval-lab-data/dense -ort $ort
bin/dense -data mydata -vectors mydata-vectors -model ../retrieval-lab-data/dense -ort $ort -run bge.run
bin/fuse -bm25 bm25.run -bge bge.run -rrf hybrid.run -norm normalize.run
TOKENIZER_ONLY=gte-reranker-modernbert-base scripts/rerank.sh ../retrieval-lab-data/rerank
sha256sum hybrid.run > hybrid.sha256
bin/rerank -model cross-encoder/ms-marco-MiniLM-L6-v2 -assets ../retrieval-lab-data/rerank -ort $ort -data mydata -sums hybrid.sha256 -first hybrid.run@20 -scores minilm.scores -out .
bin/eval -data mydata -run hybrid.minilm-k20.run
bin/gate -qrels mydata/qrels/test.tsv -baseline hybrid.run -candidate hybrid.minilm-k20.run
```

These write the TREC runs of BM25, `bm25.run`; of exact search with BGE-base-en-v1.5, `bge.run`; of their fusion by RRF, `hybrid.run`; and of MiniLM reranking the hybrid's top 20, `hybrid.minilm-k20.run`. `bin/bm25` uses `mydata-index` again if it is there, and exits with 1 when `corpus.jsonl` has changed since the index was built: delete `mydata-index` and run the command again. The two downloads, BGE-base with ONNX Runtime and MiniLM, take 0.6 GB in `../retrieval-lab-data`. ONNX Runtime's official builds send telemetry to Microsoft by default, which these commands and `bin/serve` turn off with `ORT_DISABLE_TELEMETRY=1` unless you have set that variable yourself. `bin/eval` prints each query's nDCG@10 and Recall@100 and their means as `trec_eval -c` prints them, and the gate compares the reranked run with the hybrid.
