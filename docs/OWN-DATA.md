# Your own data

## Gate a change on your own queries

The gate needs no corpus, only the judged queries and a run of each system on them, as TREC files or [as JSON](#convert-a-json-or-csv-file). TREC qrels hold a line of query ID, 0, document ID and grade for each judged document. Every grade above 0 counts as relevant, so write 0 for a useless document, also on a scale from 1 to 5. A TREC run, which many engines and tools write, holds a line of query ID, Q0, document ID, rank, score and tag for each document retrieved. With `gate` [installed](GATE.md#install):

```bash
gate -qrels qrels.txt -baseline serving.run -candidate candidate.run -out report.json
```

**Save the first 100 documents of each query, in both runs.** With more in one run than in the other, documents with equal scores can change places at the cut, and the verdict with them. When you record a run anew with more documents, such changes can bring documents that nobody has judged into its first 10. Judge these first.

The gate prints its verdict, pass, fail or cannot tell, with the reason, and writes the details to `report.json`. [GATE.md](GATE.md) has its [rules](GATE.md#rules), its [errors](GATE.md#exit-status-and-errors) with what to do about each, and how to read [the summary](GATE.md#the-summary).

## Convert a JSON or CSV file

The gate and `bin/eval` read JSON as it is: a run `{"q1": {"d1": 0.9}}` with a score for each document, and qrels `{"q1": {"d1": 1}}` with a grade. An ID may hold spaces there. `"q2": {}` in a run says that the search was run on q2 and found nothing. The scores alone order the documents, since a JSON object has no order that the gate could check: give the documents of a reranked list minus their place as the score.

**The answer of Elasticsearch or OpenSearch to an `_msearch`** is a run for the gate too, saved whole, with `"size": 100` in each search. It names no query, so save the queries with it, `{"q1": "text of the query"}` in the order sent. In Python that is `json.dump({"queries": queries, **answer}, f)`, and with [jq](https://jqlang.org) `jq -c --slurpfile q queries.json '{queries: $q[0]} + .' answer.json`.

**Do this in the script that sends the searches,** never to an answer that was saved before. If the list of queries has changed since, answers go to other queries, and a worse candidate can pass. With the queries in it, the gate stops at a serving run that lacks a judged query or has another text for one. Record the run again then.

The gate stops at a search that failed, timed out or lost a shard or a cluster, and names its query. The engine [sends the part that it found](https://www.elastic.co/guide/en/elasticsearch/reference/8.18/search-search.html) without an error, and with such a serving run a worse candidate can pass. Only `timed_out`, `_shards` and `_clusters` in the answer show it, so save it without a `filter_path`. The gate stops at an answer without the first two. `_clusters` is there only for a search over several clusters, so the gate cannot tell that it was left out. With `"allow_partial_search_results": false` in the header line of each search, the engine sends an error in place of a part.

This Python turns a CSV run and CSV qrels into TREC files, with the names of their columns in place of `query_id`, `doc_id`, `rank`, `score` and `relevance`:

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

The line of the document `none` says that a query found nothing. Write 0 for the rank of a run that has none; the scores of each query then have to fall in the order of its results. A higher score must mean a better document: for distances, and for nothing else, write the negated distance.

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
