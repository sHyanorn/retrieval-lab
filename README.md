# retrieval-lab

[![CI](https://github.com/sHyanorn/retrieval-lab/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/sHyanorn/retrieval-lab/actions/workflows/ci.yml?query=branch%3Amain)

Hybrid search in Go, measured against published numbers, and a release gate: a command that compares two runs of any search engine on your own judged queries and says whether the new one may replace the old.

- **The gate lets improvements through.** In 180 pairs of this repository's own runs, the second is significantly better on the mean. The gate fails 1 of them, and a rule that lets no query lose 0.5 or more of its nDCG@10 fails 109.
- **Reranking with gte raises quality and is slow on CPUs.** Over the hybrid's top 20 it gains on six of seven datasets. On NQ its nDCG@10 is 0.1123 above the hybrid's and 0.0540 above that of BGE-base alone, for 6.8 seconds a query on one thread.
- **The same HNSW setting costs some embedding models more than others.** Averaged over seven datasets, eight models lose 0.0040 to 0.0193 of nDCG@10. On the six datasets where each index can be set to find 95% of the exact top 10, they then lose 0.0101 to 0.0120, and the test separates no pair of models.
- **The numbers match published ones.** On six datasets, BM25 equals Pyserini's nDCG@10 to four decimals, dense search is within 0.0006 and fusion within 0.005.

## Check a release for regressions

`gate` compares the run of a candidate release with the run serving now, query by query. It exits with 0 when the candidate passes, 2 when it fails and 1 on an error.

```bash
go install github.com/sHyanorn/retrieval-lab/cmd/gate@latest
gate -qrels qrels.txt -baseline serving.run -candidate candidate.run -out report.json
```

Runs and qrels are TREC files; [docs/OWN-DATA.md](docs/OWN-DATA.md) makes them from JSON or CSV. Without Go 1.27.3 or later, take a [binary](docs/GATE.md#install). The rules below need gate-v0.2.0 or later; gate-v0.1.0 fails a candidate on a single query that loses 0.5 or more.

The candidate fails when:

- the queries that lose 0.5 or more of their nDCG@10 significantly outnumber those that gain as much (sign test, p at most 0.025);
- the 95% interval of the change in the mean lies below 0;
- its run lacks a query that scored 0.5 or more in the serving run;
- a query you list with `-must` loses every relevant document from its top 10.

This candidate improves 17 of 40 queries, and the interval of the change in its mean includes 0. It fails because eight queries drop by 0.5 or more and only one gains as much:

```text
gate: 40 queries, nDCG@10 0.7875 to 0.7062, change -0.0813 [-0.1944, +0.0318]; 17 better, 15 equal, 8 worse, 8 worse by at least 0.5, 1 better by at least 0.5
gate: unjudged share of the top 10: baseline 0.1000, candidate 0.1075
gate: on judged documents only: nDCG@10 0.7875 to 0.7062, change -0.0813 [-0.1944, +0.0318]
gate: sign test of the 8 queries worse by at least 0.5 against the 1 better by as much: p 0.0195, at most 0.025
gate: worst queries: q1 1.0000 to 0.0000, q2 1.0000 to 0.0000, q3 1.0000 to 0.0000, q4 1.0000 to 0.4307, q5 1.0000 to 0.4307
gate: fail: searches that got much worse: 8, against 1 that got much better; each lost or gained at least 0.5 on nDCG@10's scale from 0 to 1 (sign test, p 0.0195, at most 0.025)
```

- **Few judged queries:** five large drops against no gain pass the sign test, and six fail. Where no loss is acceptable, give `-max-drops 0` or list the queries in a `-must` file.
- **Unjudged documents** count as not relevant, so a new engine can fail for finding what nobody has judged. When the candidate's unjudged share is well above the baseline's, judge its new documents before you trust the verdict.
- **A rebuilt approximate index** moves queries by itself. Pass the runs of three rebuilds of the serving index with other seeds as further `-baseline` flags, and the gate [allows for that movement](docs/GATE.md#rebuilds-of-an-approximate-index).

The 180 pairs above are among 426: every ordered pair of two of this repository's own systems on one dataset, first stages included ([all counts](docs/GATE.md#rules)). [docs/GATE.md](docs/GATE.md) has every flag, error and report key.

## Results

Every table, interval and protocol is in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

| Component | Checked against | nDCG@10 |
|---|---|---|
| Evaluation | trec_eval v10.0 | equal query by query |
| BM25 | Pyserini, 6 datasets | equal to four decimals |
| BM25 on title and text as two fields | Pyserini, 7 datasets | within 0.0001 |
| Dense, BGE-base, exact search | Pyserini, 6 datasets | within 0.0006 |
| Fusion of BM25 and BGE-base | Pyserini, 6 datasets | within 0.005 |
| HNSW from ef 200 up | exact search, 6 datasets | within 0.0037 |
| MiniLM reranking two-field BM25's top 100 | BEIR, 7 datasets, ArguAna with each query's own document kept | within 0.0005 |

nDCG@10 scores a query's first ten results from 0 to 1. ef is the number of candidates an HNSW search keeps: a higher ef is slower and finds more of the exact result.

### Does the hybrid with a reranker pay?

On NQ, with the dollars for 8 loaded vCPUs of a Runpod cpu3g pod:

| Pipeline | nDCG@10 | Added seconds per query, one thread | Added USD per 1,000 queries |
|---|---|---|---|
| BGE-base alone, exact search | 0.5412 | – | – |
| Hybrid: BM25 and BGE-base, fused by RRF | 0.4829 | – | – |
| Hybrid, top 20 reranked by MiniLM | 0.5752 | 0.726 | 0.0150 |
| Hybrid, top 20 reranked by gte | 0.5952 | 6.807 | 0.1426 |

- On NQ, the hybrid without a reranker scores below BGE-base alone. On the six other datasets it loses to it on three, FiQA, ArguAna and SCIDOCS, and gains on none.
- gte over the hybrid's top 20 gains over BGE-base alone on five of seven datasets and loses on SCIDOCS.
- MiniLM over the hybrid's top 100 gains over the hybrid on NQ alone and loses on five datasets.

A gain or loss counts where its 95% interval lies wholly on one side of 0. The models are bge-base-en-v1.5, ms-marco-MiniLM-L6-v2 and gte-reranker-modernbert-base.

### What does serving cost?

The hybrid without a reranker, from the query text, on NQ's 2.7 million documents and 8 vCPUs of an AMD EPYC 9654:

| Query encoder | nDCG@10, exact search | Loss as served | Queries/s with p99 within 100 ms | USD per million queries |
|---|---|---|---|---|
| all-MiniLM-L6-v2 | 0.4486 | 0.0010 | 117.7 | 0.7551 |
| BGE-base | 0.4829 | -0.0003 | 92.9 | 0.9569 |
| Arctic-embed-m | 0.4927 | 0.0113, above the 0.005 allowed | 82.6 | 1.0760 |
| mxbai-embed-large | 0.4919 | 0.0023 | none | – |

The settings were chosen on one half of the queries, and the loss against the model's exact search is measured on the other half. Its 95% interval reaches about 0.008 to 0.010 to each side, wider than the 0.005 allowed. mxbai's p99 is 101.7 ms on one thread in process, before any load.

This is one round on one pod: the spread across pods and CPU models is not measured, no other engine was run beside it, and the dollars assume full load all the time.

### Does an embedding model survive HNSW?

A [pre-registered](docs/PREREGISTRATION.md) [study](docs/STUDY.md) of eight models on seven datasets measured the loss, exact search's nDCG@10 minus HNSW's:

- **Supported:** at equal search parameters, ef 40, the loss depends on the model. The test separates 19 of the 28 pairs.
- **Supported:** with each graph at the smallest ef that finds 0.95 of the exact top 10, the loss does not depend on the model, to within 0.005. On the six datasets where every model can be matched, the test separates no pair, and the 90% interval of the spread between the models ends at 0.0047.
- **Supported:** at that setting, HNSW keeps the exact-search order of the models. Of 21 ordered pairs, none is reversed and one is left unordered.
- **Not supported:** at that setting, the build of the graph moves nDCG@10 by less than 0.005. It moves it by 0.005 or more in 15 of 49 pairs of a model and a dataset, by up to 0.0203.
- **Not supported:** at ef 100, fusion with BM25 removes at least half of the loss. It removes 0.24 of it, with a 95% interval of 0.16 to 0.33.

## How it works

```mermaid
flowchart LR
    data[("BEIR corpus<br>and queries")]
    bm25["BM25, flat and multifield<br>Bleve index, Lucene scoring"]
    enc["BGE-base-en-v1.5<br>on ONNX Runtime"]
    exact["exact search"]
    hnsw["HNSW search<br>vecindex"]
    fuse["fusion<br>RRF, min-max"]
    rerank["cross-encoder reranking<br>MiniLM, gte on ONNX Runtime"]
    eval["nDCG@10, Recall@100<br>trec_eval rules"]
    data --> bm25 --> fuse
    data --> enc --> exact --> fuse
    enc --> hnsw
    bm25 & fuse --> rerank
    bm25 & exact & hnsw & fuse & rerank --> eval
```

BM25 uses Bleve's analysis and inverted index with Lucene's scoring, ported to Go. The encoders and rerankers run on ONNX Runtime, and HNSW is the module [vecindex](https://github.com/sHyanorn/vecindex). [docs/SPEC.md](docs/SPEC.md) is the specification and [docs/DECISIONS.md](docs/DECISIONS.md) has the reasons.

## Run it

Needs Go 1.27.3, git, make, curl, unzip and a C compiler. This downloads SciFact, ranks it with BM25 and scores the run:

```bash
make data DATASETS=scifact &&
make build &&
bin/bm25 -data ../retrieval-lab-data/scifact -index ../retrieval-lab-data/scifact-index -run ../retrieval-lab-data/scifact.run &&
bin/eval -data ../retrieval-lab-data/scifact -run ../retrieval-lab-data/scifact.run
```

The last two lines are the means, Recall@100 0.9253 and nDCG@10 0.6789.

`make reproduce` rebuilds the BM25 results of all six datasets, about 2.1 GB, and fails if a run's SHA-256, a comparison with trec_eval or a table differs from the committed one. CI runs it on every push. [docs/RERUN.md](docs/RERUN.md) has the dense, HNSW, fusion, reranking and study steps, and [docs/OWN-DATA.md](docs/OWN-DATA.md#run-the-pipeline-on-your-own-corpus) runs the pipeline on your own corpus.

## Limits

- BEIR's judgements are sparse, and a document nobody judged counts as not relevant.
- Neither reranker fits a p99 of 100 ms on NQ on a CPU. Reranking is timed on NQ only, on one pod, and reads pairs cut to 512 tokens.
- The study covers one HNSW implementation, corpora of up to 2.7 million documents, English text and these eight models. It reports no latency: equal ef means equal search parameters, not equal cost.
- The dense steps run on Linux x86-64 only, and their exact values and the rerankers' logits depend on the CPU.
- The BM25 run checksums hold on amd64; other architectures are not checked.
