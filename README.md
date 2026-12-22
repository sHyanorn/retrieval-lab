# retrieval-lab

[![CI](https://github.com/sHyanorn/retrieval-lab/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/sHyanorn/retrieval-lab/actions/workflows/ci.yml?query=branch%3Amain)

Hybrid retrieval in Go: BM25, dense vectors with exact and HNSW search, their fusion and cross-encoder reranking, evaluated on six BEIR datasets and NQ.

- **Reranking the hybrid's top 20, gte gains nDCG@10 on six of seven datasets, up to +0.1123 on NQ, for 697 to 2,030 model GFLOP a query.** A gain counts where its 95% interval lies above 0. MiniLM over the hybrid's top 100 gains on NQ alone and loses on five; over BM25 multifield's top 100 it gains on five, up to +0.2048 on NQ.
- **On CPUs, MiniLM reranks NQ's hybrid top 20 for 0.0150 USD per 1,000 queries with 8 vCPUs loaded and in 0.726 s a query on one thread; gte at the same depth adds 0.0200 nDCG@10 over MiniLM for 9.5 times the dollars per query with 8 threads busy and 9.4 times the time on one thread.**
- **BM25 equals Pyserini's published numbers.** nDCG@10 and Recall@100 match Pyserini's BM25 flat results to all four published decimals on all six datasets, and CI reproduces the six run files byte for byte on every push.
- **Dense search within 0.0006, fusion within 0.005** of Pyserini's nDCG@10 on all six datasets, with BGE-base-en-v1.5 and exact search.
- **At equal ef, HNSW's nDCG@10 loss differs by model; at recall 0.95, the test separates no pair.** In a pre-registered study of eight embedding models on seven BEIR datasets, the loss at ef 40, averaged over the datasets, runs from 0.0040 to 0.0193 by model. At the setting that finds 0.95 of the exact top 10, averaged over six of the seven datasets, it runs from 0.0101 to 0.0120.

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

## Check a release for regressions

`cmd/gate` compares the run of a candidate release with the run serving now, query by query, on a team's own judged queries, and exits with 0 when the candidate passes, 2 when it fails and 1 on an error.

```bash
gate -qrels qrels.txt -baseline serving.run -candidate candidate.run -must navigational.txt -out report.json
```

The candidate fails when ([D066](docs/DECISIONS.md) and [D082](docs/DECISIONS.md) have the flags and their defaults):

- a `-must` query loses every relevant document from its top 10;
- the queries that lose 0.5 or more of their nDCG@10 significantly outnumber those that gain 0.5 or more, by a one-sided exact sign test with p at most 0.025; or, with `-max-drops N`, more than N queries lose 0.5 or more;
- without `-max-drops`, its run lacks a query whose nDCG@10 was 0.5 or more in the serving run, as a run cut short does;
- the upper end of the paired t 95% interval of its change in the mean is below `-min-change`, 0 by default, or, with more than one `-baseline`, below the most negative change in the mean from one of them to another if that is lower.

The default is less strict than that of gate-v0.1.0, which failed a candidate on a single query that loses 0.5 or more: `-max-drops 0` gives that rule. On NQ, gte over the hybrid's top 20 raises the mean nDCG@10 by 0.1123, with 83 queries that lose 0.5 or more against 480 that gain as much, and passes by default. The sign test needs six such losses to fail a candidate, so five against no gain pass it and are left to the rule on the mean: with few judged queries, or where no loss is acceptable, give `-max-drops` or `-must`.

It is an error when:

- the qrels judge no document relevant;
- a file is in UTF-16, or compressed with bzip2, xz or zstd: each file is UTF-8 text, or that text compressed with gzip, as a `.gz` file holds it;
- a run or qrels file is JSON or CSV: [docs/OWN-DATA.md](docs/OWN-DATA.md#convert-a-json-or-csv-file) has a short conversion;
- a line after a file's first starts with a UTF-8 byte order mark, as where two files that each start with one are joined;
- a run shares no query ID with the qrels;
- a run's top 10 holds no document the qrels judge for any query;
- a run's score rises with the rank in most queries, as a distance does: write the negated distance as its score;
- every line of most of a run's queries has the same score and the order is in the rank column alone: the gate, like trec_eval, orders a run by score, so write a score that falls with the rank, such as the negated rank;
- the serving run lacks a query of the qrels with a relevant document that the candidate's run holds, since a run cut short would score the queries it lacks 0 and hide what the candidate loses: for a query the engine finds nothing for, write a line of a document the qrels do not judge, such as `q7 Q0 none 1 0 none`.

The two runs are TREC run files from any engine and the qrels a TREC qrels file, or a BEIR dataset's `qrels/test.tsv` as it is, three columns under a header, which the gate reads as TREC qrels with iteration 0.

`-groups` reads lines of query ID, tab and group name, and `-must` one query ID per line for queries whose top 10 must keep a relevant document. The JSON report holds the mean nDCG@10 of both runs, the change with its paired t 95% interval, the numbers of queries better, equal and worse, those better and worse by 0.5 or more, the sign test's p-value, the same per group but for the p-value, and the worst regressions.

Each release tagged `gate-v*` on the [Releases](https://github.com/sHyanorn/retrieval-lab/releases) page holds the gate for Linux x86-64 (`gate-linux-amd64`), Linux on 64-bit Arm (`gate-linux-arm64`), macOS on Apple silicon (`gate-darwin-arm64`) and Windows x86-64 (`gate-windows-amd64.exe`), with their SHA-256 in `SHA256SUMS`; `gate-v0.1.0` holds the three without Linux on Arm. The binaries need nothing else installed. Rename the file to `gate`, or `gate.exe` on Windows, and on Linux and macOS make it executable with `chmod +x gate`. On macOS a binary downloaded in a browser is quarantined, and `xattr -d com.apple.quarantine gate` clears it once. With Go 1.27.3 or later, `go install github.com/sHyanorn/retrieval-lab/cmd/gate@latest` builds it from source.

A rebuild moves no query when both runs search the same build of the index, or a deterministic one such as exact search, so any large drop between such runs is the change's own. When the candidate's run comes from a new build of an approximate index, the rebuild alone moves queries: pass the serving run and the runs of three rebuilds of the serving index with other seeds, each after a `-baseline` of its own and the serving run first, as in `-baseline serving.run -baseline rebuild-1.run -baseline rebuild-2.run -baseline rebuild-3.run`. The gate then allows as many large drops as the most it counts from one of these runs to another, whatever the sign test gives but for queries the candidate's run lacks, or `-max-drops` if that is given and more, and an upper end of the interval as low as the most negative change in the mean from one of these runs to another, or `-min-change` if that is lower; the report names the pair of each. On NQ, BM25 fused by RRF with BGE-base on HNSW at ef 100 has 13 to 33 queries drop by 0.5 or more between two builds that differ only in their seed, and its mean nDCG@10 changes by at most 0.0040 (12 ordered pairs; 5 to 48 drops over all eight models).

The gate prints a summary to stderr. With six queries, five of them in two groups, and one `-must` query, where the candidate lacks one query, loses the `-must` query's relevant document and drops 0.5 or more on three queries, those two among them, it prints with `-max-drops 0`:

```text
gate: 6 queries, nDCG@10 0.8333 to 0.5218, change -0.3115 [-1.0000, +0.4744]; 1 better, 1 equal, 4 worse, 3 worse by at least 0.5, 1 better by at least 0.5
gate: unjudged share of the top 10: baseline 0.1667, candidate 0.5278
gate: on judged documents only: nDCG@10 0.8333 to 0.8333, change +0.0000 [-0.6637, +0.6637]
gate: group nav: 2 queries, nDCG@10 1.0000 to 0.2500, change -0.7500 [-1.0000, +1.0000]; 0 better, 0 equal, 2 worse, 2 worse by at least 0.5, 0 better by at least 0.5
gate: group tail: 3 queries, nDCG@10 1.0000 to 0.5436, change -0.4564 [-1.0000, +0.7998]; 0 better, 1 equal, 2 worse, 1 worse by at least 0.5, 0 better by at least 0.5
gate: 1 queries missing from the candidate run, scored 0
gate: worst queries: q2 1.0000 to 0.0000, q5 1.0000 to 0.0000, q1 1.0000 to 0.5000, q4 1.0000 to 0.6309
gate: fail: 1 -must queries lost every relevant document from the top 10
gate: fail: 3 queries worse by at least 0.5, more than -max-drops 0
```

The first line always gives the numbers of large drops and large gains. Without `-max-drops`, a fourth line gives the sign test, here `gate: sign test of the 3 queries worse by at least 0.5 against the 1 better by as much: p 0.312, above 0.025`, and the last line is gone.

A document the qrels do not judge counts as not relevant, so a new engine that ranks documents nobody has judged can fail for them alone: the summary's second line gives the share of each run's top k that the qrels do not judge, and a candidate's share well above the baseline's asks for judging its new documents before the verdict is trusted. The third line gives the change with the documents the qrels do not judge left out of both runs, as `trec_eval -J` scores them, which shows what those documents cost the candidate and leaves the verdict as it is. The line of the worst queries names the five that lose the most, the largest drop first, with their nDCG@10 in the two runs; a `-worst` below 5 shortens it.

The JSON report holds these keys:

| Key | Value |
|---|---|
| `k`, `drop`, `max_drops`, `min_change` | the values of `-k`, `-drop`, `-max-drops` and `-min-change`; `max_drops` is −1 when `-max-drops` is not given |
| `drop_rule`, `sign_test_p` | the rule that judged the large drops, `sign-test` or, with `-max-drops`, `max-drops`; and under either the p-value of the one-sided exact sign test of `worse_by_drop` against `better_by_drop` |
| `rebuild_floor` | with more than one `-baseline` only: the most queries worse by at least `-drop` from one baseline run to another, `worse_by_drop`, from the run `from` to the run `to`, and the most negative change in the mean, `change`, from `change_from` to `change_to` |
| `queries` | the number of queries of the qrels |
| `baseline`, `candidate` | the mean nDCG@k of the first baseline run and of the candidate run |
| `change`, `interval` | the candidate's mean minus the baseline's, and its paired t 95% interval within [−1, 1], the range of a change in nDCG@k and the interval of a single query |
| `better`, `equal`, `worse`, `worse_by_drop`, `better_by_drop` | the numbers of queries whose nDCG@k is higher, the same and lower in the candidate at four decimals, lower by at least `-drop`, and higher by at least `-drop` |
| `unjudged` | 1 − Judged@k as ir-measures computes it, for the first baseline run, `baseline`, and the candidate run, `candidate`: over the queries of the qrels, the mean share of the documents a run lists in a query's top k that the qrels do not list, a query the run lacks counting as wholly unjudged; tied scores are ranked as trec_eval ranks them, by document ID descending, where ir-measures ranks them ascending |
| `judged_only` | the mean nDCG@k of the first baseline run, `baseline`, and of the candidate run, `candidate`, their `change` and its paired t 95% `interval`, with the documents the qrels do not judge, or judge below 0, left out of each run before it is ranked, as `trec_eval -J` and ir-measures' `judged_only` score them; no fail rule reads them |
| `groups` | for each group of `-groups`, in name order, its `name` and the keys from `queries` to `better_by_drop` over its queries |
| `worst` | up to `-worst` queries worse in the candidate, the largest drop first, each with its `qid`, `baseline`, `candidate` and `change` |
| `missing_from_baseline`, `missing_from_candidate` | the IDs of the queries of the qrels that each run lacks, which score 0 |
| `must_lost` | the IDs of the `-must` queries whose top k lost every relevant document |
| `failures` | a sentence for each rule the candidate fails, as the summary prints it |
| `pass` | true when the candidate passes |

## Results

[docs/BENCHMARKS.md](docs/BENCHMARKS.md) has every table and bootstrap interval.

| Component | Accepted against | Result |
|---|---|---|
| Evaluation harness | trec_eval v10.0 | nDCG@10 and Recall@100 with the rules of `trec_eval -c`, equal query by query |
| BM25 | Pyserini's BM25 flat numbers | nDCG@10 and Recall@100 equal to the four decimals published on all six datasets; the six run files reproduce byte for byte from their committed SHA-256 |
| Bleve's own BM25 | a reference only, compared with Pyserini's BM25 flat numbers | nDCG@10 differs by −0.243 to +0.148 |
| Dense, BGE-base-en-v1.5, exact search | Pyserini's numbers | nDCG@10 within 0.0006 on all six datasets, and within 0.0004 on all but TREC-COVID; every document vector of NFCorpus, SciFact and ArguAna has a cosine of at least 0.99997 to Pyserini's own |
| HNSW over the same vectors | exact search, no pass threshold | from ef 200 up, on average at least 0.99 of a query's exact top 10 on every dataset and nDCG@10 within 0.0037 of exact search; at ef 800, on average at least 0.996 of the exact top 100 |
| Fusion of BM25 and BGE, by RRF and by the sum of min-max normalised scores | Pyserini's BEIR fusion page | nDCG@10 within 0.005 on all six datasets ([D015](docs/DECISIONS.md)) |
| BM25 multifield, title and text as two fields | Pyserini's BM25 multifield numbers | nDCG@10 within 0.0001 and Recall@100 equal to four decimals on the six datasets and NQ |
| ms-marco-MiniLM-L6-v2 reranking BM25 multifield's top 100 | BEIR's BM25+CE | nDCG@10 within 0.0005 on the six datasets and NQ; on ArguAna the first stage keeps each query's own document ([D041](docs/DECISIONS.md)); with the standard first stage, ArguAna gives 0.4172 against BEIR's 0.311 |
| Reranking the hybrid, RRF of BM25 and BGE-base | the hybrid, no pass threshold | gte-reranker-modernbert-base, top 20: nDCG@10 gain with its 95% interval above 0 on six of seven datasets, up to +0.1123 on NQ, for 697 to 2,030 GFLOP a query; MiniLM, top 100: above 0 on NQ alone (+0.0974), below 0 on five, for 358 to 1,096 GFLOP |

### Serving

Round R1 served NQ on 8 vCPUs of a Runpod cpu3g pod with an AMD EPYC 9654, in EU-RO-1: each model's hybrid retrieval from the query text, and BGE-base's dense search with the query vector given, each within 0.005 of its exact pipeline's nDCG@10 on half A of the queries. Capacity is the highest arrival rate whose three runs keep p99 within 100 ms from the text, 10 ms with the vector given. A name gives the query encoder, the code, ef and, in the hybrid, the depths fused: float32-int8-ef250-d10-b100 encodes the query in float32, searches int8 codes at ef 250, rescores the candidates in float32 and fuses the dense top 10 with BM25's top 100. The figures come from `results/s4/R1/results/`: capacities from `drive/r1/round.json`, p99 from the runs under `drive/r1/`, mxbai's p99 in process and the nDCG@10 and losses from `sel/`, prices from `price.json`; [docs/BENCHMARKS.md](docs/BENCHMARKS.md) has every configuration.

| Configuration | Exact pipeline's nDCG@10 on all test queries; the configuration's loss on half B | Capacity on 8 vCPUs, queries/s | Per vCPU | p99 at the lower common rate | USD per million queries at cpu3g's price |
|---|---|---|---|---|---|
| MiniLM end to end, float32-int8-ef250-d10-b100 | 0.4486; 0.0010 | 117.7 | 14.7 | 64.03 ms at 41/s | 0.7551 |
| BGE-base end to end, int8-binary-ef54-d10-b100 | 0.4829; -0.0003 | 92.9 | 11.6 | 69.39 ms at 41/s | 0.9569 |
| Arctic end to end, int8-binary-ef49-d10-b100 | 0.4927; 0.0113, above 0.005 | 82.6 | 10.3 | 67.17 ms at 41/s | 1.0760 |
| mxbai end to end, int8-binary-ef21-d10-b100 | 0.4919; 0.0023 | none: p99 in process 101.7 ms | – | 130.59 ms at 41/s | – |
| BGE-base dense, float32-float32-ef400 | 0.5412; 0.0049 | 1,146.6 | 143.3 | 5.26 ms at 573/s | – |

BGE-base's dense configuration missed 10 ms in one of its three runs at 917 queries/s, 0.8 times its capacity (p99 10.42 ms).

This is one round on one pod, so the spread across pods and CPU models is not measured, and R2, the comparison with Lucene, faiss and Qdrant, was not run ([D066](docs/DECISIONS.md)). The dollars assume the server runs at its capacity all the time.

### Study

A pre-registered study compared eight embedding models on seven BEIR datasets, searching four HNSW graphs per model and dataset. A model's loss is its nDCG@10 under exact search minus that under HNSW, and a difference below 0.005 counts as negligible.

| | Result | Verdict |
|---|---|---|
| H1: at equal search parameters, ef 40 | the loss depends on the model: averaged over the datasets it runs from 0.0040 to 0.0193, and the registered test separates 19 of the 28 pairs of models, 8 of them by more than 0.005 | supported |
| H2: each graph at the smallest ef that finds 0.95 of the exact top 10 | it does not: on the six datasets where every model can be matched to that recall within 0.01, the test separates no pair and the 90% interval of the spread between models ends at 0.0047, while each model loses 0.0101 to 0.0120 | supported |
| H3: at that setting, on the same six datasets | HNSW keeps the exact-search order: of the 21 pairs that exact search orders, none is reversed and one is left unordered | supported |
| H4: at the recall-0.95 setting | the build alone moves a model's nDCG@10 on a dataset by 0.005 or more in 15 of 49 cases, by up to 0.0203 across four builds | not supported |
| H5: fusing with BM25 by RRF at ef 100 | removes 0.24 of the loss, with a 95% interval of 0.16 to 0.33, short of the half that H5 required | not supported |

The readings, with every table, are in [docs/STUDY.md](docs/STUDY.md). The registration is [docs/PREREGISTRATION.md](docs/PREREGISTRATION.md), with [docs/PREREGISTRATION-AMENDMENTS.md](docs/PREREGISTRATION-AMENDMENTS.md).

## How it works

The evaluation harness computes nDCG@10 and Recall@100. BM25 uses Bleve for analysis and the inverted index, and Lucene's BM25 scoring, ported to Go. Dense retrieval encodes with BGE-base-en-v1.5 on ONNX Runtime and searches exactly. Approximate search uses recserve's HNSW graph from the module [vecindex](https://github.com/sHyanorn/vecindex) v0.4.0 ([D047](docs/DECISIONS.md)); a rerun of the study keeps the copy at 9195dc3 ([D024](docs/DECISIONS.md)). Fusion follows Pyserini. The anchors are the numbers on Pyserini's BEIR reproducibility page, its BEIR fusion page for fusion and BEIR's Table 2 for reranking. The cross-encoders run on ONNX Runtime after tokenizers in Go; M1 to M5 are done.

`docs/STUDY.md` is written by `go run ./cmd/study tables` from the files in `study/results/` alone. The release [study-files](https://github.com/sHyanorn/retrieval-lab/releases/tag/study-files) holds files of the study's network volume that the repository keeps only as checksums: the per-query files of 28,088 HNSW runs and 640 fused runs, and the run files of the exact and BM25 runs. The specification is [docs/SPEC.md](docs/SPEC.md); decisions are in [docs/DECISIONS.md](docs/DECISIONS.md) and progress in [docs/TASKS.md](docs/TASKS.md).

## Run it

Needs Go 1.27, git, make, curl, unzip and a C compiler (for trec_eval). Data, indexes and run files go to `DATA` (default `../retrieval-lab-data`, about 2.1 GB), outside the repository.

```bash
make reproduce
```

This downloads the six BEIR datasets and checks them against `scripts/data.sha256`, builds two indexes per dataset, writes the BM25 run files, flat and multifield, and checks each against its SHA-256 in `results/` and its per-query metrics against trec_eval v10.0 built from source. It then regenerates the tables in `docs/BENCHMARKS.md` and fails if anything differs from the committed files. CI runs it on every push; it takes a few minutes on four cores.

One dataset, SciFact here, takes four commands: download it, build the commands, index and rank with BM25, and score the run.

```bash
make data DATASETS=scifact &&
make build &&
bin/bm25 -data ../retrieval-lab-data/scifact -index ../retrieval-lab-data/scifact-index -run ../retrieval-lab-data/scifact.run &&
bin/eval -data ../retrieval-lab-data/scifact -run ../retrieval-lab-data/scifact.run
```

`bin/eval` prints each query's nDCG@10 and Recall@100, then their means, 0.6789 and 0.9253. `bin/bm25` builds the index if it is not there and uses it again if it is. When `corpus.jsonl` has changed since, or the build was interrupted, it exits with 1, leaves an earlier run file as it was and is not followed by `bin/eval`; delete the index directory and run the commands again.

`make dense-assets`, then `make embed dense dense-table`, encode the corpora and write and check the dense runs. `make ann ann-table` and `make fuse fusion-table` do the same for HNSW and fusion. [docs/RERUN.md](docs/RERUN.md) has every step, the study's encoder and its collection of per-query files.

[docs/OWN-DATA.md](docs/OWN-DATA.md) gates a change on your own queries and runs the pipeline on your own corpus.

## Limits

- The run checksums hold on amd64; other architectures are not checked.
- The exact dense values and the rerankers' logits depend on the CPU ([D012](docs/DECISIONS.md), [D043](docs/DECISIONS.md)). The dense steps download and load ONNX Runtime's linux-x64 build only.
- Reranking is timed on NQ's hybrid only, on one cpu3g pod (M9, [D069](docs/DECISIONS.md)); elsewhere its cost is counted in tokens and model FLOPs. Pairs are cut to 512 tokens, below gte's 8,192.
- Pyserini's own run files were not compared line by line. The comparison covers the published metrics, the query sets and qrels, and the index statistics, whose token counts differ from Anserini's by up to 0.08%.
- The reference rankings with Bleve's own BM25 are not deterministic across index builds ([D008](docs/DECISIONS.md)).
- The study covers one HNSW implementation, corpora of up to 2.7 million documents, English text and these eight models.
- It does not report latency: equal ef means equal search parameters, not equal cost.
- The spread of four builds understates that of all builds.
- The vectors are not archived, so a rerun encodes again and its graphs and runs differ in detail.
- BEIR's judgements are sparse, and a document nobody judged counts as not relevant.
