# retrieval-lab Specification

## 1. Summary

A hybrid retrieval system in Go: BM25, dense vectors, fusion and cross-encoder reranking (M5; M9 measures its time and dollars per query). BM25, BM25 multifield, exact dense retrieval and fusion are each accepted against a published number that a third party can reproduce with public commands and data; approximate search is measured against exact search, and reranking is accepted against BEIR's BM25+CE and measured over the hybrid with intervals over queries. A pre-registered study built on the system follows as a second stage and is out of scope here. A third stage measures what it costs to serve the system (§7).

## 2. Data, anchors and measures

- Datasets: the BEIR test splits of the six datasets with fewer than 200,000 documents: SciFact, NFCorpus, ArguAna, SCIDOCS, FiQA-2018, TREC-COVID (D002).
- Anchors: the Pyserini BEIR reproducibility page, https://castorini.github.io/pyserini/2cr/beir.html. It prints three decimals; its source, `pyserini/2cr/beir.yaml`, holds four, and those are the anchors (D004).
- Measures: nDCG@10, the headline, and Recall@100, both as `trec_eval -c` computes them (D003).

## 3. Components of the first stage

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

| Component | Built on | Accepted against |
|---|---|---|
| Evaluation: TREC run files, nDCG@10, Recall@100 | Go standard library | trec_eval v10.0, query by query |
| BM25 | Bleve for analysis and the inverted index; Lucene's BM25 scoring, ported (D005) | Pyserini BM25 flat |
| Dense retrieval, exact search | ONNX Runtime, a small embedding model | Pyserini BGE-base-en-v1.5 |
| Approximate search (HNSW) | | exact search on the same vectors |
| Fusion: RRF and convex combination | run files | Pyserini's BEIR fusion page |
| BM25 multifield | as BM25, with title and text as two fields | Pyserini BM25 multifield |
| Cross-encoder reranking | ONNX Runtime | BEIR's BM25+CE; intervals over queries |

Out of scope: a new inverted-index engine or vector database, filtered vector search benchmarks, anything that needs a GPU.

## 4. Completion criteria

### BM25

Fixed before any BM25 result existed.

1. On each of the six datasets, |nDCG@10 of this project − nDCG@10 of Pyserini BM25 flat| ≤ 0.005.
2. A dataset outside the tolerance is not tuned toward the anchor. Its cause is found and recorded: tokenization, stopwords, stemming, how title and text are joined, document length encoding, the order of tied scores, or the corpus copy.
3. `cmd/eval` prints the same text as `trec_eval -c -q -m ndcg_cut.10 -m recall.100` for every run file in the table.
4. A command generates the alignment table from the run files; each run file is identified by its SHA-256; the small datasets rerun in CI with one command.

Differences in Recall@100 are reported and not gated. Differences up to 0.0005 in nDCG@10 are marked as agreeing to the three printed decimals.

### Dense retrieval (BGE-base-en-v1.5)

Committed in 3e29172, together with the first BGE results.

1. On each dataset that is run, |nDCG@10 of this project − nDCG@10 of Pyserini's `bge-base-en-v1.5.lucene-flat`| ≤ 0.005, with the faiss condition listed beside it (D009).
2. The encoder reproduces the two reference query vectors of Anserini's tests to within 1e-4 per component, the tolerance of those tests.
3. The document vectors are compared one by one with those in Pyserini's prebuilt indexes of SciFact, NFCorpus and ArguAna, and the distribution of the cosines is reported.
4. A dataset whose encoding would take more than three hours on the four-core machine is encoded in the background, resumably (D013).
5. `cmd/eval` agrees with trec_eval on every run file, as for BM25.

### Approximate search (HNSW)

Fixed before any HNSW result existed. This milestone measures the error of approximate search; it has no pass threshold.

1. The graph is recserve's HNSW, copied unchanged (D014), built over the same document vectors as the exact runs with recserve's default settings: M = 16, efConstruction = 200, level seed 1, one inserting goroutine, which builds the same graph every time (`internal/shard/set.go`, line 31, at recserve commit c802a68). Every dataset uses these settings.
2. The queries and their vectors are those of the exact run. Each is searched at ef = 10, 20, 40, 80, 120, 200, 400 and 800, the default list of recserve's `cmd/annbench` (line 61 at c802a68): 10 results for ef below 100 and 100 from ef 120 up, as the graph searches layer 0 with max(ef, k). The query's own document is not returned, as the exact run leaves it out. The documents returned are scored and ordered as exact search scores them (D011), so an approximate run differs from the exact run only in which documents it holds.
3. A command computes from the run files, per dataset and ef: recall@10, the share of the exact run's top 10 that the approximate run's top 10 holds, averaged over queries; recall@100 likewise, from ef 120 up; and nDCG@10 of the approximate run minus that of the exact run.
4. Search time per query on one goroutine, exact and for each ef, is measured while no other job runs on the machine and reported without conclusions.
5. `cmd/eval` agrees with trec_eval on every approximate run file.

### Fusion

Fixed before any fusion result existed.

1. Each dataset's BM25 flat run and BGE run are fused as Pyserini's `pyserini.fusion` fuses them (D015): reciprocal rank fusion with k = 60, and the sum of each run's scores after min-max normalisation per query, which is the convex combination with weight 0.5 up to a factor of 2. Both take the top 1000 of each run and keep the top 1000. These are the anchor's settings; nothing is tuned on any split.
2. Anchor: the RRF and Normalize nDCG@10 of Pyserini's BEIR fusion page (`docs/experiments-beir-fusion.md` at commit d1b77315499a601c1bf9c2d88a2baa72019244ee), with those of Anserini's page (commit 6390709ad7a637ec974b69d8a8556e9607652edc) beside them. |nDCG@10 of this project − anchor| ≤ 0.005, as for BM25; a dataset outside it is not tuned toward the anchor, and its cause is recorded.
3. For each fused run, the difference in nDCG@10 from each of its two inputs, with a 95% interval from a paired bootstrap over the queries: 10,000 samples of the queries with replacement, seed fixed, the 2.5th and 97.5th percentiles of the mean per-query difference.
4. `cmd/eval` agrees with trec_eval on every fused run.

### BM25 multifield

Fixed before any multifield result existed. It runs on the six datasets and NQ (§7); D042 gives the reasons.

1. Each document is indexed as two fields, its title and its text, each analysed as BM25 flat analyses its one field (D006). A query is analysed the same way and scored against each field with Lucene's BM25 as D005 ports it, k1 = 0.9 and b = 0.4, from that field's own statistics, computed as D005 computes them for BM25 flat's one field. A document's score is the sum of its two field scores, each with weight 1.0, as Pyserini's `--fields contents=1.0 title=1.0` scores the index `beir-v1.0.0-<dataset>.multifield`, in which `contents` holds the text alone. A document whose text is empty once Java's `String.trim()` has removed every character up to U+0020 from both ends is not indexed at all, title included, as Anserini's `DefaultLuceneDocumentGenerator` skips it (D042); a document with an empty title has no tokens in the title field and does not count among the title field's documents. Ranking, the tie adjustment, the removal of the query's own document and the run file of 1000 hits are D007's.
2. Anchor: the nDCG@10 of the condition `bm25-multifield` in `pyserini/2cr/beir.yaml` at commit d1b77315499a601c1bf9c2d88a2baa72019244ee (`results/anchors-multifield.tsv`). A dataset passes when |nDCG@10 of this project − anchor| ≤ 0.005. A dataset outside the tolerance fails and is reported so; it is not tuned toward the anchor, and its cause is found and recorded.
3. Differences in Recall@100 are reported and not gated. Differences up to 0.0005 in nDCG@10 are marked as agreeing to the three printed decimals.
4. `cmd/eval` agrees with trec_eval on every multifield run, as `scripts/check-eval.sh` compares them (BENCHMARKS.md, Evaluation).
5. The run files of the six datasets are identified by their SHA-256 in a committed file and rerun in CI with one command; NQ's is checked against its SHA-256 by a command outside CI. BM25 flat's run files stay as they are: those of the six equal `results/bm25-flat.sha256` and NQ's equals the BM25 run in `results/step5/runs.sha256`.
6. Tests: scores of two fields worked by hand, which an implementation that scores only the title or only the text fails; and a document whose text is empty, which must not be indexed.

### Reranking

Fixed before any reranked result existed; the reference files of item 3 already held the logits of 20 queries per dataset, from which no measure was computed. It runs on the six datasets and NQ; D041 to D044 give the reasons, and BENCHMARKS.md, Reranking protocol, the details.

1. Rerankers: cross-encoder/ms-marco-MiniLM-L6-v2 ("MiniLM") at revision 233902d25c440f23af6f7d6e94d2946bac0bee0a, which D041 takes to be the reranker of BEIR's BM25+CE, and Alibaba-NLP/gte-reranker-modernbert-base ("gte") at revision f7481e6055501a30fb19d090657df9ec1f79ab2c. Each runs as its revision's `onnx/model.onnx`, in float32, on ONNX Runtime with one thread per call (D043).
2. Pair: the query text as the dataset gives it, not stripped, and the document's title, a space and its text, with whitespace stripped from both ends of that string, as BEIR's `beir/reranking/rerank.py` at commit ef83d29307061c65d04b035b4f4e7c18bd8374af builds it. A pair is tokenized as sentence-transformers 6.3.0's CrossEncoder tokenizes it with the model's `tokenizer.json`: query and document are encoded alone, cut by `longest_first` to 512 tokens counting the special tokens of the model's pair template, then joined by that template. The score is the model's output, the logit, with no activation.
3. Agreement with sentence-transformers: on every pair of the reference files that `encode/rerankref.py` writes (BENCHMARKS.md, Reranking protocol, Reference), the token IDs, and MiniLM's token types, equal the reference's. On the edge pairs the sequences are compared; on the pairs of the datasets, whose files hold the tokens only as their number and SHA-256, tokens are equal when the number and the SHA-256 of the same serialisation (BENCHMARKS.md, Reranking protocol, Reference) are. On every pair the reference scores (each edge pair; on the datasets, each query's first 20 documents for MiniLM and first 5 for gte) |logit − reference's logit| ≤ 1e-3; the reference's logits come from the PyTorch weights at the same revision (MiniLM's `pytorch_model.bin`, dated 2021-04-15, and gte's `model.safetensors`). Each deliberate break of the tokens that the Reference section lists changes the tokens of at least one pair, and each break of the scores (query and document swapped, 256 tokens, a sigmoid on the logit) moves at least one logit by more than 1e-3.
4. First stages, each run file checked against its committed SHA-256 before any pair of it is scored (D041):
   - BM25 multifield, as above, and on ArguAna its keep-self run (item 5);
   - the hybrid: RRF with k = 60 of BM25 flat and exact search with BGE-base-en-v1.5 over the top 1000 of each, keeping 1000, as `cmd/fuse` fuses them with its defaults (D015). Its inputs are the BM25 flat runs of `results/bm25-flat.sha256` and, for NQ, the BM25 run in `results/step5/runs.sha256`, and the exact BGE-base runs that step 5 of the study (docs/PREREGISTRATION.md, Section 11) wrote for all seven datasets, in `results/step5/runs.sha256`.
5. Candidates: a query's candidates at depth k are the first k documents of a first-stage run as §5 ranks them, score descending and ties by document ID descending, so that a reranked run at depth k holds the documents whose Recall@k trec_eval reports for the first stage, and reranking changes only their order. MiniLM reranks the top 100 of both first stages; gte reranks the top 20 of the hybrid. MiniLM's runs at k = 10, 20 and 50 over the hybrid use the scores of its top 100. On ArguAna, MiniLM also reranks the top 100 of a BM25 multifield run that keeps each query's own document ("keep-self").
6. A reranked run holds a query's k candidates ordered by logit, descending, ties by document ID descending as §5 orders them; the score column holds the logit so that it reads back to the same float32 value. Each pair of a query and a document is scored once per reranker, however many first stages and depths hold it, and its logit and token count are kept in a score file.
7. Reproduction of BEIR: Table 2 of BEIR (Thakur et al., arXiv:2104.08663v4) gives BM25 and BM25+CE to three decimals (`results/anchors-rerank.tsv`). The gate uses BEIR's own BM25 column, which on ArguAna differs from Pyserini's anchor (0.315 against 0.4142). For each BM25 multifield run, the standard ones and ArguAna's keep-self, whose nDCG@10 is within 0.005 of BEIR's BM25 on its dataset, MiniLM over its top 100 passes when |its nDCG@10 − BEIR's BM25+CE| ≤ 0.005, and fails otherwise; a run that fails is reported so, is not tuned toward the anchor, and has its cause found and recorded. MiniLM's run over a first stage outside 0.005 of BEIR's BM25 is reported beside the anchor without the tolerance.
8. Gains, for each dataset, in nDCG@10 with the 95% interval of the paired bootstrap of Fusion, item 3 (`eval.PairedInterval`, 10,000 samples, a PCG generator seeded with 1 and 2): MiniLM over BM25 multifield at k = 100 minus BM25 multifield; MiniLM over the hybrid at k = 20 and 100, and gte over the hybrid at k = 20, each minus the hybrid and minus exact BGE-base; gte at k = 20 minus MiniLM at k = 20. MiniLM over the hybrid at k = 10 and 50 is reported without intervals. Each first stage's Recall@k stands beside its reranked runs at the depths it is reranked to: the hybrid's at k = 10, 20, 50 and 100, BM25 multifield's and ArguAna's keep-self run's at k = 100.
9. Expected before any result: (a) MiniLM over the hybrid at k = 100 gains over the hybrid on NQ; (b) it loses on ArguAna; (c) gte at k = 20 gains more over the hybrid than MiniLM at k = 20 on NQ, so that gte at 20 minus MiniLM at 20 is positive. A prediction is confirmed when the interval of item 8 lies wholly on its side of 0, contradicted when it lies wholly on the other side, and unresolved when it holds 0. Every outcome is reported, and nothing is changed because of it.
10. Cost per query, for each reranked run: its tokens, the sum over its k candidates of each pair's tokens after truncation, special tokens included, as mean, p50 and p99 over the queries, p by nearest rank; and its GFLOP, the sum over its k candidates of the model's FLOPs as BENCHMARKS.md, Reranking protocol, Cost, counts them, as mean over the queries. Seconds per query are measured in round M9 (§7, question 5), not here.
11. Tests: a fake scorer with a known order and exact ties orders a run as item 6 says, and the same order with ties by document ID ascending fails; MiniLM's run at k = 20 from its scores of the top 100 equals a fresh rerank of the top 20 byte for byte; a score file resumed after a stop equals one written without a stop; an input whose SHA-256 differs is refused before any pair is scored.
12. `cmd/eval` agrees with trec_eval on every reranked run, as `scripts/check-eval.sh` compares them.
13. A command writes the tables from committed files of per-query measures and token counts, which hold IDs and numbers only; the SHA-256 of every first-stage run and score file is recorded. Logits differ in their last bits from one CPU to another, as D012 says of vectors, so CI checks reranking by tolerance: on TREC-COVID's reference pairs, MiniLM's tokens equal by their number and SHA-256 and its logits within 1e-3, and MiniLM over TREC-COVID's BM25 multifield top 100 within 0.005 of the committed nDCG@10; for gte, its tokens on TREC-COVID's reference pairs only, by their number and SHA-256.

## 5. Evaluation rules

- Every query in the qrels counts; a query without results scores 0. Queries absent from the qrels are ignored.
- The gain of a document is its grade; a negative grade means unjudged. The ideal ranking holds every document with a positive grade.
- Results are ordered by score descending, ties by document ID descending, whatever the rank column says.

## 6. Testing

- Every metric and every run-file function has known-answer tests; expected values are worked by hand and confirmed with trec_eval.
- Each tested property has a test that a deliberately broken implementation fails.
- CI runs lint, the tests with the race detector, and the reproduction of the small datasets.

## 7. Serving

The third stage measures what it costs to serve the hybrid retrieval of §3 at the quality of each model's exact pipeline: latency, throughput, memory and dollars, beside Lucene, faiss and Qdrant on the same machine. The protocol is BENCHMARKS.md, Serving protocol, committed before any serving result; D021 to D028 give the reasons.

### Data and models

- Costs are measured on NQ: 2,681,468 documents and 3,452 test queries (BEIR's test split, checked against Pyserini's copy in BENCHMARKS.md, Data check). The six datasets of §2 check correctness, in CI and in development.
- Four of the study's eight models, at the revisions of docs/PREREGISTRATION.md, Section 5: all-MiniLM-L6-v2 (384 dimensions), bge-base-en-v1.5 (768), snowflake-arctic-embed-m-v1.5 (768) and mxbai-embed-large-v1 (1024). BGE-base and Arctic have the same dimension and encoder size, but on NQ they need ef 70.0 and 162.5, averaged over the study's four builds, to find 0.95 of the exact top 10 (`study/results/select.tsv`); MiniLM and mxbai add a smaller and a larger encoder and dimension.
- NQ's document and query vectors are encoded once on a GPU, as the study encoded them (D025). §3 leaves out anything that needs a GPU; this encoding is the one exception, and serving runs on CPUs.

### Questions

1. Where the cost lies: the time per query on one thread of each stage (encoding, BM25, HNSW, fusion) in each model's end-to-end configuration of equal quality.
2. BM25 query evaluation: the time per query on one thread, for the top 1000 and the top 100, of the array accumulator, of MaxScore and of Lucene 10.5, and for the top 1000 of the evaluation at commit 9195dc3, all three of this system writing the same run files. The evaluation at 9195dc3 scores every matching document and sorts them all before it keeps the top k, so k changes only how many it keeps. Bleve's and Lucene's postings differ, so the comparison with Lucene is of engine and algorithm together.
3. The dense index at equal quality, with the query vector given: for each model and each code (float32; int8 and binary, with the candidates rescored in float32), the configuration of equal quality selected by D021, with its time per query on one thread, its capacity under load, its memory and its build time; beside it faiss, Lucene and Qdrant on BGE-base's vectors.
4. Serving from the query text: for each model, the highest arrival rate per vCPU at which p99 latency stays within 100 ms; p50, p99 and p99.9 at fixed rates; memory; dollars per million queries. With the query vector given, BGE-base's hybrid configuration is served beside Qdrant's hybrid retrieval over the same dense vectors and BM25 as sparse vectors.
5. Reranking (M9): the time and dollars per query of a cross-encoder over the hybrid top k, at the rerankers and depths of §4, on one thread alone and on 8 vCPUs loaded, in round M9 (BENCHMARKS.md, Reranking served; D069). The nDCG@10 it gains, with paired bootstrap intervals, and its tokens and model FLOPs per query are measured in §4 (Reranking). It changes the quality served, so it stays out of the tables of equal quality.

Expected before any serving result: for every model but MiniLM, the float32 encoder's mean time per query is at least ten times that of the HNSW search in the model's end-to-end configuration.

### Equal quality (D021)

- A model's reference is its exact pipeline on the same queries: BM25 flat (§4), exact dense search (D011) over the query vectors of the model's float32 serving encoder, and RRF with k = 60 over the top 1000 of each, keeping 1000 (D015). A dense configuration is held to the exact dense run and a hybrid one to the exact hybrid run. A BM25 evaluation must write the same run file byte for byte.
- A configuration's loss is the reference's mean nDCG@10 minus its own, its own averaged per query over three builds with level seeds 1, 2 and 3. It has equal quality when the loss is at most δ = 0.005. The build served is build 1; its own loss is reported too.
- The test queries are sorted by the SHA-256 of their IDs; the first 1,726 are half A and the other 1,726 half B. For each model and tier, and in the dense tier for each code, every combination of the other settings contributes its smallest ef whose loss on A is at most δ, and the one with the lowest mean time per query on one thread over A's queries, as D045 times it, is selected. On B its loss is reported with the 95% interval of a paired bootstrap over the queries: 10,000 samples with replacement, seed fixed, the 2.5th and 97.5th percentiles of the mean per-query difference. A configuration whose loss on B exceeds δ is reported as selected on A and not of equal quality on B. Costs use all 3,452 queries.
- The tiers: dense, with the query vector given, returning the top 10; hybrid, with the query vector given (BGE-base, beside Qdrant); end to end, hybrid from the query text. Where the query vector is given, it is the float32 serving encoder's; the query encoder varies only end to end.
- The grid: ef from the study's 65 values (docs/PREREGISTRATION.md, Section 6), at least the dense depth; the dense depth fused, 10, 100 or 1000; the BM25 depth fused, 100 or 1000; the code, float32, int8 (one byte per dimension, its scale and offset from the dimension's minimum and maximum over the document vectors, values rounded to nearest) or binary (one bit per dimension, set where the component is positive), an int8 or binary search rescoring all its ef candidates in float32; the query encoder, float32 or int8. M = 16 and efConstruction = 200 throughout, the study's settings.
- Each model's exact nDCG@10 stands beside its costs: in R1's tables in a column, in R2's above the table.

### Components

| Component | Built on | Checked against |
|---|---|---|
| BM25 evaluation: MaxScore, and an array accumulator (D023) | Bleve's postings and `TermFieldReader.Advance` | the run files of §4 and NQ's BM25 run of the study, byte for byte |
| HNSW and vector kernels (D024) | a module of their own, from recserve at 35a47a2 | hashes of builds and searches taken at 35a47a2 |
| int8 and binary codes, rescored in float32 | the same graph as float32 | exact search |
| Query encoders of the four models, float32 and int8 (D025) | ONNX Runtime, one thread per query | float32: the GPU encoder's query vectors |
| `cmd/build`: BM25 index with each term's bound, graphs and codes, as files with their SHA-256 | Bleve, the HNSW module | |
| `cmd/serve`: one model, dataset and configuration per process (D022) | HTTP/1.1 and JSON on net/http | the in-process run, byte for byte |
| `cmd/load`: open-loop load (D026) | net/http | each response's top 10 against the in-process result |
| Comparators (D027) | Anserini 2.3.0 on Lucene 10.5.0, faiss 1.16.0, Qdrant | their exact search over the same vectors |

`POST /search` takes `{"query": text, "vector": [optional], "k": n, "mode": "hybrid" | "dense" | "bm25"}` and returns `{"hits": [{"id", "score"}], "stages_us": {"encode", "bm25", "dense", "fuse", "wait"}}`, `wait` being the time its searches waited for a slot; a request with a vector skips the encoder. A hybrid request one of whose branches fails, or still runs `-deadline` (2 s by default) after the other has its hits, is answered with the other branch's hits and `"degraded"`, which names that branch and its error. A request whose client has gone leaves the queue without running. `GET /healthz` reports readiness. Profiling listens on a separate port, off by default.

Out of scope: updating or deleting documents; gRPC; hnswlib; batching queries in the encoder; serving from several nodes.

### Completion criteria

Fixed before any serving result.

1. BM25: every run file of both evaluations equals that of §4 byte for byte on the six datasets, in CI, and NQ's equals the BM25 run in `results/step5/runs.sha256`. Property tests on random corpora compare the top k with a full ranking of every matching document, ties at rank k included, and a broken variant of each property fails them.
2. HNSW: the module's first version equals recserve's two packages at 35a47a2 but for the import path and the package comment; its tests assert the hashes of D024. The HNSW tables of M3 are compared as D024 sets.
3. Codes and kernels: each SIMD kernel equals its Go reference bit for bit. With ef equal to the number of documents, on a graph whose nodes are all reachable on layer 0, the int8 and binary searches return the exact top k.
4. Encoders: each model's float32 serving encoder gives NQ query vectors with a cosine of at least 0.9999 to the GPU encoder's (D012's threshold).
5. Serving: every NFCorpus test query sent over HTTP gives a run byte-identical to the in-process run; under load, the top 10 of every response equals the in-process one, with no mismatch.
6. Vectors: the SHA-256 of each model's NQ vectors are compared with the study's, `results/step4/attempt-3/vectors.sha256`, and the outcome recorded (D025).
7. Every serving table is written by a command from committed result files and checked as the tables of §4 are.
