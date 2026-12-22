# Benchmarks

This file gives the benchmark figures of the retrieval components and how they are produced; the study's are in `docs/STUDY.md`. BM25 equals Pyserini's BM25 flat nDCG@10 and Recall@100 to the published four decimals on all six datasets. Exact BGE-base-en-v1.5 search is within 0.0006 of Pyserini's flat condition in nDCG@10 on all six. From ef 200 on, HNSW holds on average at least 0.9912 of the exact top 10 on every dataset, with nDCG@10 within 0.0037 of exact search. Fusion by RRF and by normalised scores is within 0.005 of Pyserini's on all six. The BGE, HNSW and fusion runs come from one machine and depend in their last bits on its CPU, so they carry no checksums (Limits). `make reproduce` regenerates the BM25 tables and fails on any difference. BM25 multifield is within 0.0001 of Pyserini's nDCG@10 on the six datasets and NQ, and ms-marco-MiniLM-L6-v2 over its top 100 within 0.0005 of BEIR's BM25+CE on every first stage within 0.005 of BEIR's BM25. Over the hybrid's top 20, gte's gain in nDCG@10 has its 95% interval above 0 on six of the seven datasets; MiniLM's over the top 100 on NQ alone. Round R1 served NQ on 8 vCPUs of one Runpod cpu3g pod with an AMD EPYC 9654. From the query text, with p99 within 100 ms, MiniLM's end-to-end configuration serves 14.7 queries per second per vCPU, BGE-base's 11.6 and Arctic's 10.3, at 0.7551 to 1.0760 USD per million queries at cpu3g's price; mxbai's has no capacity, since its p99 on one thread in process is 101.7 ms. With the query vector given and p99 within 10 ms, the dense configurations of BGE-base, mxbai and MiniLM serve 143.3 to 693.5 queries per second per vCPU, and Arctic has none within δ on half A.

The BM25 and BGE protocols were committed together with their result tables; the HNSW, fusion, serving, BM25 multifield, reranking and served reranking protocols with empty tables, before their results. A change to a protocol after its results exist is recorded in DECISIONS.md with its reason.

## Inputs

### Anchors

The anchors are the values of `pyserini/2cr/beir.yaml` at commit d1b77315499a601c1bf9c2d88a2baa72019244ee, to four decimals, in `results/anchors.tsv`. Pyserini's BEIR reproducibility page (https://castorini.github.io/pyserini/2cr/beir.html), condition BM25 flat, prints them to three. The page produces each run with `python -m pyserini.search.lucene --index beir-v1.0.0-<dataset>.flat --topics beir-v1.0.0-<dataset>-test --output-format trec --hits 1000 --bm25 --remove-query` and scores it with `python -m pyserini.eval.trec_eval -c -m ndcg_cut.10` (and `-m recall.100`).

### Data check

Done once, against castorini/eval at commit 5a26fd8d1a9e8408ae9a2606e95852312f1e0062, the qrels and topics behind Pyserini's `beir-v1.0.0-<dataset>-test`:

- The test query IDs and texts are identical on all six datasets.
- The qrels are identical on five. On TREC-COVID the BEIR file holds two more lines, both with grade −1 (query 38, `9hbib8b3`; query 50, `svo94kuo`). trec_eval treats a negative grade as unjudged, so neither line changes nDCG@10 or Recall@100.

Quora and NQ (docs/PREREGISTRATION.md, Section 4), against the same commit, with `python3 -I scripts/datacheck.py DIR quora nq`, which downloads both zips with `scripts/data.sh`, checks Pyserini's files against `scripts/datacheck.sha256` and compares them:

| Dataset | Test queries | Qrels lines | Query IDs | Query texts | Qrels |
|---|---|---|---|---|---|
| Quora | 10,000 | 15,675 | identical | identical | identical |
| NQ | 3,452 | 4,201 | identical | identical | identical |

### Evaluation

`cmd/eval` scores a run file against the qrels as `trec_eval -c -q -m ndcg_cut.10 -m recall.100` does (SPEC §5). `scripts/check-eval.sh` compares the two outputs as text; every run file in the results passes it.

## BM25

### Results

#### BM25 flat against Pyserini

Δ is this project's value, to four decimals as trec_eval prints it, minus the anchor; the agreement column applies SPEC §4 to nDCG@10.

<!-- bm25-flat -->
| Dataset | nDCG@10 Pyserini | nDCG@10 here | Δ | R@100 Pyserini | R@100 here | Δ | nDCG@10 agreement |
|---|---|---|---|---|---|---|---|
| trec-covid | 0.5947 | 0.5947 | 0.0000 | 0.1091 | 0.1091 | 0.0000 | all four decimals |
| nfcorpus | 0.3218 | 0.3218 | 0.0000 | 0.2457 | 0.2457 | 0.0000 | all four decimals |
| fiqa | 0.2361 | 0.2361 | 0.0000 | 0.5395 | 0.5395 | 0.0000 | all four decimals |
| arguana | 0.3970 | 0.3970 | 0.0000 | 0.9324 | 0.9324 | 0.0000 | all four decimals |
| scidocs | 0.1490 | 0.1490 | 0.0000 | 0.3477 | 0.3477 | 0.0000 | all four decimals |
| scifact | 0.6789 | 0.6789 | 0.0000 | 0.9253 | 0.9253 | 0.0000 | all four decimals |
<!-- /bm25-flat -->

#### Index statistics against Anserini

Documents with at least one token, and tokens after analysis over the whole corpus (Lucene's `docCount` and `sumTotalTermFreq`).

<!-- index-stats -->
| Dataset | Non-empty documents, Anserini | here | Tokens, Anserini | here | Δ tokens |
|---|---|---|---|---|---|
| trec-covid | 171331 | 171331 | 20822821 | 20817659 | -5162 (-0.0248%) |
| nfcorpus | 3633 | 3633 | 637485 | 636966 | -519 (-0.0814%) |
| fiqa | 57600 | 57600 | 5288635 | 5288533 | -102 (-0.0019%) |
| arguana | 8673 | 8673 | 969528 | 969531 | +3 (+0.0003%) |
| scidocs | 25657 | 25657 | 3266767 | 3266070 | -697 (-0.0213%) |
| scifact | 5183 | 5183 | 838128 | 838096 | -32 (-0.0038%) |
<!-- /index-stats -->

#### Reference: Bleve's own BM25

Not this project's retrieval path (D008): Bleve's BM25 scorer with k1 = 0.9 and b = 0.4, on the same analysis, ties and self-hit removal, on two independent builds of each index. `make reference` writes this table.

<!-- bleve-bm25 -->
| Dataset | nDCG@10 Pyserini | Bleve BM25, build 1 | build 2 | Δ, larger |
|---|---|---|---|---|
| trec-covid | 0.5947 | 0.3513 | 0.3513 | -0.2434 |
| nfcorpus | 0.3218 | 0.3122 | 0.3122 | -0.0096 |
| fiqa | 0.2361 | 0.1906 | 0.1906 | -0.0455 |
| arguana | 0.3970 | 0.5448 | 0.5448 | +0.1478 |
| scidocs | 0.1490 | 0.1524 | 0.1524 | +0.0034 |
| scifact | 0.6789 | 0.6745 | 0.6745 | -0.0044 |
<!-- /bleve-bm25 -->

### Bleve's differences, one at a time

`cmd/variants` ranks on the index of `make bm25` with a copy of the scoring of `internal/bm25`, kept outside step 2's code (amendment 26), and switches on, alone or together, the differences of Bleve v2.6.3's BM25 that D005 lists (of item 5, the factor k1 in the numerator, `search/scorer/scorer_term.go:148-149`) and two more. `make variants`, after `make bm25` and `make reference`, first checks the no-switch run against `results/bm25-flat.sha256`, then writes `results/bleve-variants.md`: the table below, the run lines each switch changes, the run with every switch against both reference builds, and each scoring's statistics. V1 to V5 are D005's differences in its order (`sqrt-tf`, `avgdl`, `idf-twice`, `coord`, `k1`); V3's queryNorm is 1 / sqrt(Σ idf²). V6 and V7 are new; paths are Bleve v2.6.3's.

- V6 `exact-length`: the number of tokens in place of Lucene's one-byte norm. `bleve-length`: the length Bleve's scorer computes, 1/(norm · norm) (`scorer_term.go:146`), where the norm is 1/sqrt(length) rounded to float32 (zapx v17.2.5 `posting.go:894-896`); in float32 it differs from the number of tokens, for a length of 6 for instance.
- V7 `all-docs`: idf counts every document, not only those with a token (`search_term.go:96,157`); the two counts differ on TREC-COVID, FiQA and ArguAna.

The port makes one clause per distinct term, boosted by its count (D006), where Bleve makes one per query token; V3 and V4 count tokens, which gives the scores of one clause per token (`TestIDFTwiceAndCoordCountTokens`).

nDCG@10, with the difference from the port in parentheses:

<!-- variants-ndcg -->
| Run | trec-covid | nfcorpus | fiqa | arguana | scidocs | scifact |
|---|---|---|---|---|---|---|
| Lucene BM25Similarity, ported | 0.5947 | 0.3218 | 0.2361 | 0.3970 | 0.1490 | 0.6789 |
| V1 `sqrt-tf`: tf is sqrt(freq) | 0.5509 (-0.0438) | 0.3162 (-0.0056) | 0.2473 (+0.0112) | 0.4263 (+0.0293) | 0.1460 (-0.0030) | 0.6822 (+0.0033) |
| V2 `avgdl`: Bleve's average length | 0.3079 (-0.2868) | 0.3174 (-0.0044) | 0.1394 (-0.0967) | 0.4979 (+0.1009) | 0.1438 (-0.0052) | 0.6504 (-0.0285) |
| V3 `idf-twice`: idf · queryNorm again | 0.5328 (-0.0619) | 0.3143 (-0.0075) | 0.2344 (-0.0017) | 0.4283 (+0.0313) | 0.1436 (-0.0054) | 0.6703 (-0.0086) |
| V4 `coord`: coordination factor | 0.5184 (-0.0763) | 0.3082 (-0.0136) | 0.1876 (-0.0485) | 0.3255 (-0.0715) | 0.1272 (-0.0218) | 0.6471 (-0.0318) |
| V5 `k1`: numerator times k1 | 0.5947 (0.0000) | 0.3218 (0.0000) | 0.2361 (0.0000) | 0.3972 (+0.0002) | 0.1490 (0.0000) | 0.6789 (0.0000) |
| V6 `exact-length`: exact length | 0.5955 (+0.0008) | 0.3206 (-0.0012) | 0.2353 (-0.0008) | 0.4003 (+0.0033) | 0.1498 (+0.0008) | 0.6777 (-0.0012) |
| V6 `bleve-length`: Bleve's length | 0.5955 (+0.0008) | 0.3206 (-0.0012) | 0.2353 (-0.0008) | 0.4003 (+0.0033) | 0.1498 (+0.0008) | 0.6777 (-0.0012) |
| V7 `all-docs`: idf over all documents | 0.5947 (0.0000) | 0.3218 (0.0000) | 0.2361 (0.0000) | 0.3970 (0.0000) | 0.1490 (0.0000) | 0.6789 (0.0000) |
| All: V1 to V5, V6 Bleve's length, V7 | 0.3513 (-0.2434) | 0.3122 (-0.0096) | 0.1906 (-0.0455) | 0.5458 (+0.1488) | 0.1524 (+0.0034) | 0.6745 (-0.0044) |
| Bleve's BM25, build 1 | 0.3513 (-0.2434) | 0.3122 (-0.0096) | 0.1906 (-0.0455) | 0.5453 (+0.1483) | 0.1524 (+0.0034) | 0.6745 (-0.0044) |
| Bleve's BM25, build 2 | 0.3513 (-0.2434) | 0.3122 (-0.0096) | 0.1906 (-0.0455) | 0.5452 (+0.1482) | 0.1524 (+0.0034) | 0.6745 (-0.0044) |
<!-- /variants-ndcg -->

The effects do not add up: on TREC-COVID the seven alone (V6 with Bleve's length) sum to -0.4680, and together they come to -0.2434. V5 leaves the order unchanged in exact arithmetic; in float32 it moves 0 to 98 run lines per dataset and nDCG@10 by at most 0.0002.

With every switch on (All), nDCG@10 equals Bleve's to four decimals on five datasets; on ArguAna it is 0.5458, against 0.5453 and 0.5452 for the two Bleve builds behind this table (0.5448 for both builds of the reference table). The run files still differ on 47 (NFCorpus) to 8,635 (ArguAna) lines between All and a reference build, and on none do the two documents' scores, rounded to four decimals as in D007, differ by more than 0.0001 (counts in `results/bleve-variants.md`). The port computes in float32 and orders equal scores by document ID; Bleve sums in float64. Bleve's own ArguAna nDCG@10 varies between builds, from 0.5442 to 0.5453 over those recorded (D008, the reference table, the table above).

### Method

`cmd/bm25` indexes the title and text of each document as one field and ranks the test queries with Lucene's BM25 (k1 = 0.9, b = 0.4) computed from Bleve's postings, as D005 to D007 set out; D006 lists the differences that remain by construction, and Pyserini indexes its own repackaged copy of the corpora. `cmd/table` computes every figure above from the run files and index statistics, and `results/bm25-flat.sha256` holds each run file's SHA-256. The index statistics compare token counts with those of Anserini's `beir-v1.0.0-<dataset>.flat.yaml` configs at commit 6390709ad7a637ec974b69d8a8556e9607652edc.

## BGE-base-en-v1.5

### Results

#### BGE-base-en-v1.5 against Pyserini

Δ is this project's value, to four decimals, minus the flat anchor; the agreement column applies SPEC §4 to nDCG@10.

<!-- bge-flat -->
| Dataset | nDCG@10 Pyserini flat | Pyserini faiss | here | Δ to flat | R@100 Pyserini flat | here | Δ to flat | nDCG@10 agreement |
|---|---|---|---|---|---|---|---|---|
| trec-covid | 0.7815 | 0.7815 | 0.7809 | -0.0006 | 0.1406 | 0.1406 | 0.0000 | within 0.005 |
| nfcorpus | 0.3738 | 0.3735 | 0.3735 | -0.0003 | 0.3368 | 0.3367 | -0.0001 | three printed decimals |
| fiqa | 0.4065 | 0.4065 | 0.4062 | -0.0003 | 0.7415 | 0.7415 | 0.0000 | three printed decimals |
| arguana | 0.6375 | 0.6362 | 0.6375 | 0.0000 | 0.9929 | 0.9929 | 0.0000 | all four decimals |
| scidocs | 0.2172 | 0.2172 | 0.2172 | 0.0000 | 0.4959 | 0.4957 | -0.0002 | all four decimals |
| scifact | 0.7408 | 0.7408 | 0.7404 | -0.0004 | 0.9667 | 0.9667 | 0.0000 | three printed decimals |
<!-- /bge-flat -->

#### Document vectors against Pyserini's

For each document, the cosine between this project's vector and the one in Pyserini's prebuilt index `faiss-flat.beir-v1.0.0-<dataset>.bge-base-en-v1.5.20240107`. Quantiles are the cosine at rank ⌊q·n⌋ in ascending order.

<!-- bge-vectors -->
| Dataset | Documents | Min cosine | 0.1 % | 1 % | Median | Below 0.9999 | Below 0.99999 |
|---|---|---|---|---|---|---|---|
| nfcorpus | 3633 | 0.999996 | 0.999997 | 0.999998 | 0.9999995 | 0 | 0 |
| arguana | 8674 | 0.999978 | 0.999994 | 0.999996 | 0.9999987 | 0 | 1 |
| scifact | 5183 | 0.999997 | 0.999998 | 0.999998 | 0.9999995 | 0 | 0 |
<!-- /bge-vectors -->

### Encoding time

One machine: an Intel Xeon at 2.10 GHz, 4 vCPUs with AVX-512, 15 GB of memory; ONNX Runtime 1.31.1, four concurrent calls of one thread each (the default of `cmd/embed`). Tokens are counted with the tokenizer and capped at 512 per document, before the category C removal of D010.

| Dataset | Documents | Tokens | Seconds | Documents per second |
|---|---|---|---|---|
| nfcorpus | 3,633 | 1.26 million | 519 | 7.0 |
| scifact | 5,183 | 1.69 million | 663 | 7.8 |
| arguana | 8,674 | 1.78 million | 700 | 12.4 |
| scidocs | 25,657 | 5.79 million | 2,422 | 10.6 |
| fiqa | 57,638 | 9.62 million | 3,850 | 15.0 |
| trec-covid | 171,332 | about 40.4 million, from every tenth document | about 15,700, in three runs | 10.9 |

TREC-COVID was encoded in three runs, the second and third continuing from the partial file of the run before (D013). Its seconds are the sum of the three, including the documents in progress at each stop, which were encoded again, at most 1,000 each time.

Searching Pyserini's own NFCorpus document vectors with this project's query encoding and search gives nDCG@10 0.3736 and R@100 0.3368, against 0.3735 and 0.3367 with this project's vectors and 0.3738 and 0.3368 for the anchor.

### Method

`cmd/embed` encodes each corpus with BGE-base-en-v1.5 (D009, D010) in the layout of Pyserini's faiss flat indexes; `cmd/dense` encodes the test queries, searches exactly (D011) and writes the run; `cmd/table -dense` computes the two tables of Results. The anchors, in `results/anchors-bge.tsv`, are the `bge-base-en-v1.5.lucene-flat` condition of `pyserini/2cr/beir.yaml` at commit d1b77315499a601c1bf9c2d88a2baa72019244ee, with the `bge-base-en-v1.5.faiss` condition beside it.

## HNSW

### Results

#### HNSW against exact search

Recall@k is the share of the exact run's top k that the HNSW run's top k holds, both ranked as trec_eval ranks them, averaged over the queries.

Recall@10:

<!-- hnsw-recall10 -->
| Dataset | ef 10 | ef 20 | ef 40 | ef 80 | ef 120 | ef 200 | ef 400 | ef 800 |
|---|---|---|---|---|---|---|---|---|
| trec-covid | 0.7620 | 0.9020 | 0.9660 | 0.9880 | 0.9980 | 1.0000 | 1.0000 | 1.0000 |
| nfcorpus | 0.7731 | 0.8706 | 0.9322 | 0.9765 | 0.9864 | 0.9944 | 0.9988 | 1.0000 |
| fiqa | 0.7628 | 0.8616 | 0.9332 | 0.9711 | 0.9832 | 0.9912 | 0.9968 | 0.9988 |
| arguana | 0.9728 | 0.9904 | 0.9969 | 0.9986 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| scidocs | 0.8750 | 0.9456 | 0.9811 | 0.9937 | 0.9975 | 0.9989 | 0.9996 | 0.9998 |
| scifact | 0.8727 | 0.9457 | 0.9830 | 0.9967 | 0.9987 | 0.9993 | 1.0000 | 1.0000 |
<!-- /hnsw-recall10 -->

Recall@100:

<!-- hnsw-recall100 -->
| Dataset | ef 120 | ef 200 | ef 400 | ef 800 |
|---|---|---|---|---|
| trec-covid | 0.9584 | 0.9830 | 0.9954 | 0.9994 |
| nfcorpus | 0.9501 | 0.9820 | 0.9963 | 0.9992 |
| fiqa | 0.9215 | 0.9606 | 0.9868 | 0.9961 |
| arguana | 0.9892 | 0.9975 | 0.9997 | 0.9999 |
| scidocs | 0.9814 | 0.9944 | 0.9989 | 0.9998 |
| scifact | 0.9800 | 0.9947 | 0.9993 | 0.9999 |
<!-- /hnsw-recall100 -->

nDCG@10 of the exact run, and that of each HNSW run minus it:

<!-- hnsw-ndcg -->
| Dataset | exact | ef 10 | ef 20 | ef 40 | ef 80 | ef 120 | ef 200 | ef 400 | ef 800 |
|---|---|---|---|---|---|---|---|---|---|
| trec-covid | 0.7809 | -0.0394 | -0.0057 | +0.0033 | -0.0021 | -0.0015 | 0.0000 | 0.0000 | 0.0000 |
| nfcorpus | 0.3735 | -0.0294 | -0.0223 | -0.0145 | -0.0036 | -0.0035 | -0.0015 | -0.0002 | 0.0000 |
| fiqa | 0.4062 | -0.0412 | -0.0193 | -0.0102 | -0.0063 | -0.0062 | -0.0037 | -0.0022 | -0.0022 |
| arguana | 0.6375 | +0.0001 | -0.0001 | +0.0002 | +0.0002 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| scidocs | 0.2172 | -0.0094 | -0.0028 | -0.0016 | -0.0007 | -0.0002 | -0.0002 | -0.0002 | 0.0000 |
| scifact | 0.7404 | -0.0391 | -0.0068 | -0.0008 | -0.0013 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
<!-- /hnsw-ndcg -->

#### Search time

Mean milliseconds per query on one goroutine, and the graph build on one goroutine in seconds, on the machine of the encoding times, with no other job running.

<!-- hnsw-time -->
| Dataset | build, s | exact | ef 10 | ef 20 | ef 40 | ef 80 | ef 120 | ef 200 | ef 400 | ef 800 |
|---|---|---|---|---|---|---|---|---|---|---|
| trec-covid | 281 | 301.87 | 0.31 | 0.39 | 0.62 | 0.91 | 1.62 | 2.13 | 3.00 | 6.66 |
| nfcorpus | 1 | 2.94 | 0.09 | 0.12 | 0.18 | 0.31 | 0.49 | 0.50 | 0.76 | 0.95 |
| fiqa | 77 | 105.01 | 0.16 | 0.24 | 0.36 | 0.55 | 0.85 | 1.77 | 3.31 | 4.60 |
| arguana | 6 | 7.58 | 0.07 | 0.11 | 0.20 | 0.35 | 0.52 | 0.83 | 1.35 | 1.59 |
| scidocs | 19 | 45.38 | 0.10 | 0.13 | 0.20 | 0.35 | 0.53 | 0.80 | 1.31 | 2.08 |
| scifact | 3 | 5.08 | 0.09 | 0.14 | 0.24 | 0.33 | 0.55 | 0.68 | 1.07 | 1.36 |
<!-- /hnsw-time -->

### HNSW run protocol

`cmd/dense -ann` builds the graph and searches it as SPEC §4 (HNSW, items 1 and 2) sets out: recserve's graph (D014), 10 hits up to ef 80 and 100 from ef 120 up. `cmd/table -ann` computes the tables above from the run files; the times come from the JSON that `cmd/dense -ann` prints.

#### The study's anchor build against Lucene's HNSW

Added on 2026-11-14, after the study's readings in `docs/STUDY.md`. The anchor build of the registration (Section 6) is BGE-base-en-v1.5 on recserve's HNSW as copied in D014, with M 16, efConstruction 100 and seed 0 (corpus order, level seed 1), searched at ef 1000, on the eight datasets of Section 4 (amendment 24). `cmd/table -anchor-build` (amendment 32) computes its mean nDCG@10, and that of exact search, from the per-query files in `study/results/`. The first table sets them beside Pyserini 2.0.0's condition `bge-base-en-v1.5.lucene-hnsw` (ef 1000) on all eight datasets, from `results/anchors-hnsw.tsv`. Δ is the anchor build's value, to four decimals, minus Pyserini's; it includes the difference of exact search from Pyserini's flat condition as `beir.yaml` gives it at commit d1b77315499a601c1bf9c2d88a2baa72019244ee, not at Pyserini 2.0.0 (BGE-base-en-v1.5 against Pyserini, above, and -0.0001 on Quora and -0.0003 on NQ in `results/step5/check3.tsv`). The second table sets exact search beside Table 2 of Lin (ACL 2025 Industry Track; Lucene 9.9.1, M 16, efConstruction 100, efSearch 1000), also from `results/anchors-hnsw.tsv`, for the three datasets of at least 100k documents: the flat index's nDCG@10 and the mean loss of HNSW against it over five trials, with its minimum and maximum, to three decimals. Exact minus anchor build is the difference of the unrounded means: 0.000013 on Quora, where they round to 0.8875 and 0.8874.

<!-- anchor-build-pyserini -->
| Dataset | exact | anchor build | Pyserini 2.0.0 | Δ |
|---|---|---|---|---|
| scifact | 0.7404 | 0.7404 | 0.7408 | -0.0004 |
| nfcorpus | 0.3735 | 0.3735 | 0.3735 | 0.0000 |
| arguana | 0.6375 | 0.6375 | 0.6375 | 0.0000 |
| scidocs | 0.2172 | 0.2172 | 0.2172 | 0.0000 |
| fiqa | 0.4062 | 0.4036 | 0.4065 | -0.0029 |
| trec-covid | 0.7809 | 0.7809 | 0.7835 | -0.0026 |
| quora | 0.8875 | 0.8874 | 0.8876 | -0.0002 |
| nq | 0.5412 | 0.5395 | 0.5415 | -0.0020 |
<!-- /anchor-build-pyserini -->

<!-- anchor-build-lin -->
| Dataset | exact | Lin: flat | exact minus anchor build | Lin: flat minus HNSW, mean [min, max] |
|---|---|---|---|---|
| trec-covid | 0.7809 | 0.781 | 0.0000 | 0.000 [0.000, 0.000] |
| quora | 0.8875 | 0.889 | 0.0000 | 0.000 [0.000, 0.000] |
| nq | 0.5412 | 0.541 | +0.0017 | 0.002 [0.001, 0.003] |
<!-- /anchor-build-lin -->

## Fusion

### Results

#### Fusion against Pyserini

Δ is this project's value, to four decimals, minus Pyserini's; the agreement column applies SPEC §4 to each method. "BGE on the page" is the nDCG@10 of the BGE run the page fused, as the page gives it.

<!-- fusion -->
| Dataset | RRF Pyserini | Anserini | here | Δ | Normalize Pyserini | Anserini | here | Δ | BGE on the page | BGE here | agreement, RRF / Normalize |
|---|---|---|---|---|---|---|---|---|---|---|---|
| trec-covid | 0.8041 | 0.8041 | 0.8045 | +0.0004 | 0.7956 | 0.7956 | 0.7962 | +0.0006 | 0.7815 | 0.7809 | three printed decimals / within 0.005 |
| nfcorpus | 0.3725 | 0.3725 | 0.3724 | -0.0001 | 0.3789 | 0.3782 | 0.3792 | +0.0003 | 0.3735 | 0.3735 | three printed decimals / three printed decimals |
| fiqa | 0.3671 | 0.3671 | 0.3676 | +0.0005 | 0.3942 | 0.3942 | 0.3943 | +0.0001 | 0.4065 | 0.4062 | three printed decimals / three printed decimals |
| arguana | 0.5586 | 0.5626 | 0.5622 | +0.0036 | 0.5694 | 0.5738 | 0.5737 | +0.0043 | 0.6228 | 0.6375 | within 0.005 / within 0.005 |
| scidocs | 0.1948 | 0.1948 | 0.1950 | +0.0002 | 0.2019 | 0.2019 | 0.2019 | 0.0000 | 0.2172 | 0.2172 | three printed decimals / all four decimals |
| scifact | 0.7420 | 0.7420 | 0.7420 | 0.0000 | 0.7472 | 0.7472 | 0.7472 | 0.0000 | 0.7408 | 0.7404 | all four decimals / all four decimals |
<!-- /fusion -->

#### Fusion against its inputs

nDCG@10 of each fused run minus that of each of its inputs, with the 95% interval of a paired bootstrap over the queries (SPEC §4).

<!-- fusion-gain -->
| Dataset | BM25 | BGE | RRF − BM25 | RRF − BGE | Normalize − BM25 | Normalize − BGE |
|---|---|---|---|---|---|---|
| trec-covid | 0.5947 | 0.7809 | +0.2098 [+0.1610, +0.2597] | +0.0236 [-0.0236, +0.0721] | +0.2015 [+0.1525, +0.2527] | +0.0153 [-0.0296, +0.0606] |
| nfcorpus | 0.3218 | 0.3735 | +0.0506 [+0.0374, +0.0647] | -0.0012 [-0.0131, +0.0110] | +0.0575 [+0.0433, +0.0725] | +0.0057 [-0.0051, +0.0167] |
| fiqa | 0.2361 | 0.4062 | +0.1315 [+0.1155, +0.1475] | -0.0387 [-0.0560, -0.0211] | +0.1582 [+0.1407, +0.1760] | -0.0119 [-0.0267, +0.0027] |
| arguana | 0.3970 | 0.6375 | +0.1653 [+0.1536, +0.1769] | -0.0752 [-0.0902, -0.0608] | +0.1768 [+0.1648, +0.1890] | -0.0638 [-0.0773, -0.0507] |
| scidocs | 0.1490 | 0.2172 | +0.0460 [+0.0395, +0.0526] | -0.0222 [-0.0298, -0.0147] | +0.0529 [+0.0460, +0.0599] | -0.0153 [-0.0223, -0.0083] |
| scifact | 0.6789 | 0.7404 | +0.0631 [+0.0408, +0.0854] | +0.0016 [-0.0212, +0.0236] | +0.0683 [+0.0475, +0.0905] | +0.0068 [-0.0159, +0.0294] |
<!-- /fusion-gain -->

### Method

`cmd/fuse` fuses each dataset's BM25 flat run and BGE run as SPEC §4 (Fusion, item 1) sets out (D015): RRF with k = 60, and Normalize, the sum of the min-max normalised scores. `cmd/table -fusion` computes the tables above; the interval of the second is SPEC §4 (Fusion, item 3). The anchors, in `results/anchors-fusion.tsv`, are from `docs/experiments-beir-fusion.md` of Pyserini at commit d1b77315499a601c1bf9c2d88a2baa72019244ee and of Anserini at commit 6390709ad7a637ec974b69d8a8556e9607652edc.

## BM25 multifield

### Results

#### BM25 multifield against Pyserini

Δ is this project's value, to four decimals, minus Pyserini's; the agreement column applies SPEC §4 (BM25 multifield).

<!-- multifield -->
| Dataset | nDCG@10 Pyserini | here | Δ | Recall@100 Pyserini | here | Δ | agreement |
|---|---|---|---|---|---|---|---|
| trec-covid | 0.6559 | 0.6559 | 0.0000 | 0.1141 | 0.1141 | 0.0000 | all four decimals |
| nfcorpus | 0.3254 | 0.3255 | +0.0001 | 0.2500 | 0.2500 | 0.0000 | three printed decimals |
| fiqa | 0.2361 | 0.2361 | 0.0000 | 0.5395 | 0.5395 | 0.0000 | all four decimals |
| arguana | 0.4142 | 0.4142 | 0.0000 | 0.9431 | 0.9431 | 0.0000 | all four decimals |
| scidocs | 0.1581 | 0.1581 | 0.0000 | 0.3561 | 0.3561 | 0.0000 | all four decimals |
| scifact | 0.6647 | 0.6647 | 0.0000 | 0.9076 | 0.9076 | 0.0000 | all four decimals |
| nq | 0.3285 | 0.3285 | 0.0000 | 0.7597 | 0.7597 | 0.0000 | all four decimals |
<!-- /multifield -->

All seven datasets pass SPEC §4 (BM25 multifield, item 2): |nDCG@10 of this project − anchor| ≤ 0.005 on each, with Δ 0.0000 on six and +0.0001 on NFCorpus.

### Method

SPEC §4 (BM25 multifield) sets the criteria and D042 gives the reasons. The anchors, in `results/anchors-multifield.tsv`, are the nDCG@10 and Recall@100 of the condition `bm25-multifield` in `pyserini/2cr/beir.yaml` at commit d1b77315499a601c1bf9c2d88a2baa72019244ee. The page produces each run with `python -m pyserini.search.lucene --index beir-v1.0.0-<dataset>.multifield --topics beir-v1.0.0-<dataset>-test --output-format trec --hits 1000 --bm25 --remove-query --fields contents=1.0 title=1.0`. In that index, built from Anserini's `BeirMultifieldCollection`, the field `contents` holds a document's text and the field `title` its title. Anserini's `DefaultLuceneDocumentGenerator.createDocument` skips a document whose `contents` is empty after `trim()` (`src/main/java/io/anserini/index/generator/DefaultLuceneDocumentGenerator.java` at the same commit), so a document with a title and no text is not in the index: Anserini's index statistics (`src/main/resources/reproduce/from-document-collection/configs/beir-v1.0.0-<dataset>.multifield.yaml`) give 129,192 documents for TREC-COVID against 171,331 in the flat index, 25,313 for SCIDOCS against 25,657 and 2,680,961 for NQ against 2,681,468, and the same number for both on the other four datasets. For several fields, Anserini's `BagOfWordsQueryGenerator` builds one clause per field, each the field's own query of one clause per distinct term boosted by its count, and boosts it by the field's weight (`src/main/java/io/anserini/search/query/BagOfWordsQueryGenerator.java` at commit 6390709ad7a637ec974b69d8a8556e9607652edc).

## Reranking protocol

SPEC §4 (Reranking) sets the criteria; D041 to D044 give the reasons. This protocol and its empty tables were committed before any reranked or multifield result; the reference files below already held logits of 20 queries per dataset, from which no measure was computed.

### Models

| Model | Revision | Scored file | Bytes | SHA-256 | Reference weights | Bytes | SHA-256 |
|---|---|---|---|---|---|---|---|
| cross-encoder/ms-marco-MiniLM-L6-v2 | 233902d25c440f23af6f7d6e94d2946bac0bee0a | `onnx/model.onnx` | 91,011,230 | 5d3e70fd0c9ff14b9b5169a51e957b7a9c74897afd0a35ce4bd318150c1d4d4a | `pytorch_model.bin` | 90,903,017 | 3ae17b87eda3d184502a821fddff43d82feb7c206f665a851c491ec715b497ed |
| Alibaba-NLP/gte-reranker-modernbert-base | f7481e6055501a30fb19d090657df9ec1f79ab2c | `onnx/model.onnx` | 598,803,940 | c6d3226502addbcd4d2cf273802957ebf8a2a6bf94037dcb9b1d95bfc01e5d93 | `model.safetensors` | 598,436,708 | 13c533d902d6a48fa97375c6856c3e60854f9228ea760e3fc18ebde057e0cf31 |

The tokenizers are each revision's `tokenizer.json`: MiniLM's has 711,396 bytes and SHA-256 d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66, the same file as BGE-base-en-v1.5's in `scripts/dense.sha256`; gte's has 3,583,499 bytes and SHA-256 2aea6ff4701d063e7e029b6be695a1659f2caaa2ae4fb0e8b18285818271becd. When it loads a model, sentence-transformers also reads three small files of its revision; their sizes and SHA-256 as downloaded are below, and `encode/rerankref.py` checks the SHA-256 of the weights only:

| Model | File | Bytes | SHA-256 |
|---|---|---|---|
| MiniLM | `config.json` | 794 | 380e02c93f431831be65d99a4e7e5f67c133985bf2e77d9d4eba46847190bacc |
| MiniLM | `tokenizer_config.json` | 1,330 | a5c2e5a7b1a29a0702cd28c08a399b5ecc110c263009d17f7e3b415f25905fd8 |
| MiniLM | `special_tokens_map.json` | 132 | 3c3507f36dff57bce437223db3b3081d1e2b52ec3e56ee55438193ecb2c94dd6 |
| gte | `config.json` | 1,333 | c9316ff715158502dad782f35454eee18de984160618dc30afe7508feb46b7ce |
| gte | `tokenizer_config.json` | 21,031 | 626c86908d7c711f93b0feffd8657b782cc2727b391f9be190240e8cafb626d5 |
| gte | `special_tokens_map.json` | 694 | ea97ecdbcc73713039d8d64dbb05e3689495c96657fbd9a18f5bed381be81049 |

### Pairs

- MiniLM: BERT's WordPiece with `BertNormalizer`, which lowercases and, with `strip_accents` unset, strips accents as it lowercases. Each side has every character of Unicode category C removed but tab, newline and carriage return, as `BertNormalizer` removes them (D010), and is then encoded by go-huggingface v0.4.30. The pair is `[CLS] query [SEP] document [SEP]`, with token types 0 up to the first `[SEP]` and 1 after it. Inputs `input_ids`, `attention_mask` and `token_type_ids`.
- gte: NFC, then a byte-level BPE with GPT-2's split pattern and the file's 116 added tokens, encoded by `internal/rerank`'s own tokenizer (D043). The pair is `[CLS] query [SEP] document [SEP]`, without token types. Inputs `input_ids` and `attention_mask`.
- Truncation, as `longest_first` in tokenizers v0.23.3 (`tokenizers/src/utils/truncation.rs`): when the two sides together hold more than 509 tokens (512 less the three of the template), tokens are cut from their ends. If the shorter side holds at most 254 tokens it is kept and the longer is cut to 509 minus its length; otherwise the shorter is cut to 254 and the longer to 255, and of two sides of equal length the query is cut to 254.
- The attention mask is all ones; each pair is scored alone, without padding. The output is `logits`, one value per pair.

### Reference

`encode/rerankref.py` loads a model with sentence-transformers 6.3.0's `CrossEncoder` (transformers 5.22.2, torch 2.15.0 on the CPU, as `encode/requirements.txt` pins them) from its reference weights, after checking that file's SHA-256, with `max_length` 512 and the identity as activation, and writes for each pair the token IDs and, for MiniLM, the token types, as `CrossEncoder.preprocess` gives them, and for the pairs it scores the logit of `CrossEncoder.predict`. With `--hash`, or `--hash-file` applied to such a file, a pair of a dataset keeps instead of its tokens their number and the SHA-256, in hexadecimal, of their serialisation as ASCII text: the token IDs in decimal separated by single spaces and, for MiniLM, a newline and the token types in the same way (`token_hash`; `tokenHash` in the Go test). Token IDs would let the part of a document that fits beside the query be read back, exactly from gte's and lowercased without accents from MiniLM's, and the datasets' licences do not all allow it to be passed on. The committed files therefore hold no text of a dataset and no token of one:

- edge pairs, written by the script itself, in `internal/rerank/testdata/<model>.json`: ten pairs with format characters, texts of 600 words on either side or both, runs of whitespace with `\n\n`, `\r\n`, U+00A0 and U+3000, accents and NFC, CJK and emoji, `[SEP]`, `[CLS]` and `[MASK]` written as text, an empty query, contractions, numbers, `|||IP_ADDRESS|||` and a word of 121 characters; every pair scored;
- dataset pairs, in `results/rerank/reference/<model>.<dataset>.json.gz`, hashed by `--hash-file` from the full files, which gives what `--hash` gives, and compressed with `gzip -9 -n`; each pair holds the query ID, the document ID, its number of tokens, their SHA-256 and, if scored, its logit: on each of the six datasets, the 20 test queries that come first by the SHA-256 of their ID, each with the first 100 documents of its BM25 flat run in the run's order, or all of them where the run holds fewer. On NFCorpus one of the 20 has no document in the run and eight have fewer than 100, so its files hold 19 queries and 1,236 pairs; the other five hold 2,000 pairs each. NQ's 20 are added with the first stages. MiniLM scores each query's first 20 documents and gte its first 5, which kept each reference job under 6 CPU minutes at two threads.

The full tokens of the dataset pairs are kept only outside the repository; `encode/rerankref.py` without `--hash` writes them again. The test of `internal/rerank` requires every pair's tokens to equal the reference's, as sequences on the edge pairs and by number and SHA-256 on the dataset pairs, and every scored pair's logit to be within 1e-3 of it. Each break below must fail it on the edge pairs; the token breaks are also run on the dataset pairs whose datasets are present, and the two that change every pair, MiniLM's token types all 0 and the last `[SEP]` dropped, must fail every dataset pair through its hash:

- tokens: the document alone truncated to fit; MiniLM's token types all 0; the last `[SEP]` dropped; gte's text cleaned of category C as MiniLM's is; MiniLM's text left with it; gte encoded by go-huggingface v0.4.30's tokenizer;
- logits: query and document swapped; 256 tokens instead of 512; a sigmoid on the logit.

### First stages and candidates

- BM25 multifield: SPEC §4 (BM25 multifield); on ArguAna also the keep-self run, the same run with each query's own document kept.
- The hybrid: `cmd/fuse` with its defaults (D015) over the BM25 flat run and the exact BGE-base-en-v1.5 run of the study's step 5 (`runs/BAAI_bge-base-en-v1.5/<dataset>.run` in `results/step5/runs.sha256`), the RRF output kept. The BM25 flat runs are those `make bm25` writes and `make check` holds to `results/bm25-flat.sha256`, and for NQ step 5's BM25 run, which `make bm25-step5` holds to `results/step5/runs.sha256`.
- Every first-stage run is identified by its SHA-256 in a committed file, and the reranker checks it before scoring.
- A query's candidates at depth k are its first k documents as SPEC §5 ranks the run. MiniLM scores the union of the top 100 of both first stages, and on ArguAna of the keep-self run, each pair once; gte scores the top 20 of the hybrid.

### Scores and runs

- Score file, one per reranker and dataset: one line per pair, holding the query ID, the document ID, the number of tokens and the logit, appended as pairs are scored. A stopped run resumes after the last whole line, and the finished file is the same as from one uninterrupted run, as D013's encoding resumes.
- Reranked runs: MiniLM over BM25 multifield at k = 100, and over ArguAna's keep-self run at k = 100; MiniLM over the hybrid at k = 10, 20, 50 and 100; gte over the hybrid at k = 20. Each holds the candidates by logit, descending, ties by document ID descending, the logit written so that it reads back to the same float32 value.
- Per-query files: for each reranked and first-stage run, each query's nDCG@10, and each first stage's Recall@k at k = 10, 20, 50 and 100; for each reranked run, each query's tokens. The tables are computed from them.

### Cost

A pair's tokens are its token count after truncation, special tokens included; a query's are the sum over its k candidates. Model FLOPs count 2 per multiply-add: every layer's linear maps for every token, and the products of the queries with the keys and of the attention weights with the values over the keys each token attends to, and the classification head once per pair. Embeddings, normalisations, activations, softmax, biases and pooling are not counted. These are the model's operations, not those of a given implementation. For a pair of n tokens:

- MiniLM (6 layers, width 384, feed-forward 1,536, every layer global): 21,233,664 n + 9,216 n² + 295,680 FLOPs. Per layer and token, 2 × (4 × 384² + 2 × 384 × 1,536) for the linear maps and 4 × 384 × n for attention; the head is the pooler and the classifier, 2 × (384² + 384).
- gte (22 layers, width 768, gated feed-forward of 1,152; layers 0, 3, …, 21 global, the other 14 local with a window of 64 positions either side): 220,594,176 n + 24,576 n² + 43,008 W(n) + 1,181,184 FLOPs, where W(n) is the number of ordered pairs (i, j) of positions with |i − j| ≤ 64, i = j included: n² for n ≤ 65 and 129 n − 4,160 above. Per layer and token, 2 × (4 × 768² + 3 × 768 × 1,152) for the linear maps; 4 × 768 × n for a global layer's attention, and 4 × 768 times the positions within 64 for a local one; the head is a dense layer and the classifier, 2 × (768² + 768).

At 383 tokens, MiniLM's mean on SciFact's reference pairs, MiniLM needs 24.8 MFLOP a token and gte 235. A query's GFLOP is the sum over its k candidates, divided by 10⁹. Seconds per query are measured in round M9 (Reranking served).

### Results

Filled from committed files by a command, as the tables above are.

#### BM25+CE against BEIR

MiniLM over the top 100 of BM25 multifield. BEIR's values are Table 2 of arXiv:2104.08663v4, to three decimals; Δ is this project's value minus BEIR's. The agreement column applies SPEC §4 (Reranking, item 7); "not applied" marks a first stage outside 0.005 of BEIR's BM25.

<!-- rerank-beir -->
| Dataset | First stage | BM25 BEIR | here | Δ | Recall@100 here | BM25+CE BEIR | here | Δ | agreement |
|---|---|---|---|---|---|---|---|---|---|
| trec-covid | BM25 multifield | 0.656 | 0.6559 | -0.0001 | 0.1141 | 0.757 | 0.7572 | +0.0002 | passes |
| nfcorpus | BM25 multifield | 0.325 | 0.3255 | +0.0005 | 0.2500 | 0.350 | 0.3504 | +0.0004 | passes |
| fiqa | BM25 multifield | 0.236 | 0.2361 | +0.0001 | 0.5395 | 0.347 | 0.3474 | +0.0004 | passes |
| arguana | BM25 multifield | 0.315 | 0.4142 | +0.0992 | 0.9431 | 0.311 | 0.4172 | +0.1062 | not applied |
| arguana | BM25 multifield, keep-self | 0.315 | 0.3154 | +0.0004 | 0.9424 | 0.311 | 0.3112 | +0.0002 | passes |
| scidocs | BM25 multifield | 0.158 | 0.1581 | +0.0001 | 0.3561 | 0.166 | 0.1659 | -0.0001 | passes |
| scifact | BM25 multifield | 0.665 | 0.6647 | -0.0003 | 0.9076 | 0.688 | 0.6875 | -0.0005 | passes |
| nq | BM25 multifield | 0.329 | 0.3285 | -0.0005 | 0.7597 | 0.533 | 0.5333 | +0.0003 | passes |
<!-- /rerank-beir -->

Seven first stages are within 0.005 of BEIR's BM25 (SPEC §4, Reranking, item 7): the BM25 multifield runs of TREC-COVID, NFCorpus, FiQA, SCIDOCS, SciFact and NQ, and ArguAna's keep-self run. MiniLM over each passes, |its nDCG@10 − BEIR's BM25+CE| ≤ 0.005, the largest difference −0.0005 on SciFact. ArguAna's standard run, at 0.4142 against BEIR's 0.315, is outside that gate, so MiniLM over it, at 0.4172 against BEIR's 0.311, is reported beside the anchor without the tolerance. The keep-self run, at 0.3154, supports D041's inference that BEIR kept each query's own document on ArguAna; it cannot prove it.

#### Reranking the hybrid

nDCG@10; the recalls are the hybrid's.

<!-- rerank-hybrid -->
| Dataset | BGE-base exact | Hybrid | Recall@10 | Recall@20 | Recall@50 | Recall@100 | MiniLM k 10 | k 20 | k 50 | k 100 | gte k 20 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| trec-covid | 0.7809 | 0.8045 | 0.0218 | 0.0407 | 0.0867 | 0.1466 | 0.7945 | 0.8032 | 0.7720 | 0.7565 | 0.8433 |
| nfcorpus | 0.3735 | 0.3724 | 0.1804 | 0.2151 | 0.2803 | 0.3396 | 0.3715 | 0.3630 | 0.3565 | 0.3550 | 0.3727 |
| fiqa | 0.4062 | 0.3676 | 0.4547 | 0.5461 | 0.6394 | 0.7158 | 0.3745 | 0.3805 | 0.3737 | 0.3703 | 0.4610 |
| arguana | 0.6375 | 0.5622 | 0.8421 | 0.9303 | 0.9787 | 0.9886 | 0.4896 | 0.4512 | 0.4210 | 0.4108 | 0.6695 |
| scidocs | 0.2172 | 0.1950 | 0.2040 | 0.2720 | 0.3950 | 0.4757 | 0.1884 | 0.1770 | 0.1711 | 0.1688 | 0.2036 |
| scifact | 0.7404 | 0.7420 | 0.8734 | 0.9152 | 0.9543 | 0.9767 | 0.7191 | 0.7037 | 0.6950 | 0.6866 | 0.7686 |
| nq | 0.5412 | 0.4829 | 0.7024 | 0.8132 | 0.9037 | 0.9415 | 0.5466 | 0.5752 | 0.5828 | 0.5803 | 0.5952 |
<!-- /rerank-hybrid -->

#### Gains

Differences in nDCG@10 with the 95% interval of a paired bootstrap over the queries (SPEC §4, Reranking, item 8).

<!-- rerank-gain -->
| Dataset | MiniLM k 100 − BM25 multifield | MiniLM k 20 − hybrid | MiniLM k 100 − hybrid | gte k 20 − hybrid | MiniLM k 20 − BGE | MiniLM k 100 − BGE | gte k 20 − BGE | gte k 20 − MiniLM k 20 |
|---|---|---|---|---|---|---|---|---|
| trec-covid | +0.1014 [+0.0501, +0.1527] | -0.0012 [-0.0316, +0.0287] | -0.0479 [-0.0963, -0.0013] | +0.0388 [+0.0052, +0.0739] | +0.0223 [-0.0175, +0.0641] | -0.0244 [-0.0759, +0.0265] | +0.0624 [+0.0247, +0.1033] | +0.0401 [+0.0154, +0.0663] |
| nfcorpus | +0.0249 [+0.0127, +0.0376] | -0.0094 [-0.0223, +0.0027] | -0.0173 [-0.0323, -0.0035] | +0.0003 [-0.0115, +0.0122] | -0.0105 [-0.0264, +0.0045] | -0.0185 [-0.0360, -0.0020] | -0.0009 [-0.0157, +0.0140] | +0.0097 [-0.0018, +0.0213] |
| fiqa | +0.1114 [+0.0927, +0.1302] | +0.0130 [-0.0028, +0.0289] | +0.0028 [-0.0142, +0.0196] | +0.0934 [+0.0761, +0.1115] | -0.0257 [-0.0429, -0.0083] | -0.0359 [-0.0539, -0.0179] | +0.0548 [+0.0371, +0.0734] | +0.0805 [+0.0642, +0.0968] |
| arguana | +0.0030 [-0.0156, +0.0220] | -0.1110 [-0.1283, -0.0935] | -0.1514 [-0.1702, -0.1325] | +0.1072 [+0.0911, +0.1234] | -0.1863 [-0.2043, -0.1679] | -0.2266 [-0.2458, -0.2071] | +0.0320 [+0.0155, +0.0480] | +0.2183 [+0.2010, +0.2356] |
| scidocs | +0.0078 [+0.0006, +0.0153] | -0.0181 [-0.0245, -0.0117] | -0.0262 [-0.0336, -0.0191] | +0.0086 [+0.0019, +0.0155] | -0.0403 [-0.0489, -0.0315] | -0.0484 [-0.0578, -0.0389] | -0.0136 [-0.0221, -0.0051] | +0.0267 [+0.0200, +0.0335] |
| scifact | +0.0228 [-0.0070, +0.0522] | -0.0383 [-0.0649, -0.0128] | -0.0554 [-0.0851, -0.0270] | +0.0266 [+0.0008, +0.0532] | -0.0367 [-0.0666, -0.0081] | -0.0538 [-0.0849, -0.0237] | +0.0282 [+0.0002, +0.0573] | +0.0649 [+0.0388, +0.0926] |
| nq | +0.2048 [+0.1930, +0.2169] | +0.0923 [+0.0829, +0.1019] | +0.0974 [+0.0870, +0.1078] | +0.1123 [+0.1025, +0.1222] | +0.0340 [+0.0237, +0.0440] | +0.0391 [+0.0287, +0.0494] | +0.0540 [+0.0434, +0.0645] | +0.0200 [+0.0131, +0.0272] |
<!-- /rerank-gain -->

#### Expected before any result

SPEC §4 (Reranking, item 9).

<!-- rerank-expected -->
| Expectation | Difference [95%] | Outcome |
|---|---|---|
| (a) MiniLM k 100 over the hybrid gains over the hybrid on NQ | +0.0974 [+0.0870, +0.1078] | confirmed |
| (b) MiniLM k 100 over the hybrid loses to the hybrid on ArguAna | -0.1514 [-0.1702, -0.1325] | confirmed |
| (c) gte k 20 gains more over the hybrid than MiniLM k 20 on NQ: gte k 20 − MiniLM k 20 | +0.0200 [+0.0131, +0.0272] | confirmed |
<!-- /rerank-expected -->

All three are confirmed: each interval lies wholly on its side of 0.

#### Cost

<!-- rerank-cost -->
| Reranker | First stage | k | Dataset | Queries | Tokens per query, mean | p50 | p99 | GFLOP per query, mean |
|---|---|---|---|---|---|---|---|---|
| MiniLM | BM25 multifield | 100 | trec-covid | 50 | 34876.2 | 34851 | 40843 | 864.43 |
| MiniLM | BM25 multifield | 100 | nfcorpus | 323 | 24739.2 | 34838 | 40567 | 614.62 |
| MiniLM | BM25 multifield | 100 | fiqa | 648 | 32815.4 | 32990 | 42414 | 815.62 |
| MiniLM | BM25 multifield | 100 | arguana | 1406 | 45622.7 | 46714 | 51200 | 1166.39 |
| MiniLM | BM25 multifield | 100 | scidocs | 1000 | 25499.6 | 25469 | 30867 | 608.90 |
| MiniLM | BM25 multifield | 100 | scifact | 300 | 37351.7 | 36983 | 44921 | 931.27 |
| MiniLM | BM25 multifield | 100 | nq | 3452 | 15669.2 | 15492 | 22599 | 362.01 |
| MiniLM | BM25 multifield, keep-self | 100 | arguana | 1406 | 45583.1 | 46643 | 51200 | 1165.27 |
| MiniLM | hybrid | 10 | trec-covid | 50 | 3302.4 | 3291 | 4427 | 81.41 |
| MiniLM | hybrid | 10 | nfcorpus | 323 | 3686.4 | 3685 | 4567 | 91.73 |
| MiniLM | hybrid | 10 | fiqa | 648 | 2972.1 | 2977 | 4303 | 73.20 |
| MiniLM | hybrid | 10 | arguana | 1406 | 4241.8 | 4362 | 5120 | 107.43 |
| MiniLM | hybrid | 10 | scidocs | 1000 | 2529.6 | 2505 | 3411 | 60.34 |
| MiniLM | hybrid | 10 | scifact | 300 | 3768.2 | 3706 | 4954 | 94.02 |
| MiniLM | hybrid | 10 | nq | 3452 | 1480.2 | 1449 | 2520 | 34.02 |
| MiniLM | hybrid | 20 | trec-covid | 50 | 6604.6 | 6438 | 8983 | 162.91 |
| MiniLM | hybrid | 20 | nfcorpus | 323 | 7414.3 | 7456 | 8733 | 184.62 |
| MiniLM | hybrid | 20 | fiqa | 648 | 5912.5 | 5942 | 7985 | 145.62 |
| MiniLM | hybrid | 20 | arguana | 1406 | 8508.8 | 8705 | 10240 | 215.58 |
| MiniLM | hybrid | 20 | scidocs | 1000 | 5068.7 | 5020 | 6549 | 120.93 |
| MiniLM | hybrid | 20 | scifact | 300 | 7568.1 | 7430 | 9475 | 188.93 |
| MiniLM | hybrid | 20 | nq | 3452 | 2993.8 | 2957 | 4698 | 68.92 |
| MiniLM | hybrid | 50 | trec-covid | 50 | 16140.0 | 16028 | 22260 | 398.24 |
| MiniLM | hybrid | 50 | nfcorpus | 323 | 18659.3 | 18705 | 21057 | 464.93 |
| MiniLM | hybrid | 50 | fiqa | 648 | 14445.6 | 14568 | 18437 | 355.42 |
| MiniLM | hybrid | 50 | arguana | 1406 | 21513.0 | 21898 | 25600 | 545.92 |
| MiniLM | hybrid | 50 | scidocs | 1000 | 12708.0 | 12617 | 15720 | 303.40 |
| MiniLM | hybrid | 50 | scifact | 300 | 18916.4 | 18621 | 23444 | 472.17 |
| MiniLM | hybrid | 50 | nq | 3452 | 7637.9 | 7597 | 11386 | 176.22 |
| MiniLM | hybrid | 100 | trec-covid | 50 | 32041.7 | 31652 | 41963 | 790.77 |
| MiniLM | hybrid | 100 | nfcorpus | 323 | 37516.4 | 37620 | 41738 | 935.19 |
| MiniLM | hybrid | 100 | fiqa | 648 | 28457.0 | 28511 | 35720 | 699.56 |
| MiniLM | hybrid | 100 | arguana | 1406 | 43163.7 | 43680 | 51200 | 1095.87 |
| MiniLM | hybrid | 100 | scidocs | 1000 | 25425.1 | 25305 | 31052 | 607.20 |
| MiniLM | hybrid | 100 | scifact | 300 | 37878.3 | 37344 | 46862 | 945.62 |
| MiniLM | hybrid | 100 | nq | 3452 | 15494.6 | 15409 | 22075 | 357.91 |
| gte | hybrid | 20 | trec-covid | 50 | 6172.2 | 6033 | 8368 | 1445.46 |
| gte | hybrid | 20 | nfcorpus | 323 | 7007.5 | 7019 | 8324 | 1646.18 |
| gte | hybrid | 20 | fiqa | 648 | 5858.2 | 5893 | 7904 | 1373.95 |
| gte | hybrid | 20 | arguana | 1406 | 8575.5 | 8776 | 10240 | 2030.10 |
| gte | hybrid | 20 | scidocs | 1000 | 4981.1 | 4932 | 6357 | 1157.13 |
| gte | hybrid | 20 | scifact | 300 | 6943.5 | 6748 | 9146 | 1630.95 |
| gte | hybrid | 20 | nq | 3452 | 3032.3 | 2994 | 4777 | 696.78 |
<!-- /rerank-cost -->

## Serving protocol

SPEC §7 sets the questions, the rule of equal quality (D021) and the completion criteria; D026 to D028 give the reasons for what follows. Costs are measured on NQ's 3,452 test queries, losses as D021 sets them.

### Rounds

R0, R1 and R2 each run on their own Runpod cpu3g pod with 32 vCPUs in EU-RO-1 (D028). R0 measures the probes' spread and the load generator's headroom (Load), rehearses every install, downloads Qdrant's binary once onto the network volume, and serves BM25 on FiQA at three rates, three runs each, to see their spread; it reports no result, and the protocol changes only between R0 and R1, each change recorded in DECISIONS.md. R1 measures this system. R2 measures the comparators and, on the same pod, the configurations of this system that the comparators' tables hold: the three BM25 evaluations, the one of 9195dc3 built from that commit and timed for the top 1000 alone (SPEC §7, question 2), BGE-base's dense configuration in each code and its hybrid configuration with the query vector given, and the headline configurations, which are each model's end-to-end configuration and BGE-base's float32 dense configuration. R2 serves R1's graph files, kept on the network volume and checked by SHA-256, and runs the headline configurations at R1's lower common rate, in queries per second. The comparisons with other systems and the headline configurations run in blocks over at least three pods (Comparisons in blocks): R2's pods R2a, R2b and R2c, the second and third running only those blocks. Each pod measures its own headroom and has its own ceiling.

R0 passes when every probe's three reference runs lie within half its flag threshold of their median and, at each of FiQA's three rates, 0.25, 0.5 and 0.75 times its C_est, the three runs' p99 lie within 20% of their median (D049, D051). Its ceiling on 8 vCPUs is recorded, not judged, and read before R1. Otherwise the protocol is changed and recorded before R1. R0 ran once and failed on the CPU probe's reference runs; D062 records what changed before R1. R1 ran once (D065). R2 was not run, and comparisons with other systems are not part of the results (D066).

### Two tiers

- In process, without load: each configuration runs every query five times on one thread and discards the first pass, recording each query's time and the time of each stage. One thread means GOMAXPROCS 1 and one ONNX Runtime thread, the process pinned to one vCPU whose SMT sibling stays idle. Each of the four passes gives a mean, a p50 and a p99 of the time per query; a figure is the median of the four, with their range. D021's selection uses the time of D045: the median of the four means on half A, on build 1's graph, end to end ranked within one encoder by the sum of the BM25, HNSW and fusion stages and between the two encoders' winners by the whole time; timings on one thread run one at a time. The configurations selected are not timed again over all queries: C_inproc and the p99 in process come from their timings on half A, the dense tier's selected configuration timed there for this alone (D050). The quality grid is not timed; while the single-thread timings run, it runs on every vCPU that no timing holds or keeps idle as its SMT sibling, and it never runs while a configuration is served. Lucene and faiss run the same way; Lucene runs three more passes first, for its JIT.
- Served, under open-loop load: `cmd/serve` and Qdrant, driven by `cmd/load`.

### Load

- `cmd/load` sends requests at Poisson arrivals, repetition i drawn from seed i (in a block, the block's number, D052), so every system sees the same schedules; the queries follow an order drawn from a fixed seed. Latency runs from a request's due time to its response, so a slow server cannot delay the requests that measure it; the lag from the due time to the actual send is recorded too.
- Every request is encoded before the run. A pool of 512 keep-alive connections is opened before the warm-up, and all 512 are kept idle between requests; when all 512 are busy a new one is opened and counted (D048).
- Percentiles are exact, by nearest rank: the p-quantile of n sorted latencies is the ⌈p·n⌉-th. The record of every request is kept.
- A request without a response 2 s after its due time, or answered with a 503 (D022), counts with infinite latency.
- For this system, every response's top 10 must equal the in-process result; for Qdrant, its own answer to the same query sent alone before the run.
- Headroom (D048). Before any configuration runs, each CPU pod runs `cmd/load`, on the load generator's 8 vCPUs, against `cmd/stub`, which answers at once, on the server's 8 vCPUs: one run each at 1,000, 2,000, 4,000, 8,000, 12,000, 16,000, 20,000 and 24,000 requests per second, in the dense mode, with the 3,452 synthetic queries and 1,024-value vectors that `cmd/stub -write` writes; R0 also with the load generator on 4 vCPUs. The pod's ceiling is the highest of these rates up to which every run on 8 vCPUs is valid by its send lag and its achieved rate; `cmd/drive` measures it before the round's first served run and writes `headroom.json` (D051); R1's selection timings, which serve nothing, run before it (D064). No run on the pod goes above its ceiling.

### Runs

- A run is 20 s of warm-up at its rate, not counted, then a window of the longer of 60 s and the time 10,000 requests take at that rate, at most 180 s. p99.9 is reported only from a window of at least 10,000 requests.
- SLOs: p99 at most 10 ms with the query vector given (the dense and hybrid tiers), at most 100 ms from the query text (end to end). A run meets its SLO when it is valid and its p99 is within it; in the search for capacity, a rate whose run is invalid three times counts as missing it.
- Capacity (D050). C_inproc is the server's 8 vCPUs divided by the configuration's mean time per query in process on half A (Two tiers); for R0's FiQA BM25, which has no selection, over all the queries of its timing. The search starts with one calibration run at 0.05 times C_inproc, judged against the SLO as any run is; from its window `cmd/load` reads the server process's CPU time in `/proc/PID/stat` and counts the responses with status 200 that arrive in it, and C_est is the server's 8 vCPUs divided by the CPU time per response. The calibration run's verdict ends no search; only a calibration run that gives no C_est ends it, with no capacity (D062). Rates of 0.4, 0.6, 0.8, 1.0 and 1.2 times C_est run once each; while the highest rate run meets the SLO, a rate 0.2 times C_est higher runs, up to 3 times C_est or the pod's ceiling, whichever is lower, the last step ending at that bound, and while no rate run has met it, 0.2, 0.1 and 0.05 times C_est run in turn, each held to that bound. Let r1 be the lowest rate run that misses the SLO above the lowest rate run that meets it, and r0 the highest rate run below r1. Twice, the midpoint of r0 and r1 runs once and replaces r0 if it meets the SLO, r1 if it misses. Then r0 runs three times. The capacity is r0 if all its three runs meet the SLO; otherwise the next lower rate run takes its place and runs three times, down to the lowest rate run that met the SLO. A configuration without a rate whose three runs all meet the SLO has no capacity, and the table says why. A capacity is given with the highest rate run below it that missed the SLO, if any. One with no rate that misses above the lowest rate run that meets it, up to 3 times C_est, has no capacity found; one whose highest rate run is the pod's ceiling and whose three more runs there meet the SLO has a capacity of at least the ceiling, and the table says so. Throughput per vCPU is the capacity divided by 8.
- A configuration whose p99 in process, the median of the four passes' p99 on half A, exceeds its SLO gets no capacity; after its calibration run it runs once at 0.4, 0.6, 0.8 and 1.0 times C_est, and its latency at those rates is recorded in the round's directory.
- Groups: (a) the dense configurations of the four models, with the query vector given; (b) BGE-base's three dense configurations and Qdrant's; (c) BGE-base's hybrid configuration with the query vector given and Qdrant's; (d) the end-to-end configurations of the four models. Each group runs at two common rates, 0.5 and 0.8 times the lowest capacity among its configurations that have one, or the lowest C_est if none has, three times each.
- The three repetitions of a rate are interleaved across the configurations of a round (A B C A B C A B C). A figure is the median of three runs with their minimum and maximum. Two configurations differ only where all three runs of one are better than all three of the other, that is where the ranges the tables give do not overlap; otherwise they are not resolved on this machine. Comparisons with other systems and the headline configurations follow Comparisons in blocks instead.
- Before each run's warm-up the driver waits until the server process uses less than 0.05 vCPU over 1 s, for at most 60 s, and records the wait. A configuration's server starts once in a round and serves all its runs there.
- Overload: a run in which more than 1% of the window's requests are answered with 503 or not answered within 2 s of their due time misses its SLO, whatever else makes it invalid, and is not run again (D049).
- Stop rules (D064). In a round, a run in which a response's top 10 differs from the in-process result stops the round after that run. A configuration whose capacity step and later runs would not end before the round's deadline is skipped, and the configurations measured still run their common rates and working sets.
- Graphs are built with level seeds 1, 2 and 3 over the documents in corpus order, on 8 inserting goroutines; each graph file's SHA-256 is recorded and build 1's time is reported. Build 1 runs with nothing else running; builds 2 and 3 may run at once. A comparator whose levels take a seed is built with seeds 1, 2 and 3; one whose levels do not is built three times from the same input. Qdrant runs no calibration run: its C_est is the one measured by the calibration run of the configuration of this system it is compared with, on the same pod and before Qdrant's capacity search: earlier in the round, or earlier in the same block (D050). Builds on several goroutines differ from run to run (D014).

### Comparisons in blocks

Every comparison of this system with Lucene, faiss or Qdrant, in process and served, and the five headline configurations (each model's end-to-end configuration and BGE-base's float32 dense configuration) run in blocks (D046). A block runs each configuration it compares once, in an order drawn at random for that block from a recorded seed: in process its five passes, served its capacity search and its runs at the common rates. A served block begins with the calibration runs of its configurations of this system, in the block's drawn order, and then runs each configuration in that order from its capacity search on (D050), one run at each common rate, the block's number seeding the arrivals. Comparisons in process and served ones run as two plans of `cmd/drive` with the same block numbers and seed, the one in process first (D052). There are at least 10 blocks over at least 3 pods, 4, 3 and 3. A block in which any run's `nr_throttled` rises, or any run is still flagged after its reruns, is void and runs again, at most twice; a block void three times is listed and left out, and a comparison with fewer than 10 blocks left reads "not resolved". The headline configurations' common rates are R1's; a comparison with another system takes its common rates from the capacities in its first block on its first pod, where every capacity search runs before any run at a common rate. Two configurations differ where the 95% interval of a paired bootstrap over the blocks, 10,000 samples with replacement from a fixed seed, of the mean per-block difference excludes 0. Capacity, p99 and dollars per million queries are given on a named pod with its CPU model, with the spread across the pods beside them. Each pod records every identifier of its host it can read; where none shows that two pods ran on different hosts, the table says so.

### Machine

- At start a pod records its CPU model, the SHA-256 of its CPU flags, its cpuset, its SMT siblings (`thread_siblings_list`), its cgroup limits, its kernel version, its memory and every identifier of its host it can read.
- The server gets 8 vCPUs, the two threads of 4 whole cores when the SMT pairs are visible; the load generator 8, likewise; the probes 1. When the pairs are not visible, the cpuset's vCPUs in ascending order go 8 to the server, the next 8 to the load generator and the next to the probes; the others stay idle, and no build or other job runs while a configuration is measured. Qdrant runs on the same 8 vCPUs with its thread pools set to 8.
- Fixed and recorded: the container image by digest; the Go toolchain, ONNX Runtime's library, the ONNX models, the JDK, Anserini's jar, the faiss wheel and Qdrant's binary by SHA-256; the repository's commit; GOGC at its default and no GOMEMLIMIT; the SHA-256 of every binary run. Vectors, indexes and graphs are read from the container disk, copied there from the network volume. A pod's CPU model cannot be chosen: a round on a CPU model other than R1's is reported separately.

### Noise

- The round's reference for each probe is the median of three runs at the round's start. When either probe's three runs do not all lie within half its flag threshold of their median, both probes run three times again, at most twice, and the reference is the median of the last three; the round is marked when they still do not (D062).
- Before and after each run, a fixed single-thread workload, always the same binary, runs twice in a row on each of the server's 8 vCPUs at once, and the second pass is the probe's figure (D062); a run around which the slowest of the eight is more than 10% slower than the reference is flagged.
- Before and after each run, 2 s of random pointer chasing measures memory latency; more than 15% above the reference flags the run.
- On the probes' vCPU, a loop of 1 ms sleeps records each overrun; the longest stall and the number above 5 ms are reported per run.
- Before and after each run: steal time from `/proc/stat`, throttling from the cgroup's `cpu.stat` (`/sys/fs/cgroup/cpu.stat` under cgroup v2, `/sys/fs/cgroup/cpu/cpu.stat` under v1), the server's major page faults. A run whose server vCPUs' steal over the run, warm-up included, exceeds 1% of their time is flagged.
- R1 and R2 run on different pods; the headline configurations' throughput per vCPU and p99 at the lower common rate are reported from R1 and from R2's blocks (the median over the blocks, with the spread across R2's pods), with their difference.

### Invalid runs

A run is invalid when the p99 of its send lag exceeds 1 ms, or it sends within its window fewer than 99% of the requests its schedule puts there, a request that never gets a connection counting as sent with its start lag; when a response is a 5xx other than a 503, or its top 10 differs; when the CPU model or topology changes within the round; when the server takes a major page fault in a timed window; when the server restarts, that is, when its process, by PID and start time, is not the one that served the configuration's first run of the round; when swap is used; when the cgroup's `nr_throttled` rises from before the run to after it. A run that misses its SLO by the overload rule (Runs) is not run again. In a block of Comparisons in blocks a throttled run voids its block instead. An invalid run is run again, at most twice; a run invalid three times is listed with its reasons and left out. In a round, a run whose top 10 differs stops the round instead (Runs, Stop rules; D064). A flagged run is run again, at most twice; a run still flagged keeps its numbers, marked, and is left out of comparisons. A run's attempts stop at the first that is valid and not flagged; when they are flagged and invalid both, the last valid attempt counts, flagged, and meets its SLO or not by its p99, and only a run invalid in all three attempts is invalid three times (D049). A capacity is marked and left out of comparisons when any of the three runs that confirm it counts flagged, and a figure at a common rate when any of its three runs does. In a block of Comparisons in blocks a run still flagged voids its block, as a throttled run does.

### Memory

- Anonymous and file-backed RSS from `smaps_rollup` at the end of each window.
- Working set: one more run per configuration at its lower common rate, not timed and exempt from the page-fault rule; it runs once and is not run again when invalid. The server is stopped, `posix_fadvise(POSIX_FADV_DONTNEED)` is applied to every regular file under the configuration's build directory and its encoder's model, or under Qdrant's storage directory, and the server is started again; `mincore` counts the pages of those files resident after the window's last request is answered, readahead included. It runs after the configuration's last timed run of the round and is exempt from the restart rule.

### Cost

Dollars per million queries are 10^6 × price per vCPU-hour / (3,600 × throughput per vCPU), at cpu3g's price read from Runpod's API and stated with the time of reading. Beside it stands the same figure at the price of the cheapest of cpu3c, cpu3g and cpu3m whose memory for 8 vCPUs holds the working set, computed from the measured quantities.

### Comparators

On BGE-base's NQ vectors, with the settings of D027.

- Lucene 10.5.0 through Anserini 2.3.0's jar on JDK 21, in process: BM25 flat over NQ, indexed as Anserini's `beir-v1.0.0-nq.flat` configuration indexes it, k1 0.9 and b 0.4; HNSW in float32 and with int8 quantization, M 16 and beamWidth 200, merged into one segment as Anserini merges it. A single-file Java harness times each query.
- faiss-cpu 1.16.0, in process, one OpenMP thread: `IndexHNSWFlat`; `IndexHNSWSQ` with 8 bits under `IndexRefineFlat`, `k_factor` ef / k; `IndexBinaryHNSW` over the binary code of SPEC §7, returning ef candidates, which the harness rescores in float32. The vectors are read with `numpy.memmap` from the same file.
- Qdrant, served: HNSW with m 16 and ef_construct 200; scalar int8 and binary quantization kept in memory, rescored, with oversampling 2 and 3; vectors uploaded over REST. Hybrid: sparse document vectors of BM25 contributions and sparse query vectors of term counts, fused by RRF through its Query API with k 61 and prefetches of this system's depths.

### Results

Filled from committed result files by a command, as the tables above are. `cmd/table -serving` fills Environment, Cost by stage, Dense retrieval at equal quality, End to end, Headline configurations and Invalid runs from the rounds' directories of `cmd/drive`, the files of `cmd/selection`, the records of `cmd/build` and a file of Runpod's prices with the time they were read; the tables of BM25 evaluation, Comparators and Hybrid and the R2 columns of the headline table stay empty, since R2 was not run. A figure at a common rate is the median of its runs that count [lowest, highest], the rate before it; a run invalid three times is left out of it and listed under Invalid runs. p99.9 is given only when every run's window held at least 10,000 requests. A figure marked * comes from a capacity or a run that counts flagged and is left out of comparisons. Throughput per vCPU is the capacity divided by the server's 8 vCPUs; a configuration without a capacity gives the reason, one with a lower rate that missed the SLO in its capacity search gives the highest such rate, per vCPU, beside its capacity, and one at least the ceiling is marked ≥. Exact nDCG@10 is the mean over every test query of the exact run that the tier's losses are held to.

R1's files are in `results/s4/R1/results/`: the round's directory `drive/r1/`, the selections in `sel/`, the builds in `build/` and `price.json`; `make serving-table` writes the tables below from them. R1's job ran on 2026-12-16 from 03:41:06Z to 23:05:42Z on pod za22nubcinw9nf, its served round from 15:22:59Z, from the binaries of 487ecd2 (D065). It served 13 configurations: each model's end-to-end configuration and the three dense configurations of BGE-base, mxbai and MiniLM. Arctic has no dense configuration within δ on half A up to ef 1000, the grid's largest. Its 227 timed runs took 238 attempts. Twenty-two runs were flagged in their first attempt: twelve were overloaded and not run again (Runs, Overload), and the other ten each counted from a later attempt that was neither flagged nor invalid. The working-set runs of BGE-base's end-to-end and binary dense configurations were flagged, so their working sets are marked *. No configuration was skipped, and no response's top 10 differed from the in-process run.

From the query text, MiniLM's end-to-end configuration serves 14.7 queries per second per vCPU with p99 within 100 ms, BGE-base's 11.6 and Arctic's 10.3: 117.7, 92.9 and 82.6 on the server's 8 vCPUs (`drive/r1/round.json`). At cpu3g's price they cost 0.7551, 0.9569 and 1.0760 USD per million queries, and 0.5663, 0.7176 and 0.8070 at cpu3c's, whose 2 GB per vCPU (`price.json`) holds each working set on the server's 8 vCPUs. mxbai's has no capacity: its p99 on one thread in process is 101.7 ms (`sel/`), and served at 41 queries per second its p99 is 130.59 ms. BM25 takes a mean of 20.0 to 20.1 ms per end-to-end query on one thread, the median of four passes, more than the encoder of every model but mxbai, whose encoder takes 43.1 ms. With the query vector given and p99 within 10 ms, the dense configurations serve 143.3 to 354.1 queries per second per vCPU for BGE-base and mxbai, and 668.7 to 693.5 for MiniLM. BGE-base's float32 dense configuration serves 1,146.6 queries per second on the 8 vCPUs and missed 10 ms in one of its three runs at 917 queries/s, 0.8 times its capacity (p99 10.42 ms). On half B, six of the nine dense configurations lose 0.0051 to 0.0069 and Arctic's end-to-end configuration 0.0113, more than δ; the tables mark them above δ.

#### Environment

Memory is the host's; R1's cgroup allowed 128 GB (`drive/r1/machine.json`).

<!-- serving-environment -->
| Round | Pod | CPU model | vCPUs | SMT pairs | Kernel | Memory | Price per vCPU-hour, read at |
|---|---|---|---|---|---|---|---|
| R1 | za22nubcinw9nf | AMD EPYC 9654 96-Core Processor | 32 | 16 | 6.8.0-147-generic | 755.2 GiB | 0.0400 USD (cpu3g), 2026-12-16T03:40:11Z |
<!-- /serving-environment -->

#### Cost by stage, R1

Mean milliseconds per query on one thread, timed from the query text on half A (Two tiers), the median of four passes [range]; each model's end-to-end configuration.

<!-- serving-stages -->
| Model | Exact nDCG@10 | Configuration | Encode | BM25 | HNSW | Fusion | Total |
|---|---|---|---|---|---|---|---|
| BAAI/bge-base-en-v1.5 | 0.4829 | int8-binary-ef54-d10-b100 | 14.262 [14.105, 14.364] | 20.038 [19.897, 20.222] | 0.298 [0.294, 0.303] | 0.025 [0.024, 0.025] | 34.653 [34.346, 34.945] |
| Snowflake/snowflake-arctic-embed-m-v1.5 | 0.4927 | int8-binary-ef49-d10-b100 | 15.021 [14.885, 15.065] | 20.089 [19.972, 20.111] | 0.279 [0.277, 0.280] | 0.027 [0.027, 0.027] | 35.394 [35.308, 35.513] |
| mixedbread-ai/mxbai-embed-large-v1 | 0.4919 | int8-binary-ef21-d10-b100 | 43.058 [42.950, 43.172] | 20.128 [20.092, 20.168] | 0.155 [0.154, 0.155] | 0.026 [0.026, 0.026] | 63.388 [63.272, 63.513] |
| sentence-transformers/all-MiniLM-L6-v2 | 0.4486 | float32-int8-ef250-d10-b100 | 4.583 [4.511, 4.624] | 20.005 [19.962, 20.075] | 1.069 [1.056, 1.081] | 0.032 [0.032, 0.032] | 25.741 [25.636, 25.839] |
<!-- /serving-stages -->

#### BM25 evaluation, R2

Milliseconds per query on one thread, the median of four passes [range]. The evaluation at 9195dc3 has no top-100 cells (SPEC §7, question 2).

<!-- serving-bm25-eval -->
| Evaluation | Top 1000 mean | p50 | p99 | Top 100 mean | p50 | p99 |
|---|---|---|---|---|---|---|
<!-- /serving-bm25-eval -->

#### Dense retrieval at equal quality, R1

Query vector given. Mean ms, one thread, is the median of four passes on half A; RSS is the anonymous and file-backed RSS at the lower common rate; Build 1 is the build time of the graph of level seed 1.

<!-- serving-dense -->
| Model | Exact nDCG@10 | Code | ef | Loss on B [95%] | Loss of build 1 on B | Mean ms, one thread | Throughput per vCPU | p50 / p99 at the common rates | RSS | Working set | Build 1, s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| BAAI/bge-base-en-v1.5 | 0.5412 | float32 | 400 | 0.0049 [0.0020, 0.0081] | 0.0040 | 2.778 | 143.3 | 573/s: 3.03 [3.02, 3.11] / 5.26 [5.16, 5.59]; 917/s: 3.51 [3.50, 3.54] / 9.20 [8.06, 10.42] | 8615 [8591, 8633] MiB | 8190 MiB | 523 |
| BAAI/bge-base-en-v1.5 | 0.5412 | int8 | 400 | 0.0052 [0.0023, 0.0084] above δ | 0.0042 | 2.474 | 189.4 | 573/s: 2.50 [2.49, 2.50] / 3.69 [3.66, 3.72]; 917/s: 2.69 [2.59, 2.71] / 5.55 [4.42, 5.89] | 6368 [6350, 6395] MiB | 10102 MiB | 523 |
| BAAI/bge-base-en-v1.5 | 0.5412 | binary | 800 | 0.0046 [0.0022, 0.0074] | 0.0037 | 3.146 | 148.7 | 573/s: 3.13 [3.12, 3.14] / 5.11 [4.97, 5.30]; 917/s: 3.29 [3.29, 3.37] / 7.11 [6.72, 7.63] | 6233 [6214, 6234] MiB | 8481 MiB * | 523 |
| Snowflake/snowflake-arctic-embed-m-v1.5 | 0.6245 | float32 | no configuration within δ on A | – | – | – | – | – | – | – | 561 |
| Snowflake/snowflake-arctic-embed-m-v1.5 | 0.6245 | int8 | no configuration within δ on A | – | – | – | – | – | – | – | 561 |
| Snowflake/snowflake-arctic-embed-m-v1.5 | 0.6245 | binary | no configuration within δ on A | – | – | – | – | – | – | – | 561 |
| mixedbread-ai/mxbai-embed-large-v1 | 0.5580 | float32 | 200 | 0.0051 [0.0026, 0.0080] above δ | 0.0045 | 1.460 | 245.5 | 573/s: 1.92 [1.90, 1.94] / 3.22 [3.14, 3.23]; 917/s: 2.03 [2.03, 2.08] / 3.92 [3.65, 3.98] | 9875 [9874, 9896] MiB | 9486 MiB | 529 |
| mixedbread-ai/mxbai-embed-large-v1 | 0.5580 | int8 | 200 | 0.0051 [0.0026, 0.0079] above δ | 0.0045 | 1.142 | 354.1 | 573/s: 1.56 [1.54, 1.56] / 2.34 [2.31, 2.36]; 917/s: 1.57 [1.56, 1.59] / 2.64 [2.39, 2.72] | 5387 [5378, 5442] MiB | 5262 MiB | 529 |
| mixedbread-ai/mxbai-embed-large-v1 | 0.5580 | binary | 400 | 0.0038 [0.0016, 0.0063] | 0.0022 | 1.397 | 206.2 | 573/s: 1.82 [1.80, 1.87] / 2.75 [2.74, 2.93]; 917/s: 1.82 [1.81, 1.87] / 3.20 [3.01, 3.47] | 4415 [4397, 4421] MiB | 4582 MiB | 529 |
| sentence-transformers/all-MiniLM-L6-v2 | 0.4387 | float32 | 120 | 0.0055 [0.0030, 0.0084] above δ | 0.0055 | 0.501 | 676.0 | 573/s: 0.78 [0.77, 0.80] / 1.17 [1.17, 1.23]; 917/s: 0.78 [0.77, 0.79] / 1.24 [1.22, 1.33] | 4634 [4631, 4665] MiB | 4215 MiB | 294 |
| sentence-transformers/all-MiniLM-L6-v2 | 0.4387 | int8 | 120 | 0.0054 [0.0029, 0.0082] above δ | 0.0054 | 0.412 | 693.5 | 573/s: 0.70 [0.69, 0.72] / 1.09 [1.06, 1.11]; 917/s: 0.69 [0.69, 0.72] / 1.12 [1.11, 1.17] | 2836 [2826, 2837] MiB | 5085 MiB | 294 |
| sentence-transformers/all-MiniLM-L6-v2 | 0.4387 | binary | 200 | 0.0069 [0.0041, 0.0102] above δ | 0.0080 | 0.488 | 668.7 | 573/s: 0.78 [0.77, 0.80] / 1.17 [1.17, 1.19]; 917/s: 0.77 [0.76, 0.77] / 1.21 [1.17, 1.22] | 2539 [2534, 2554] MiB | 4397 MiB | 294 |
<!-- /serving-dense -->

#### Comparators, R2

BGE-base, query vector given, its exact nDCG@10 above the table; throughput and latency under load for this system and Qdrant only.

<!-- serving-comparators -->
| System | Code | Search parameter | Loss on B [95%] | Mean ms, one thread | Throughput per vCPU | p50 / p99 at the common rates | RSS | Working set | Build 1, s |
|---|---|---|---|---|---|---|---|---|---|
<!-- /serving-comparators -->

#### Hybrid with the query vector given, R2

BGE-base, its exact hybrid nDCG@10 above the table.

<!-- serving-hybrid -->
| System | Configuration | Loss on B [95%] | Throughput per vCPU | p50 / p99 at the common rates | RSS | Working set |
|---|---|---|---|---|---|---|
<!-- /serving-hybrid -->

#### End to end, R1

A configuration's name gives the query encoder, the code, ef and, end to end, the depths fused: float32-int8-ef250-d10-b100 encodes the query in float32, searches int8 codes at ef 250, rescores the candidates in float32 and fuses the dense top 10 with BM25's top 100.

USD per million queries at cpu3g's price, then at the cheapest of cpu3c, cpu3g and cpu3m whose memory for the server's 8 vCPUs, at 10^9 bytes per GB, holds the working set (Cost).

<!-- serving-e2e -->
| Model | Exact nDCG@10 | Encoder | Configuration | Loss on B [95%] | Throughput per vCPU | p50 / p99 / p99.9 at the common rates | RSS | Working set | USD per million queries |
|---|---|---|---|---|---|---|---|---|---|
| BAAI/bge-base-en-v1.5 | 0.4829 | int8 | int8-binary-ef54-d10-b100 | -0.0003 [-0.0095, 0.0089] | 11.6 | 41/s: 22.74 [22.57, 22.81] / 69.39 [68.99, 69.61] / –; 66/s: 24.57 [24.49, 24.93] / 75.99 [74.80, 76.31] / – | 2552 [2533, 2557] MiB | 6778 MiB * | 0.9569 (cpu3g); 0.7176 (cpu3c) |
| Snowflake/snowflake-arctic-embed-m-v1.5 | 0.4927 | int8 | int8-binary-ef49-d10-b100 | 0.0113 [0.0012, 0.0213] above δ | 10.3 | 41/s: 22.40 [22.25, 22.64] / 67.17 [66.55, 70.67] / –; 66/s: 24.62 [24.41, 24.68] / 74.93 [73.72, 75.49] / – | 2489 [2478, 2496] MiB | 6254 MiB | 1.0760 (cpu3g); 0.8070 (cpu3c) |
| mixedbread-ai/mxbai-embed-large-v1 | 0.4919 | int8 | int8-binary-ef21-d10-b100 | 0.0023 [-0.0071, 0.0116] | p99 in process above the SLO: no capacity | 41/s: 56.94 [56.65, 57.72] / 130.59 [129.53, 137.38] / –; 66/s: 87.17 [85.82, 97.23] / 323.84 [285.23, 411.56] / – | 2468 [2447, 2473] MiB | 1908 MiB | – |
| sentence-transformers/all-MiniLM-L6-v2 | 0.4486 | float32 | float32-int8-ef250-d10-b100 | 0.0010 [-0.0065, 0.0085] | 14.7 | 41/s: 20.61 [20.42, 20.78] / 64.03 [63.47, 64.85] / –; 66/s: 21.03 [20.94, 21.22] / 67.14 [66.30, 67.26] / – | 4175 [4161, 4187] MiB | 5898 MiB | 0.7551 (cpu3g); 0.5663 (cpu3c) |
<!-- /serving-e2e -->

#### Headline configurations in R1 and R2

Throughput per vCPU and p99 at the lower common rate. R1 gives the capacity and the median of its runs that count [lowest, highest], three unless one was invalid three times, then with their number. R2 gives the median over the held blocks [the lowest and highest of the pods' medians] and the number of blocks; a block whose configuration has no capacity, one at least the ceiling, or no valid run at the lower rate with a finite p99 is left out of that figure and counted in the cell. R2 minus R1 is the mean over those blocks of the block's figure minus R1's, with the 95% interval of the paired bootstrap of D046, and reads "not resolved" below 10 blocks; the R2 column is a median and the difference a mean, so the two need not subtract to the same number. The interval covers the spread across blocks only: R1 is one round, and its own spread from run to run is not in it. Where R1's figure is flagged, at least the ceiling, infinite or missing, no difference is given.

<!-- serving-headline -->
| Configuration | R1 | R2 | R2 minus R1 |
|---|---|---|---|
| BAAI/bge-base-en-v1.5 e2e int8-binary-ef54-d10-b100 | 11.6; 69.39 [68.99, 69.61] ms | –; – | –; – |
| Snowflake/snowflake-arctic-embed-m-v1.5 e2e int8-binary-ef49-d10-b100 | 10.3; 67.17 [66.55, 70.67] ms | –; – | –; – |
| mixedbread-ai/mxbai-embed-large-v1 e2e int8-binary-ef21-d10-b100 | p99 in process above the SLO: no capacity; 130.59 [129.53, 137.38] ms | –; – | R1 has no capacity; – |
| sentence-transformers/all-MiniLM-L6-v2 e2e float32-int8-ef250-d10-b100 | 14.7; 64.03 [63.47, 64.85] ms | –; – | –; – |
| BAAI/bge-base-en-v1.5 dense float32-float32-ef400 | 143.3; 5.26 [5.16, 5.59] ms | –; – | –; – |
<!-- /serving-headline -->

#### Invalid runs

No run of R1 was invalid three times. The records of six of the 13 working-set runs name major page faults of the server; that run starts with its files dropped from the page cache and is exempt from the rule (Memory).

<!-- serving-invalid -->
| Round | Configuration | Rate | Reason |
|---|---|---|---|
<!-- /serving-invalid -->

## Reranking served

SPEC §7, question 5: the seconds and dollars per query of reranking the hybrid's top k on NQ with a cross-encoder on CPUs (M9). D069 gives the reasons. This protocol and its empty tables were committed before any time of round M9; the times taken on a development VM while the job was written are not results.

### Round M9

- One Runpod cpu3g pod with 8 vCPUs in EU-RO-1, as R1 (D028), without a network volume. `scripts/s4-start.sh` starts it with ROUND=M9, named `rl-s4-M9-until-<deadline>`, and `scripts/s4-pod.sh` runs the job, `scripts/s4-m9.sh`, and carries its results out by the log (CARRY=1) before the pod deletes itself. The image by digest, Go 1.27.3, ONNX Runtime 1.31.1, the two models and the repository's commit are fixed and recorded as in Serving protocol, Machine, and `machine.json` holds the record of `cmd/probe machine` with the vCPU of passes 3 and 4 and its SMT siblings.
- Inputs, fetched on the pod and each checked against its committed SHA-256: NQ (`scripts/data.sh`); step 5's BM25 run and exact BGE-base run of NQ from release study-files (`scripts/step5-runs.sh DIR nq`, a 1.66 GB stream of which 0.35 GB is kept); the hybrid fused from them by `cmd/fuse` with its defaults, as `make hybrid` fuses it, and held to `results/rerank/hybrid.sha256`; the rerankers and ONNX Runtime (`scripts/rerank.sh`, 0.72 GB). No vector is encoded: the hybrid's dense half is step 5's run. They take about 4 GB of container disk with the tools of `scripts/s4-setup.sh`.

### What is timed

- The rerankers and depths of SPEC §4 over the hybrid: MiniLM at k = 10, 20, 50 and 100, and gte at k = 20 (SPEC §4, Reranking, items 1 and 5). A pair is built and scored as SPEC §4 scores it: `internal/rerank`'s tokenizers, the model's ONNX file on ONNX Runtime with one intra-op and one inter-op thread, one pair per call, unpadded (D043).
- A query's time at depth k runs from the start of its first pair to the logit of its k-th, the candidates scored in the first stage's order (SPEC §5): for each, the pair's tokens from the query's and the document's text, then its logit. The texts are in memory before; ordering the k logits, a sort of at most 100 numbers, is not timed. MiniLM runs at k = 100, and its time at k = 10, 20 and 50 is its time to the 10th, 20th and 50th logit: the pairs a rerank at that depth scores, in the same order.
- `cmd/rerank -time` runs one pass. It reads the texts, lets each thread rerank the pass's first query once untimed, then hands the queries out in order, one per free thread. It writes for each query and depth its tokens, its nanoseconds, its thread and its start (`<pass>.tsv`), and a summary (`<pass>.json`): per depth the mean tokens, the mean, p50 and p99 of the times by nearest rank, and the threads over the mean time; the steal of its vCPUs, the cgroup's throttling, the swap in use and its peak RSS.

### Passes

One at a time, in this order, nothing else running:

1. `minilm-all` and 2. `gte-all`: all 3,452 test queries, 8 threads, one on each vCPU: the pod loaded as a server at its capacity.
3. `minilm-one` and 4. `gte-one`: the first 500 test queries by the SHA-256 of their ID (D021's order, all in half A), one thread on one vCPU, the lowest whose SMT sibling is also the pod's; the other vCPUs stay idle. If no vCPU of the pod has its SMT sibling in the pod's set, the two passes run on the pod's lowest vCPU, and `machine.json` and `m9.json` record its siblings outside the pod; a pass on a vCPU with a sibling outside the pod is marked.

Each pass is checked before its times count: every timed query's tokens at each depth equal those of `results/rerank/perquery/nq.hybrid.<reranker>-k<k>.tsv`, and the mean nDCG@10 of the timed queries, reranked by the pass's logits, lies within 0.005 of that file's mean over the same queries, the tolerance of SPEC §4, Reranking, item 13. A pass that fails ends the round with status 3 and none of its times is reported. A pass whose vCPUs' steal over it exceeds 1% of their time, or across which the cgroup's `nr_throttled` or the swap in use rises, is marked, as Noise marks a run, and is not run again; `m9.json` lists each pass's marks. A pass cut by the job's deadline writes no times; the passes before it stand.

### Figures

- One thread alone, passes 3 and 4: the mean, p50 and p99 seconds per query, the latency reranking adds to a query on an idle server with one thread per query.
- 8 vCPUs loaded, passes 1 and 2: the mean, p50 and p99 seconds per query; queries per second on the 8 vCPUs, 8 over the mean time, since each query holds its thread for its time; dollars per 1,000 queries, 1,000 × the mean seconds × the price per vCPU-hour / 3,600, at cpu3g's price read from Runpod's API before the round and stated with the time of reading, and beside it at the cheapest of cpu3c, cpu3g and cpu3m whose memory on 8 vCPUs holds the pass's peak RSS (Serving protocol, Cost). `scripts/s4-m9.sh` writes them into `m9.json`.
- Beside each, the mean tokens per query of its queries and, for the 500, those of all 3,452 (Reranking protocol, Cost).

M9 is done when the four passes have run on one pod and passed their checks, their files and the log that carried them are committed under `results/s4/M9/`, and a command writes the tables below from those files, as `make serving-table` writes R1's.

### Results

Round M9 ran on 2026-12-18 on one cpu3g pod, an AMD EPYC 9654 with 8 vCPUs in 4 SMT pairs (`results/s4/M9/results/machine.json`). Passes 3 and 4 ran on vCPU 36, whose sibling 132 is the pod's. All four passes passed their checks and carry no mark (`results/s4/M9/results/m9.json`). Prices are Runpod's, read at 2026-12-18T07:46:34Z (`results/s4/M9/results/price.json`): 0.04 USD per vCPU-hour for cpu3g and 0.03 for cpu3c. cpu3c's 16 GB on 8 vCPUs holds the largest peak RSS, 2,044 MiB for gte, so cpu3c is the cheapest type for both rerankers.

8 vCPUs loaded, all 3,452 test queries, from `results/s4/M9/results/m9.json` (passes `minilm-all` and `gte-all`, whose records are `minilm-all.tsv` and `gte-all.tsv`).

<!-- rerank-served-loaded -->
| Reranker | k | Tokens per query, mean | Seconds per query, mean | p50 | p99 | Queries per second on 8 vCPUs | USD per 1,000 queries, cpu3g | USD per 1,000 queries, cheapest type |
|---|---|---|---|---|---|---|---|---|
| MiniLM | 10 | 1480.2 | 0.664 | 0.644 | 1.288 | 12.04 | 0.0074 | 0.0055 (cpu3c) |
| MiniLM | 20 | 2993.8 | 1.346 | 1.321 | 2.272 | 5.94 | 0.0150 | 0.0112 (cpu3c) |
| MiniLM | 50 | 7637.9 | 3.443 | 3.401 | 5.386 | 2.32 | 0.0383 | 0.0287 (cpu3c) |
| MiniLM | 100 | 15494.6 | 6.997 | 6.933 | 10.374 | 1.14 | 0.0777 | 0.0583 (cpu3c) |
| gte | 20 | 3032.3 | 12.834 | 12.595 | 20.996 | 0.62 | 0.1426 | 0.1069 (cpu3c) |
<!-- /rerank-served-loaded -->

One thread alone, the first 500 test queries by the SHA-256 of their ID, from `results/s4/M9/results/m9.json` (passes `minilm-one` and `gte-one`, whose records are `minilm-one.tsv` and `gte-one.tsv`); the tokens of all 3,452 are those of the loaded passes.

<!-- rerank-served-one -->
| Reranker | k | Tokens per query, mean, these 500 | all 3,452 | Seconds per query, mean | p50 | p99 |
|---|---|---|---|---|---|---|
| MiniLM | 10 | 1476.4 | 1480.2 | 0.355 | 0.343 | 0.635 |
| MiniLM | 20 | 3016.0 | 2993.8 | 0.726 | 0.709 | 1.152 |
| MiniLM | 50 | 7686.7 | 7637.9 | 1.857 | 1.829 | 2.771 |
| MiniLM | 100 | 15556.9 | 15494.6 | 3.761 | 3.732 | 5.376 |
| gte | 20 | 3051.6 | 3032.3 | 6.807 | 6.616 | 10.825 |
<!-- /rerank-served-one -->

#### What gte's gain costs

The nDCG@10 of each reranked run over all 3,452 test queries, from `results/rerank/perquery/nq.hybrid.<reranker>-k<k>.tsv` as the loaded passes' checks read it (`minilm-all.json`, `gte-all.json`), beside its time alone and its dollars loaded from the tables above.

<!-- rerank-served-value -->
| Reranker | k | nDCG@10 | Seconds per query alone, mean | USD per 1,000 queries, cpu3g | USD per 1,000 queries, cpu3c |
|---|---|---|---|---|---|
| MiniLM | 10 | 0.5466 | 0.355 | 0.0074 | 0.0055 |
| MiniLM | 20 | 0.5752 | 0.726 | 0.0150 | 0.0112 |
| MiniLM | 50 | 0.5828 | 1.857 | 0.0383 | 0.0287 |
| MiniLM | 100 | 0.5803 | 3.761 | 0.0777 | 0.0583 |
| gte | 20 | 0.5952 | 6.807 | 0.1426 | 0.1069 |
<!-- /rerank-served-value -->

gte at k 20 gives the highest nDCG@10 of the five reranked runs in the table, 0.5952, which is 0.0200 [+0.0131, +0.0272] above MiniLM at k 20 (Reranking protocol, Results, Gains). Per query it costs 9.5 times MiniLM at k 20 in dollars and 9.4 times in time alone: 0.1426 against 0.0150 USD per 1,000 queries at cpu3g, and 6.807 s against 0.726 s. Each 0.01 of nDCG@10 that gte adds over MiniLM at k 20 costs 0.064 USD per 1,000 queries at cpu3g. MiniLM's best depth is 50, at 0.5828; gte is 0.0124 above it for 3.7 times its dollars and its time alone. MiniLM at k 100 scores below k 50 for twice the cost.

On NQ, neither reranker's time alone fits the p99 of at most 100 ms that the serving rounds hold end to end (Serving protocol, Runs): on one thread MiniLM at k 20 takes 1.152 s at p99 and gte 10.825 s.

## Reproduce

`make reproduce` downloads the six datasets, builds their BM25 flat and multifield indexes, writes the runs, checks each against its SHA-256 in `results/` and trec_eval, regenerates the BM25 and index-statistics tables, and fails if any differs from the committed text; CI runs it on every push. `make reference` and `make variants` need only the BM25 index and runs. The BGE, HNSW and fusion tables need the model and Pyserini's indexes (`make dense-assets`) and hours of encoding: `make embed dense dense-table`, `make ann ann-table`, `make fuse fusion-table`; `DENSE_DATASETS` defaults to SciFact, NFCorpus and ArguAna, so the six-row tables need it set. The BM25 multifield and reranking tables need NQ, step 5's runs and the two rerankers: RERUN.md lists the steps. `make anchor-build-table` needs only `study/results/`, and a CI test requires its tables to equal what that directory gives. `make serving-table` needs only `results/s4/R1/results/`, and a CI test requires the serving tables to equal what it gives. `make rerank-served-table` needs only `results/s4/M9/results/` and `results/rerank/perquery/`, and a CI test requires the tables of Reranking served to equal what it gives. `make help` lists the targets.

## Limits

- The run checksums hold on amd64; other architectures are not checked.
- The BGE, HNSW and fusion runs depend in their last bits on the CPU (D012), so they are not checksummed. CI checks the BGE results by tolerance, on NFCorpus.
- The reranked runs come from one machine, and their logits depend in the last bits on its CPU (D043); CI checks MiniLM over TREC-COVID's BM25 multifield top 100 by tolerance (SPEC §4, Reranking, item 13).
- Their tables come from one machine. The machine's description and the encoding token counts have no committed source. The encoding and search times are from a shared four-core VM, and no conclusion is drawn from them.
- Bleve's reference runs are not deterministic across index builds (D008; its two builds differ on up to 10,845 run lines, `results/bleve-variants.md`) and are not checked in CI.
- Both rerankers read pairs cut to 512 tokens, below gte's 8,192.
- The anchor build's comparison with Lucene's HNSW is exploratory: the implementations differ and no threshold applies.
- Pyserini's run files were not compared line by line. The comparison covers the published metrics, the queries and qrels, and the index statistics, whose token counts differ from Anserini's by up to 0.0814%.
- The serving figures come from one round on one pod, R1 on an AMD EPYC 9654 in EU-RO-1, so their spread across pods and CPU models is not measured, and no other system is measured beside them.
- The reranking times come from one run of round M9 on one pod, a cpu3g AMD EPYC 9654, so their spread across runs, pods and CPU models is not measured. Reranking is timed on NQ's hybrid only; elsewhere its cost is counted in tokens and model FLOPs. The times alone come from 500 of the 3,452 test queries.
- End to end, at each common rate at least one window held fewer than 10,000 requests, so the tables give no p99.9.
- The working set counts the pages of a configuration's files resident after one window at its lower common rate that started with them dropped from the page cache, readahead included.
- Dollars per million queries assume the server runs at its capacity all the time, at Runpod's prices read at 2026-12-16T03:40:11Z.
