# Task List

Check off each item when it is done. All tests must pass at the end of every milestone.

## M0 Project set-up
- [x] SPEC, DECISIONS, TASKS; the BM25 completion criteria and the benchmark protocol fixed before any result
- [x] go.mod, Makefile, golangci-lint, CI

## M1 Evaluation harness and BM25
- [x] `make data`: download the six BEIR datasets, verify SHA-256, unpack
- [x] Check that the BEIR test queries and qrels equal the copies Pyserini evaluates with
- [x] TREC run files, nDCG@10 and Recall@100; per-query agreement with trec_eval v10.0
- [x] BM25 on Bleve, configured as Pyserini BM25 flat
- [x] Alignment table generated from the run files; run file checksums; CI rerun of all six datasets
- [x] Reference row: Bleve's own BM25

## M2 Dense retrieval, exact search
- [x] BGE-base-en-v1.5 encoder on ONNX Runtime, checked against Anserini's reference query vectors
- [x] Document text and length read off Pyserini's prebuilt vectors; cosines of every document on the three small datasets
- [x] Exact search as Anserini's flat dense search; BGE runs and table against Pyserini's flat and faiss conditions
- [x] FiQA
- [x] TREC-COVID, encoded resumably (D013)

## M3 Approximate search
- [x] HNSW against exact search on the same vectors

## M4 Fusion
- [x] RRF and convex combination over run files, with intervals

## M5 Reranking
- [x] BM25 multifield, title and text as two fields, against Pyserini's BM25 multifield on the six datasets and NQ (D042)
- [x] Cross-encoder reranking on ONNX Runtime, with intervals: MiniLM against BEIR's BM25+CE, MiniLM and gte over the hybrid, the cost in tokens and model FLOPs per query; the time and dollars per query in M9

## M6 Serving: protocol, BM25, HNSW module, server
- [x] SPEC §7, the serving protocol in BENCHMARKS.md and D021 to D028, committed before any serving result
- [x] BM25 with an array accumulator and a top-k heap, then MaxScore; run files byte-identical on the six datasets and on NQ (D035)
- [x] HNSW and vector kernels in a module of their own, from recserve at 35a47a2, with hashes of builds and searches; the M3 tables compared as D024 sets
- [x] `cmd/build`, `cmd/serve` and `cmd/load`; query encoders of the four models; vectors and graphs mapped from files; NFCorpus over HTTP byte-identical to the in-process run; the protocol rehearsed on FiQA
- [x] D021's selection of configurations; the probes, steal time, the cgroup's throttling, pinning to vCPUs and the checks of CPU model, restarts and swap; the rule for a configuration whose p99 in process exceeds its SLO and the groups' common rates; a driver that runs a round's configurations interleaved, with the capacity search in it or hooks in cmd/load; the working-set run; rehearsed on FiQA before R0 (D049 to D051; run in R0 and R1, D062 and D065)
- [x] Calibration round R0 on a CPU pod; the protocol confirmed or amended before R1
- [x] NQ vectors of the four models, their hashes compared with the study's; the serving encoders' cosines (G1, D063: all 16 hashes equal, `results/s4/G1/results/g1.json`; the cosines in R1, D065)

## M7 Codes and kernels
- [x] int8 and binary codes over the float32 graph, rescored in float32; the exact top k at ef equal to the number of documents
- [x] int8 query encoders

## M8 Measurement
- [x] R1: this system on NQ
- [ ] The exact score with vec.Dot where it rounds as the sequential sum (dfbf832, reverted in d1aa07b), on a machine with the vectors: every step-5 dense hash of the six datasets and NQ unchanged
- [ ] AVX-512, VNNI and prefetch kernels where a profile on NQ calls for them, each equal to its Go reference
- [ ] R2: Lucene, faiss and Qdrant, beside the configurations of this system they are compared with (not run: replaced by the release gate, D066)
- [x] Every serving table written from committed result files; invalid runs listed
- [x] README: a Serving section with the headline table and its limits
- [x] A release gate: `cmd/gate` compares a candidate run with a baseline run query by query and fails a candidate that loses queries a higher mean hides (D066)

## M9 Reranking, served
- [x] Its protocol, committed before any result: BENCHMARKS.md, Reranking served, `cmd/rerank -time` and round M9's job, `scripts/s4-m9.sh` (D069)
- [ ] Round M9: the time and dollars per query of a cross-encoder on ONNX Runtime over the hybrid top k on NQ (SPEC §7, question 5)
