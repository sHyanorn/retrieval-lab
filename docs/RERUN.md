# Rerun

Every step of the rerun, from the README as of commit d5b2302.

Needs Go 1.27.3, git, make, curl, unzip and a C compiler (for trec_eval). Data, indexes and run files go to `DATA` (default `../retrieval-lab-data`, about 2.1 GB), outside the repository.

```bash
make reproduce
```

This downloads the six BEIR datasets and checks them against `scripts/data.sha256`, builds two indexes per dataset, writes the BM25 run files, flat and multifield, checks each against its SHA-256 in `results/` and its per-query metrics against trec_eval v10.0 built from source, and regenerates the tables in `docs/BENCHMARKS.md`; it fails if anything differs from the committed files. CI runs it on every push; it takes a few minutes on four cores.

One dataset, SciFact here, takes the four commands of the [README](../README.md#run-it). `bin/bm25` builds the index if it is not there and uses it again if it is. When `corpus.jsonl` has changed since, or the build was interrupted, it exits with 1, leaves an earlier run file as it was and is not followed by `bin/eval`; delete the index directory and run the commands again.

The dense runs need ONNX Runtime and the model, which `make dense-assets` downloads with Pyserini's indexes for the vector comparison; `make embed dense dense-table` then encodes the corpora of `DENSE_DATASETS` (from 9 minutes for NFCorpus to 4.4 hours for TREC-COVID on four cores; an interrupted encoding resumes when rerun), writes and checks the runs and the tables. Their exact values depend on the CPU (D012). The dense steps download and load ONNX Runtime's linux-x64 build only.

`make ann ann-table` builds the HNSW graphs over the vectors of `DENSE_DATASETS`, writes and checks their runs and times the searches, and writes the HNSW tables. `make fuse fusion-table` fuses the BM25 and BGE runs of `DENSE_DATASETS`, checks the fused runs and writes the fusion tables.

BM25 multifield and reranking cover the six datasets and NQ and fill `DATA` with about 7.5 GB:

```bash
make reproduce
make rerank-assets rerank-check
make multifield-nq step5-runs hybrid
make rerank-minilm rerank-gte
make rerank-table
```

`make reproduce` writes the BM25 flat runs that the hybrid fuses and the BM25 multifield runs, ArguAna's keep-self run included (`KEEP_SELF`). `make rerank-assets` downloads the two rerankers and ONNX Runtime (about 720 MB, checked against `scripts/rerank.sha256`). `make rerank-check`, run before the reranks rewrite `results/rerank/perquery`, reranks TREC-COVID's BM25 multifield top 100 again and fails if its nDCG@10 is more than 0.005 from the committed one, as CI does. `make multifield-nq` downloads NQ, indexes it as BM25 multifield and checks its run against `results/bm25-multifield.sha256` and trec_eval, in about 16 CPU minutes and 1 GB of memory. `make step5-runs` streams the study's step-5 runs (1.66 GB) and keeps BGE-base's seven exact runs and NQ's BM25 run, checked against `results/step5/runs.sha256`; `make hybrid` fuses each dataset's BM25 and BGE-base runs by RRF and checks the seven hybrids against `results/rerank/hybrid.sha256` and trec_eval. `make rerank-minilm` and `make rerank-gte` check each first-stage run against its SHA-256 and score 1,068,233 pairs with MiniLM and 143,580 with gte, about 24 thread-hours each on the machine these results come from. They score `THREADS` pairs at a time (default 2). When the file named by `STOP` exists, a rerank stops at a whole line of its score file with exit status 3, and running it again resumes from there. They write the reranked runs into `RUNS`, check each against trec_eval, and write the per-query files with their manifests into `results/rerank/perquery`. Logits differ in their last bits from one CPU to another (D043), so a rerun on another machine can change these files slightly. `make rerank-table` writes the BM25 multifield and reranking tables into `docs/BENCHMARKS.md` from those files alone, and refuses a file that its manifest does not name.

`encode/encode.py` encodes a BEIR dataset with one of the eight models of the study in [`docs/PREREGISTRATION.md`](PREREGISTRATION.md), on sentence-transformers and PyTorch at the versions of `encode/requirements.txt` (torch first, from PyTorch's CPU or CUDA index): `python encode/encode.py --model ID --data DIR --out DIR [--limit N] [--device cuda]`. It writes the layout of `cmd/embed`, with the test queries' vectors under `queries`; an interrupted encoding resumes when rerun with the same settings.

`go run ./cmd/study collect -in DIR` reads the per-query measures that `cmd/eval -per-query` writes for every run of the study, laid out as `DIR/<model>/<dataset>/{exact.tsv, m16-efc200-s<seed>/ef<ef>.tsv, rrf-exact.tsv, rrf-s<seed>-ef100.tsv, ...}`, and writes into `study/results/` the means of every cell of the grid, the recall selections of every build and the per-query measures of the points the readings use. `go run ./cmd/study tables` computes the readings from those files alone and writes them into `docs/STUDY.md`.

The release [study-files](https://github.com/sHyanorn/retrieval-lab/releases/tag/study-files) holds files of the study's network volume that the repository keeps only as checksums: the per-query files of 28,088 HNSW runs and 640 fused runs, and the run files of the exact and BM25 runs.

Step 6's job (`step6/job.py`) stops unless the code of step 2 equals bd072df's, which it no longer does once the serving stage changes that code (D023). Step 6 reruns from a checkout of 9195dc3, whose code of step 2 is bd072df's, as CI's step-6 job runs it. That checkout's `scripts/dense.sh` downloads an ONNX Runtime release asset that is gone. After the checkout, take `scripts/dense.sh` and `scripts/dense.sha256` from main, run `make dense-assets`, and link `DATA/dense/onnxruntime-linux-x64-1.31.1/lib/libonnxruntime.so.1.31.1` to the library it unpacks at `DATA/dense/onnxruntime-1.31.1/onnxruntime/capi/libonnxruntime.so.1.31.1`, as CI's step-6 job does.

`make help` lists the steps, which also run on their own; `DATASETS="scifact nfcorpus"` limits `data`, `bm25` and `check` to some datasets. `make reproduce`, `make table` and `make reference` tabulate all six datasets and fail without the runs of all six. `make reference` ranks with Bleve's own BM25 and writes the reference table.
