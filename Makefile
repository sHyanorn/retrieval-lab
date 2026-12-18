GO       ?= go
DATA     ?= ../retrieval-lab-data
RUNS     ?= $(DATA)/runs
DATASETS ?= scifact nfcorpus arguana scidocs fiqa trec-covid
STEP5_BM25 ?= quora nq
KEEP_SELF ?= arguana
STEP5    ?= $(DATA)/step5
RERANK_DATASETS ?= scifact nfcorpus arguana scidocs fiqa trec-covid nq
RERANK   ?= $(DATA)/rerank
RERANK_ORT = $(RERANK)/onnxruntime-1.31.1/onnxruntime/capi/libonnxruntime.so.1.31.1
PERQUERY ?= results/rerank/perquery
THREADS  ?= 2
STOP     ?=
TREC_EVAL = $(DATA)/trec_eval/trec_eval
DENSE    ?= $(DATA)/dense
DENSE_DATASETS ?= scifact nfcorpus arguana
VARIANTS ?= sqrt-tf avgdl idf-twice coord k1 exact-length bleve-length all-docs all
ORT_LIB   = $(DENSE)/onnxruntime-1.31.1/onnxruntime/capi/libonnxruntime.so.1.31.1
PYTHON   ?= python3
R1        = results/s4/R1/results
M9        = results/s4/M9/results

.DEFAULT_GOAL := help
.PHONY: help build test lint fmt data trec-eval bm25 bm25-step5 check multifield multifield-nq multifield-check step5-runs hybrid rerank-assets rerank-minilm rerank-gte rerank-check rerank-table table reproduce reference variants dense-assets serve-assets int8-assets embed dense dense-table dense-check serve-check ann ann-table fuse fusion-table anchor-build-table serving-table rerank-served-table

help: ## Show available targets
	@awk -F':.*## ' '/^[a-z0-9-]+:.*## / {printf "  %-10s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

build: ## Build all commands into bin/
	$(GO) build -o bin/ ./cmd/...

test: ## Run all tests with the race detector
	$(GO) test -race ./...

lint: ## Run golangci-lint
	golangci-lint run ./...

fmt: ## Format code
	golangci-lint fmt ./...

data: ## Download, verify and unpack DATASETS into DATA
	scripts/data.sh $(DATA) $(DATASETS)

trec-eval: ## Build trec_eval v10.0 into DATA/trec_eval, used only to check cmd/eval
	scripts/trec_eval.sh $(DATA)/trec_eval

bm25: build ## Index DATASETS afresh into DATA/index and write their BM25 runs into RUNS, with MaxScore and with the array accumulator (D023), and their index statistics
	mkdir -p $(RUNS)
	for d in $(DATASETS); do \
		rm -rf $(DATA)/index/$$d && \
		bin/bm25 -data $(DATA)/$$d -index $(DATA)/index/$$d -run $(RUNS)/$$d.run >$(RUNS)/$$d.stats.json && \
		bin/bm25 -data $(DATA)/$$d -index $(DATA)/index/$$d -run $(RUNS)/$$d.exhaustive.run -exhaustive >/dev/null || exit 1; \
	done

bm25-step5: build ## Download STEP5_BM25 into DATA, index them afresh, write their BM25 runs with both evaluations and check them against step 5's in results/step5/runs.sha256
	scripts/data.sh $(DATA) $(STEP5_BM25)
	mkdir -p $(RUNS)
	for d in $(STEP5_BM25); do \
		rm -rf $(DATA)/index/$$d && \
		bin/bm25 -data $(DATA)/$$d -index $(DATA)/index/$$d -run $(RUNS)/$$d.run >$(RUNS)/$$d.stats.json && \
		bin/bm25 -data $(DATA)/$$d -index $(DATA)/index/$$d -run $(RUNS)/$$d.exhaustive.run -exhaustive >/dev/null && \
		grep " runs/bm25/$$d.run$$" results/step5/runs.sha256 | sed 's| runs/bm25/| |' | (cd $(RUNS) && sha256sum -c -) && \
		grep " runs/bm25/$$d.run$$" results/step5/runs.sha256 | sed 's| runs/bm25/\(.*\)\.run$$| \1.exhaustive.run|' | (cd $(RUNS) && sha256sum -c -) || exit 1; \
	done

check: build trec-eval ## Check each run of DATASETS: the SHA-256 of both evaluations' runs against results/bm25-flat.sha256, the metrics against trec_eval
	for d in $(DATASETS); do \
		grep " $$d.run$$" results/bm25-flat.sha256 | (cd $(RUNS) && sha256sum -c -) && \
		grep " $$d.run$$" results/bm25-flat.sha256 | sed 's/\.run$$/.exhaustive.run/' | (cd $(RUNS) && sha256sum -c -) && \
		scripts/check-eval.sh $(TREC_EVAL) bin/eval $(DATA)/$$d $(RUNS)/$$d.run || exit 1; \
	done

multifield: build ## Index DATASETS afresh as BM25 multifield into DATA/index-multifield and write their runs into RUNS (<dataset>.multifield.run) and index statistics; for those also in KEEP_SELF, also the run that keeps each query's own document (<dataset>.multifield-keepself.run)
	mkdir -p $(RUNS)
	for d in $(DATASETS); do \
		rm -rf $(DATA)/index-multifield/$$d && \
		bin/bm25 -multifield -data $(DATA)/$$d -index $(DATA)/index-multifield/$$d -run $(RUNS)/$$d.multifield.run >$(RUNS)/$$d.multifield.stats.json || exit 1; \
		case " $(KEEP_SELF) " in *" $$d "*) \
			bin/bm25 -multifield -keep-self -data $(DATA)/$$d -index $(DATA)/index-multifield/$$d -run $(RUNS)/$$d.multifield-keepself.run >/dev/null || exit 1;; \
		esac; \
	done

multifield-check: build trec-eval ## Check each multifield run of DATASETS, and each keep-self run of those in KEEP_SELF: the SHA-256 against results/bm25-multifield.sha256, the metrics against trec_eval
	for d in $(DATASETS); do \
		runs=$$d.multifield.run; \
		case " $(KEEP_SELF) " in *" $$d "*) runs="$$runs $$d.multifield-keepself.run";; esac; \
		for r in $$runs; do \
			grep " $$r$$" results/bm25-multifield.sha256 | (cd $(RUNS) && sha256sum -c -) && \
			scripts/check-eval.sh $(TREC_EVAL) bin/eval $(DATA)/$$d $(RUNS)/$$r || exit 1; \
		done; \
	done

multifield-nq: build trec-eval ## Download NQ into DATA, index it afresh as BM25 multifield, write its run and check it against results/bm25-multifield.sha256 and trec_eval (about 16 CPU minutes and 1 GB of memory)
	$(MAKE) data multifield multifield-check DATASETS=nq KEEP_SELF=

step5-runs: ## Stream the study's step-5 runs (1.66 GB) and keep BGE-base's seven exact runs and NQ's BM25 run in STEP5, checked against results/step5/runs.sha256
	scripts/step5-runs.sh $(STEP5)

hybrid: build trec-eval ## Fuse each of RERANK_DATASETS' BM25 flat run in RUNS (NQ's from STEP5) with its exact BGE-base run in STEP5 by RRF into RUNS/<dataset>.hybrid.run (D041), and check it against results/rerank/hybrid.sha256 and trec_eval
	for d in $(RERANK_DATASETS); do \
		bm=$(RUNS)/$$d.run; [ $$d != nq ] || bm=$(STEP5)/runs/bm25/nq.run; \
		bin/fuse -bm25 $$bm -bge $(STEP5)/runs/BAAI_bge-base-en-v1.5/$$d.run -rrf $(RUNS)/$$d.hybrid.run -norm $(RUNS)/$$d.hybrid-normalize.run && \
		grep " $$d.hybrid.run$$" results/rerank/hybrid.sha256 | (cd $(RUNS) && sha256sum -c -) && \
		scripts/check-eval.sh $(TREC_EVAL) bin/eval $(DATA)/$$d $(RUNS)/$$d.hybrid.run || exit 1; \
	done

rerank-assets: ## Download the two rerankers' ONNX models and tokenizers and ONNX Runtime into RERANK, checked against scripts/rerank.sha256
	scripts/rerank.sh $(RERANK)

rerank-minilm: build trec-eval rerank-assets ## Rerank with MiniLM the top 100 of each of RERANK_DATASETS' BM25 multifield run and hybrid in RUNS, and of the keep-self run of those in KEEP_SELF; THREADS pairs at a time, resumable, stopping when the file STOP exists; runs into RUNS, per-query files into PERQUERY
	for d in $(RERANK_DATASETS); do \
		ks=; case " $(KEEP_SELF) " in *" $$d "*) ks="-first $(RUNS)/$$d.multifield-keepself.run@100";; esac; \
		bin/rerank -model cross-encoder/ms-marco-MiniLM-L6-v2 -assets $(RERANK) -ort $(RERANK_ORT) -data $(DATA)/$$d \
			-sums results/bm25-multifield.sha256 -sums results/rerank/hybrid.sha256 \
			-first $(RUNS)/$$d.multifield.run@100 -first $(RUNS)/$$d.hybrid.run@10,20,50,100 $$ks \
			-scores $(RERANK)/$$d.minilm.scores -out $(RUNS) -perquery $(PERQUERY) -threads $(THREADS) -stop "$(STOP)" || exit $$?; \
		for r in $(RUNS)/$$d.*.minilm-k*.run; do scripts/check-eval.sh $(TREC_EVAL) bin/eval $(DATA)/$$d $$r || exit 1; done; \
	done

rerank-gte: build trec-eval rerank-assets ## Rerank with gte the top 20 of each of RERANK_DATASETS' hybrid in RUNS, as rerank-minilm does
	for d in $(RERANK_DATASETS); do \
		bin/rerank -model Alibaba-NLP/gte-reranker-modernbert-base -assets $(RERANK) -ort $(RERANK_ORT) -data $(DATA)/$$d \
			-sums results/rerank/hybrid.sha256 -first $(RUNS)/$$d.hybrid.run@20 \
			-scores $(RERANK)/$$d.gte.scores -out $(RUNS) -perquery $(PERQUERY) -threads $(THREADS) -stop "$(STOP)" || exit $$?; \
		scripts/check-eval.sh $(TREC_EVAL) bin/eval $(DATA)/$$d $(RUNS)/$$d.hybrid.gte-k20.run || exit 1; \
	done

rerank-check: build ## Rerank with MiniLM the top 100 of TREC-COVID's BM25 multifield run in RUNS afresh; fails if its nDCG@10 is more than 0.005 from the one in PERQUERY (SPEC §4, Reranking, item 13)
	rm -rf $(RERANK)/check
	bin/rerank -model cross-encoder/ms-marco-MiniLM-L6-v2 -assets $(RERANK) -ort $(RERANK_ORT) -data $(DATA)/trec-covid \
		-sums results/bm25-multifield.sha256 -first $(RUNS)/trec-covid.multifield.run@100 \
		-scores $(RERANK)/check/trec-covid.minilm.scores -out $(RERANK)/check -perquery $(RERANK)/check -threads $(THREADS)
	awk -F'\t' 'FNR == 1 { f++; next } { s[f] += $$2; n[f]++ } END { d = s[1] / n[1] - s[2] / n[2]; printf "nDCG@10 %.4f, committed %.4f\n", s[1] / n[1], s[2] / n[2]; exit (d > 0.005 || d < -0.005) }' \
		$(RERANK)/check/trec-covid.multifield.minilm-k100.tsv $(PERQUERY)/trec-covid.multifield.minilm-k100.tsv

rerank-table: build ## Write the BM25 multifield and reranking tables into docs/BENCHMARKS.md from the per-query files in PERQUERY
	bin/table -rerank -anchors results/anchors-rerank.tsv -runs $(PERQUERY)

table: build ## Write the BM25 and index statistics tables into docs/BENCHMARKS.md from the runs of all six datasets
	bin/table -data $(DATA) -runs $(RUNS)

reproduce: data bm25 check multifield multifield-check table ## Download, index, rank, check and tabulate all six, BM25 flat and multifield; fails if a table differs from the committed one
	git diff --exit-code docs/BENCHMARKS.md

reference: build ## Rank DATASETS with Bleve's own BM25 on two fresh builds each and write the reference table
	mkdir -p $(RUNS)
	for b in 1 2; do for d in $(DATASETS); do \
		rm -rf $(DATA)/index-reference/$$d && \
		bin/bm25 -data $(DATA)/$$d -index $(DATA)/index-reference/$$d -run $(RUNS)/$$d.bleve$$b.run -bleve-scoring >/dev/null || exit 1; \
	done; done
	bin/table -reference -data $(DATA) -runs $(RUNS)

variants: build ## Rank DATASETS on the indexes of bm25 with cmd/variants, first with no switch (checked against results/bm25-flat.sha256), then with each of Bleve's BM25 differences, and write results/bleve-variants.md and its nDCG@10 table in docs/BENCHMARKS.md (after bm25 and reference)
	for d in $(DATASETS); do \
		bin/variants -data $(DATA)/$$d -index $(DATA)/index/$$d -run $(RUNS)/$$d.port.run >/dev/null && \
		grep " $$d.run$$" results/bm25-flat.sha256 | sed 's/run$$/port.run/' | (cd $(RUNS) && sha256sum -c -) || exit 1; \
		for v in $(VARIANTS); do \
			bin/variants -data $(DATA)/$$d -index $(DATA)/index/$$d -run $(RUNS)/$$d.$$v.run -variant $$v >$(RUNS)/$$d.$$v.json || exit 1; \
		done; \
	done
	bin/table -variants -data $(DATA) -runs $(RUNS)

dense-assets: ## Download the BGE model, tokenizer, ONNX Runtime and Pyserini's indexes of DENSE_DATASETS into DENSE
	scripts/dense.sh $(DENSE) $(DENSE_DATASETS)

serve-assets: ## Download what dense-assets does and the ONNX models and tokenizers of the other three serving encoders (D030) into DENSE
	SERVING=1 scripts/dense.sh $(DENSE) $(DENSE_DATASETS)

int8-assets: serve-assets ## Put the int8 serving encoders (D039) into DENSE: two downloaded, two quantized with PYTHON, a Python with encode/quantize-requirements.txt
	PYTHON=$(PYTHON) scripts/int8.sh $(DENSE)

embed: build dense-assets ## Encode the corpora of DENSE_DATASETS into DENSE/vectors (9 minutes to 4.4 hours each on four cores; resumes an interrupted run)
	mkdir -p $(RUNS)
	for d in $(DENSE_DATASETS); do \
		bin/embed -data $(DATA)/$$d -out $(DENSE)/vectors/$$d -model $(DENSE) -ort $(ORT_LIB) >$(RUNS)/$$d.embed.json || exit 1; \
	done

dense: build ## Write the BGE runs of DENSE_DATASETS into RUNS and check their metrics against trec_eval
	for d in $(DENSE_DATASETS); do \
		bin/dense -data $(DATA)/$$d -vectors $(DENSE)/vectors/$$d -model $(DENSE) -ort $(ORT_LIB) -run $(RUNS)/$$d.bge.run && \
		scripts/check-eval.sh $(TREC_EVAL) bin/eval $(DATA)/$$d $(RUNS)/$$d.bge.run || exit 1; \
	done

dense-table: build ## Write the BGE tables into docs/BENCHMARKS.md from RUNS and DENSE
	bin/table -dense -anchors results/anchors-bge.tsv -data $(DATA) -runs $(RUNS) -vectors $(DENSE)/vectors -prebuilt $(DENSE)/prebuilt

dense-check: build ## Fail if a BGE run of RUNS is more than 0.005 from its anchor or a vector's cosine to Pyserini's is below 0.9999
	bin/table -dense -check -anchors results/anchors-bge.tsv -data $(DATA) -runs $(RUNS) -vectors $(DENSE)/vectors -prebuilt $(DENSE)/prebuilt

serve-check: build ## Serve NFCorpus with BGE-base from DENSE/vectors (after embed) and fail if a run over HTTP differs from the run in process
	scripts/serve-check.sh $(DATA) $(DENSE) $(DATA)/serve-check

ann: build ## Write the exact and HNSW runs of DENSE_DATASETS into RUNS, time the searches and check every run against trec_eval
	for d in $(DENSE_DATASETS); do \
		bin/dense -data $(DATA)/$$d -vectors $(DENSE)/vectors/$$d -model $(DENSE) -ort $(ORT_LIB) -run $(RUNS)/$$d.bge.run -ann $(RUNS)/$$d.bge-hnsw >$(RUNS)/$$d.ann.json || exit 1; \
		for r in $(RUNS)/$$d.bge.run $(RUNS)/$$d.bge-hnsw-ef*.run; do \
			scripts/check-eval.sh $(TREC_EVAL) bin/eval $(DATA)/$$d $$r || exit 1; \
		done; \
	done

ann-table: build ## Write the HNSW tables into docs/BENCHMARKS.md from RUNS
	bin/table -ann -anchors results/anchors-bge.tsv -data $(DATA) -runs $(RUNS)

fuse: build ## Fuse the BM25 and BGE runs of DENSE_DATASETS in RUNS, RRF and Normalize, and check the fused runs against trec_eval
	for d in $(DENSE_DATASETS); do \
		bin/fuse -bm25 $(RUNS)/$$d.run -bge $(RUNS)/$$d.bge.run -rrf $(RUNS)/$$d.rrf.run -norm $(RUNS)/$$d.norm.run && \
		scripts/check-eval.sh $(TREC_EVAL) bin/eval $(DATA)/$$d $(RUNS)/$$d.rrf.run && \
		scripts/check-eval.sh $(TREC_EVAL) bin/eval $(DATA)/$$d $(RUNS)/$$d.norm.run || exit 1; \
	done

fusion-table: build ## Write the fusion tables into docs/BENCHMARKS.md from RUNS
	bin/table -fusion -anchors results/anchors-fusion.tsv -data $(DATA) -runs $(RUNS)

anchor-build-table: build ## Write the tables of the study's anchor build into docs/BENCHMARKS.md from study/results
	bin/table -anchor-build -anchors results/anchors-hnsw.tsv -data study/results

serving-table: build ## Write the serving tables into docs/BENCHMARKS.md from round R1's files in results/s4/R1/results
	bin/table -serving -round R1=$(R1)/drive/r1 -sel $(R1)/sel -price $(R1)/price.json -builds $(R1)/build

rerank-served-table: build ## Write the tables of Reranking served into docs/BENCHMARKS.md from round M9's files in results/s4/M9/results and the per-query files in PERQUERY
	bin/table -rerank-served -m9 $(M9) -runs $(PERQUERY)
