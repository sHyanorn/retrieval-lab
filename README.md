# retrieval-lab

[![CI](https://github.com/sHyanorn/retrieval-lab/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/sHyanorn/retrieval-lab/actions/workflows/ci.yml?query=branch%3Amain)

**`gate` decides whether a new version of your search may go live.** Give it what the old and the new search found for the same queries, whose right answers you know. It compares the two query by query, and passes the new one, fails it, or says that your queries cannot tell. It reads the results of any search engine, for teams that change an engine, an index or an embedding model.

**It lets improvements through.** Of 180 candidates from this repository's own runs that are significantly better on average, the gate blocks 1. A rule that fails a candidate for one query that loses 0.5, on a score from 0 to 1, blocks [109](docs/GATE.md#rules).

**It does not pass what the queries cannot judge.** With 100 queries, a candidate more than 5% worse passes in 1.0% of tries on Wayfair's product searches and 0.6% on Amazon's, and one more than 5% better in 98% and [86%](docs/GATE.md#how-often-each-verdict-comes). Wayfair's had no part in the making of the rule.

The repository also holds [a study of hybrid search and HNSW](#study-hybrid-search-and-hnsw): hybrid search did not beat a good embedding model alone.

## Try the gate

Go 1.27.3 or later installs it into `$(go env GOPATH)/bin`. Without Go, take a [binary](docs/GATE.md#install).

```bash
go install github.com/sHyanorn/retrieval-lab/cmd/gate@gate-v0.8.0
```

This makes up 40 queries, their right answers, and what the serving search and its candidate found, in bash or zsh:

```bash
top2() { echo "q$q Q0 $1 1 2 x"; echo "q$q Q0 $2 2 1 x"; }
for q in {1..40}; do echo "q$q 0 right 1"; echo "q$q 0 wrong 0"; echo "q$q 0 off 0"; done > qrels.txt
for q in {1..40}; do [ $q -le 15 ] && top2 right wrong || top2 wrong right; done > serving.run
for q in {1..40}; do [ $q -le 8 ] && top2 wrong off || top2 right wrong; done > candidate.run
gate -qrels qrels.txt -baseline serving.run -candidate candidate.run -out report.json
```

```text
gate: 40 queries, nDCG@10 0.7693 to 0.8000, change +0.0307 [-0.1420, +0.2033]; 25 better, 7 equal, 8 worse, 8 worse by at least 0.5, 0 better by at least 0.5
gate: unjudged share of the top 10: baseline 0.0000, candidate 0.0000
gate: on judged documents only: nDCG@10 0.7693 to 0.8000, change +0.0307 [-0.1420, +0.2033]
gate: sign test of the 8 queries worse by at least 0.5 against the 0 better by as much: p 0.00391, at most 0.025
gate: worst queries: q1 1.0000 to 0.0000, q2 1.0000 to 0.0000, q3 1.0000 to 0.0000, q4 1.0000 to 0.0000, q5 1.0000 to 0.0000
gate: q1: relevant documents that fell: right from place 1 to none
gate: q2: relevant documents that fell: right from place 1 to none
gate: q3: relevant documents that fell: right from place 1 to none
gate: q4: relevant documents that fell: right from place 1 to none
gate: q5: relevant documents that fell: right from place 1 to none
gate: fail: searches that got much worse: 8, against 0 that got much better; each lost or gained at least 0.5 on nDCG@10's scale from 0 to 1 (sign test, p 0.00391, at most 0.025)
```

The average rises and 25 queries get better, and the candidate still fails: 8 queries lost their right answer, and none gained as much. nDCG@10 scores a query's first ten results from 0 to 1. The brackets hold the 95% interval of the change.

Write 5 or 4 in place of 8, for as many queries that lose their answer, and the last line becomes one of these:

```text
gate: cannot tell: the average search changed by +0.1057, the 95% interval reaches down to -0.0388, and a loss of at most 0.0385 is accepted (5% of 0.7693, the default of -max-loss); about 41 more judged queries like these would settle it either way
gate: pass: the average search changed by +0.1307, the 95% interval reaches down to -0.0021, and a loss of at most 0.0385 is accepted (5% of 0.7693, the default of -max-loss)
```

## Gate your own search

Replace the three files with your own. They are text in the TREC format, or JSON such as `{"q1": {"doc7": 12.3}}`:

| File | A line | Its columns |
|---|---|---|
| `qrels.txt`, the judged answers | `q1 0 doc7 1` | query, 0, document, grade |
| `serving.run`, `candidate.run`, the results | `q1 Q0 doc7 1 12.3 x` | query, Q0, document, rank, score (higher is better), any name |

It also reads the [answers of Elasticsearch](docs/OWN-DATA.md#convert-a-json-or-csv-file), and a script there converts CSV. Without judged answers, [make them in a browser](docs/OWN-DATA.md#start-without-judgements) from the two results. In [CI](docs/GATE.md#in-ci), `uses: sHyanorn/retrieval-lab@gate-v0.8.0` runs the gate. Its exit status is its verdict:

| Exit status | Verdict | What it means |
|---|---|---|
| 0 | pass | No rule below fails the candidate, and the queries show that the average loses at most 5% of the serving run's |
| 2 | fail | One of the rules below fails it |
| 3 | cannot tell | It may lose more than 5%. Judge more documents or queries: the line says which, and how many |
| 1 | | An error |

**Judge 100 queries or more.** With 25, `cannot tell` is the [most common verdict](docs/GATE.md#how-often-each-verdict-comes). Say what loss you accept with `-max-loss`, such as `-max-loss 3%` or `-max-loss 0.02`.

**For RAG, or a first stage before a reranker,** add `-metric recall@20`, with the number of passages that go into the prompt in place of 20. The gate then judges whether the right passages are among them, whatever their place. A query counts as lost when none of its right passages is left among them. Where the Recall of the search that serves is below 0.7, judge more than 100 queries: [70 divided by it](docs/GATE.md#recall-in-place-of-ndcg). [Make the judged file](docs/OWN-DATA.md#judge-a-list-of-questions-with-answers) from your questions and their answers.

The candidate fails when one of these holds:

- **Too many queries break.** Those that lose 0.5 or more of their nDCG@10 significantly outnumber those that gain as much (sign test, p at most 0.025).
- **The average falls.** The 95% interval of its change lies below 0, or with `-max-loss` below that loss.
- **A query was not run,** though it scored 0.5 or more in the serving run. One for which the search [found nothing](docs/GATE.md#rules) scores 0.
- **A query that must not break does.** One you list with `-must` loses every relevant document from its top 10.
- **A group breaks** by one of the first two rules. Name your groups with `-groups`, such as part numbers or questions: a group can break unseen while all other queries improve.

Three things to watch:

- **Up to five broken queries can pass.** List those that matter with `-must`, or allow none with `-max-drops 0`, which also blocks many good candidates.
- **Documents that nobody judged** count as not relevant, so a new engine can lose for finding good ones. Where the serving search's own results are judged, the good and the bad, such a loss gets `cannot tell`, and the report [lists the documents to judge](docs/GATE.md#documents-that-nobody-has-judged).
- **A rebuilt approximate index** moves queries by itself. Give the runs of three rebuilds, with other seeds, as further `-baseline` flags to [allow for it](docs/GATE.md#rebuilds-of-an-approximate-index).

[GATE.md](docs/GATE.md) has every rule, flag and error, and how to read the output.

## Study: hybrid search and HNSW

**Hybrid search did not beat the embedding model BGE-base alone on any of seven public datasets.** The hybrid fuses BGE-base's ranking with BM25's. It scored lower on NQ, FiQA, ArguAna and SCIDOCS, and the other three show no significant difference.

**With a reranker it did, for seconds of CPU time.** gte over the hybrid's first 20 results beat BGE-base alone on five of the seven and lost on SCIDOCS. The smaller MiniLM beat it on NQ only and lost on four. On NQ:

| Search | nDCG@10 | Added seconds per query, one CPU thread |
|---|---|---|
| BGE-base alone, exact search | 0.5412 | |
| Hybrid | 0.4829 | |
| Hybrid, first 20 reranked by MiniLM | 0.5752 | 0.726 |
| Hybrid, first 20 reranked by gte | 0.5952 | 6.807 |

**HNSW, the approximate index, costs quality, and one setting does not cost every model the same.** `ef` is how many candidates a search keeps: a higher one finds more and is slower. At `ef` 40, eight embedding models lost 0.0040 to 0.0193 of nDCG@10 on average, against exact search. With `ef` set so that each index finds 95% of the exact top 10, all eight lost about the same on six datasets, 0.0101 to 0.0120, and kept the order that exact search gives them. So set `ef` for each model by what its index finds.

- **A rebuild of the graph changes results too.** nDCG@10 moved by 0.005 or more in 15 of 49 pairs of a model and a dataset, by up to 0.0203.
- **Fusion with BM25 hides little of the loss:** 24% of it, at `ef` 100.
- **The parts match published numbers.** On six datasets BM25 equals Pyserini's nDCG@10 to four decimals, exact search is within 0.0006 and fusion within 0.005.

[BENCHMARKS.md](docs/BENCHMARKS.md) has every table, and [what serving costs](docs/BENCHMARKS.md#end-to-end-r1). [STUDY.md](docs/STUDY.md) has the tests on HNSW, whose criteria were [fixed first](docs/PREREGISTRATION.md).

### Run it

This downloads the dataset SciFact, ranks it with BM25 and scores the run. It needs Go 1.27.3, git, make, curl, unzip and a C compiler:

```bash
git clone https://github.com/sHyanorn/retrieval-lab && cd retrieval-lab
make data DATASETS=scifact &&
make build &&
bin/bm25 -data ../retrieval-lab-data/scifact -index ../retrieval-lab-data/scifact-index -run ../retrieval-lab-data/scifact.run &&
bin/eval -data ../retrieval-lab-data/scifact -run ../retrieval-lab-data/scifact.run
```

The last two lines are the means, Recall@100 0.9253 and nDCG@10 0.6789. `make reproduce` repeats the BM25 results of all six datasets, as CI does on every push. [RERUN.md](docs/RERUN.md) has the other steps, and [OWN-DATA.md](docs/OWN-DATA.md#run-the-pipeline-on-your-own-corpus) runs them on your own corpus. The steps with models need Linux on x86-64.

## Limits

- **The study** covers English text, up to 2.7 million documents, eight models and one HNSW implementation, whose code is now the Go module [vecindex](https://github.com/sHyanorn/vecindex).
- **Its datasets**, from BEIR, are judged sparsely, and a document that nobody judged counts as not relevant.
- **Times** come from one rented machine, and reranking is timed on NQ only.

## More

[The gate](docs/GATE.md) · [Your own data](docs/OWN-DATA.md) · [Benchmarks](docs/BENCHMARKS.md) · [Study](docs/STUDY.md) · [Rerun](docs/RERUN.md) · [Specification](docs/SPEC.md) · [Design decisions](docs/DECISIONS.md) · [Changelog](CHANGELOG.md) · [MIT licence](LICENSE)
