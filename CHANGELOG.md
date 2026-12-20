# Changelog

Changes to `cmd/gate`, which the [Releases](https://github.com/sHyanorn/retrieval-lab/releases) page ships as `gate-v*`.

## Unreleased

- Qrels that judge no document relevant, every grade 0 or below, are an error, exit status 1. Every run scored 0 on every query, and the candidate passed.
- A qrels, run, `-groups` or `-must` file compressed with gzip, as a `.gz` file is, reads as the file it holds, and a file in UTF-16, as Windows PowerShell 5.1's `>` writes one, is an error, exit status 1, that names UTF-16 and asks for UTF-8 ([D078](docs/DECISIONS.md)). Each gave an error about the fields of its first line that did not name the cause.
- A run of distances whose rank column holds the same rank on every line, such as 0, or ranks that are not integers, such as 1.0, is an error, as one ranked 1, 2, 3 is: the check takes lines of equal rank in file order, and a query whose ranks are not all integers from its first line to its last. It found no score rising from one rank to another in such a run and passed it, and the gate scored the distances in reverse.
- The report's `unjudged` and the summary's second line give, for the first baseline and the candidate, 1 − Judged@k as ir-measures computes it: over the queries of the qrels, the mean share of the documents a run lists in a query's top k that the qrels do not list, which count as not relevant, a query the run lacks counting as wholly unjudged; tied scores are ranked as trec_eval ranks them, by document ID descending, where ir-measures ranks them ascending ([D076](docs/DECISIONS.md)). A candidate failed by documents nobody has judged shows it, and the verdict is as before.
- `-version` prints the gate's module version, as the go command wrote it into the binary, and exits 0.
- The report's `judged_only` and the summary's third line give the mean nDCG@k of the first baseline and of the candidate, the change and its 95% interval, with the documents the qrels do not judge left out of each run, as `trec_eval -J` scores them ([D077](docs/DECISIONS.md)). The verdict and the exit status do not read them.
- A run read through a pipe, such as `<(zcat run.gz)` or a named pipe, is read once. The check of a score that rises with the rank read it a second time, so it found the pipe empty and passed a run of distances, and a named pipe hung the gate.
- An argument that no flag takes, such as the second run of `-baseline rebuild-*.run` once the shell expands it, is an error, exit status 1, naming it before any file is read. The gate left such arguments out.
- A qrels, run, `-groups` or `-must` file that starts with a UTF-8 byte order mark, as Windows PowerShell's `-Encoding utf8` and Excel's CSV UTF-8 write one, reads as the same file without it. The mark joined the query ID on the file's first line alone, which made it a query no other file has: in a run that line's document dropped out of its query, and in the qrels that judgment was lost and a new query was listed as missing from both runs, which could hide a regression or fail an equal candidate. A `-groups` or `-must` file with the mark was an error on its first line, naming a query the qrels seemed to hold.
- `-max-drops` below 0, `-drop` outside (0, 1] and a `-min-change` that is not finite are errors, exit status 1, naming the flag before any file is read. `-drop NaN` panicked with exit status 2, that of a failed candidate, and `-max-drops -1` failed two equal runs.

## gate-v0.2.0

- The first `-baseline` must hold every query of the qrels with a relevant document that the candidate's run holds: one that lacks any is an error, exit status 1, naming their count and up to five IDs, where it scored them 0 and could pass a worse candidate ([D074](docs/DECISIONS.md)).
- A candidate whose top k holds no document the qrels judge for any query is an error, exit status 1, as such a baseline already was, where it failed as a regression with exit status 2. The error, for a baseline too, says that either the run's document IDs are not the qrels' or it found no judged document for any query.
- A rebuild's run that lacks a query of the qrels with no relevant document, which scores 0 in every run, is no longer an error.
- BEIR's qrels, a header line and three columns, were already an error; the error now names them and gives the `awk` line that converts them to TREC qrels, with the path quoted for the shell.
