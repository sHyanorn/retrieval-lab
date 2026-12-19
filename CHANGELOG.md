# Changelog

Changes to `cmd/gate`, which the [Releases](https://github.com/sHyanorn/retrieval-lab/releases) page ships as `gate-v*`.

## Unreleased

- The first `-baseline` must hold every query of the qrels that the candidate's run holds: one that lacks any is an error, exit status 1, naming their count and up to five IDs, where it scored them 0 and could pass a worse candidate ([D074](docs/DECISIONS.md)).
- A candidate whose top k holds no document the qrels judge for any query is an error, exit status 1, as such a baseline already was, where it failed as a regression with exit status 2.
- BEIR's qrels, a header line and three columns, are an error that gives the `awk` line converting them to TREC qrels.
