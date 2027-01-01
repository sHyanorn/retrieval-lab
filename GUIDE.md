# A judge that errs at random, and what the gate then says

In one working directory:

1. `go run corpus-main.go "$(go env GOROOT)/src" > docs.jsonl` makes 2,664 documents from Go's standard library with Go 1.27.5. The order of the lines can differ from run to run.
2. `python3 make_variants.py` writes the queries, the qrels and five configurations.
3. For serving, better, code, nodocs and equal: make `w/<name>/search/`, put search.py there, copy `v/<name>.json` to `w/<name>/search/config.json`, and docs.jsonl and all-queries.tsv into `w/<name>/`. In `w/<name>/` run `python3 search/search.py all-queries.tsv > all.run`.
4. `python3 noisy.py <path of gate> <name of the candidate> 150`

The errors are independent and each query has one right answer. noisy-output.txt holds one run.
