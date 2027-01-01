# Your own data

## Gate a change on your own queries

The gate needs no corpus, only the judged queries and a run of each system on them, as TREC files or [as JSON](#convert-a-json-or-csv-file). TREC qrels hold a line of query ID, 0, document ID and grade for each judged document. Every grade above 0 counts as relevant, so write 0 for a useless document, also on a scale from 1 to 5. A TREC run, which many engines and tools write, holds a line of query ID, Q0, document ID, rank, score and tag for each document retrieved. With `gate` [installed](GATE.md#install):

```bash
gate -qrels qrels.txt -baseline serving.run -candidate candidate.run -out report.json
```

**Save the first 100 documents of each query, in both runs.** With more in one run than in the other, documents with equal scores can change places at the cut, and the verdict with them. When you record a run anew with more documents, such changes can bring documents that nobody has judged into its first 10. Judge these first.

The gate prints its verdict, pass, fail or cannot tell, with the reason, and writes the details to `report.json`. [GATE.md](GATE.md) has its [rules](GATE.md#rules), its [errors](GATE.md#exit-status-and-errors) with what to do about each, and how to read [the summary](GATE.md#the-summary).

## Judge a list of questions with answers

For RAG you need questions, and for each the words of your documents that answer it. Write them as `questions.json`, the quotes as the document has them. Where the answer stands in several places, give a quote of each, since a passage that holds none of them counts as wrong:

```json
{"q1": {"question": "How long may I return a bag?", "quotes": ["within 30 days of delivery"]},
 "q2": {"question": "Who pays for sending it back?", "quotes": ["we pay the return", "returns are free"]}}
```

Ask both searches every question. Save the whole text of the passages that go into each prompt, all of them and no others, the best first, as `serving.json` and `candidate.json`. `"q2": []` says that nothing was found:

```json
{"q1": [{"id": "returns-2", "text": "You can return a bag within 30 days of delivery."}, {"id": "bags-7", "text": "Our bags are made of wool."}],
 "q2": []}
```

Save this Python as `judge.py`. It writes the files of the gate and runs it. Write into `PROMPT` how many passages go into each prompt, and it stops where the files hold more or fewer. One passage with a quote is the document `answer`, the only right one, and all others count as wrong. Where one prompt takes fewer, as with longer passages, made-up ones such as `empty-4` fill it up to the larger number, so that what the other one finds in its last places counts.

Case, spaces, line ends and the marks of Markdown do not count, and every other sign does. `port 80` is not in a passage with `port 8080`. It stops at quotes that are no list, at one without a letter or digit, and at passages of a question that share an ID:

```python
import json
import re
import subprocess
import sys

PROMPT = {"serving": 5, "candidate": 5}  # the most passages that go into the prompt
LETTER = r"[^\W\u0e00-\U0010ffff]"  # or a digit, of a script with spaces between its words


def plain(text):
    return re.sub(r"[*_`]", "", text.casefold())


def pattern(quote):
    """The quote with any space between its parts, and none of its words or numbers within a longer one."""
    parts = re.findall(rf"{LETTER}+(?:[.,]\d+)*|\S", plain(quote))
    whole = rf"(?<!{LETTER})(?<!\d[.,])%s(?!{LETTER}|[.,]\d)"
    return r"\s*".join(whole % re.escape(p) if re.match(LETTER, p) else re.escape(p) for p in parts)


def write(name, content):
    with open(name, "w", encoding="utf-8") as f:
        json.dump(content, f, ensure_ascii=False)


def read(name):
    def once(pairs):  # of a name given twice json would keep the last alone
        names = [k for k, _ in pairs]
        if twice := [k for k in names if names.count(k) > 1]:
            sys.exit(f'{name}: "{twice[0]}" stands there twice, and the last one alone would count; give every question a number of its own')
        return dict(pairs)

    with open(name, encoding="utf-8") as f:
        return json.load(f, object_pairs_hook=once)


questions = read("questions.json")
for q, question in questions.items():
    quotes = question["quotes"]
    if not isinstance(quotes, list) or not quotes or not all(isinstance(x, str) and re.search(r"[^\W_]", x) for x in quotes):
        sys.exit(f'{q}: "quotes" has to be a list of texts, each with a letter or a digit, such as ["within 30 days"]')
qrels = {q: {"answer": 1} for q in questions}
for name, n in PROMPT.items():
    found = read(name + ".json")
    if lacks := [q for q in questions if q not in found]:
        sys.exit(f"{name}.json lacks {len(lacks)} of the questions: {', '.join(lacks[:5])}; run the search on them, and write [] only where it ran and found nothing")
    if (most := max(len(found[q]) for q in questions)) != n:
        sys.exit(f"{name}.json has up to {most} passages for a question, and PROMPT says {n}: save the passages that go into the prompt and no others, and write their number into PROMPT")
    run = {}
    for q, question in questions.items():
        passages = found[q]
        ids = [p["id"] for p in passages] + [f"empty-{i + 1}" for i in range(n, max(PROMPT.values())) if passages]
        if len({*ids, "answer"}) <= len(ids):
            sys.exit(f'{name}.json, {q}: every passage needs an ID of its own, other than "answer", such as its document\'s with a number')
        right = [p["id"] for p in passages if any(re.search(pattern(quote), plain(p["text"])) for quote in question["quotes"])]
        answer = min(right, key=str, default=None)  # the same one in any order of the passages
        run[q] = {"answer" if x == answer else x: -i for i, x in enumerate(ids)}
        qrels[q] = dict.fromkeys(run[q], 0) | qrels[q]  # every other passage was looked at too
    if not any("answer" in names for names in run.values()):
        sys.exit(f"{name}.json: no passage holds a quote of its question, so the quotes or the passages are of another text, the passages stand under other questions, or the search finds nothing right")
    write(name + "-run.json", run)
    size, short = sum(len(p["text"]) for q in questions for p in found[q]) // len(questions), sum(len(found[q]) < n for q in questions)
    print(f"{name}: {size} characters of passages a question; {short} questions with fewer than {n} passages; questions without a quote in the prompt:", ", ".join(q for q in run if "answer" not in run[q]) or "none", file=sys.stderr)
write("qrels.json", qrels)
files = ["-qrels", "qrels.json", "-baseline", "serving-run.json", "-candidate", "candidate-run.json"]
try:
    sys.exit(subprocess.run(["gate", *files, *sys.argv[1:], "-metric", f"recall@{max(PROMPT.values())}"]).returncode)
except FileNotFoundError:
    sys.exit("gate is not on the PATH: https://github.com/sHyanorn/retrieval-lab/blob/main/docs/GATE.md#install says how to install it; go install puts it into the folder bin of go env GOPATH")
```

It judges [Recall](GATE.md#recall-in-place-of-ndcg) at the larger number of `PROMPT`, passes the gate's other [flags](GATE.md#flags) on, of which `-metric` is an error since it gives that itself, and ends with [its exit status](GATE.md#exit-status-and-errors):

```bash
python3 judge.py -out report.json
```

- **The files stay right when you cut the documents in another way,** since they judge the answer and not the passage. Qrels that name passages do not: after such a change they name others, or none.
- **`answer from place 2 to none` in the summary** says that the answer is no longer in the prompt. The search may still find it further down.
- **Any passage with a quote is called `answer`,** so where the gate says that every query holds the same documents, one such passage may have taken the place of another. No answer is lost by that.
- **Take short quotes that stand once in your documents.** A passage that holds half of one does not count, and one with the same words about something else does. So does one that says the opposite: `free returns` is in `no free returns`, and `可以退货` (you may return it) in `不可以退货` (you may not). Take the words before along where one of them can turn the meaning, and those beside a number or a single word, which stand in many passages: `within 30 days` and not `30`.
- **Compare the two lines that the Python prints.** A file that holds only the start of each passage, as a log does, lacks answers, and the other search then looks better. It has far fewer characters a question than the prompt. Many questions with fewer passages than the prompt takes can come from a file that was cut.
- **Copy the quotes from the text that your search holds.** The source of a page can have marks between the words that the passages lack, or the other way round, and the quote is then found in none.
- **Write 100 questions or more,** in the words of those who ask, and leave out those that your documents do not answer. A new question gets a new number, and the old ones keep theirs, since `serving.json` goes by them. After the first run look at the Recall of the search that serves: below 0.7, take [70 divided by it](GATE.md#recall-in-place-of-ndcg), such as 175 at 0.4.
- **Complete the quotes for every new candidate,** since it finds the answer in passages that no one before it found. For each question that the Python names, for one search or for both, read the passages of both. Some hold the answer in other words. Add these words to the quotes and run the Python again. The first time that can be most of the questions, and hundreds of passages. If you read only what the candidate lost, you correct only what speaks for it, and a worse one can pass.

**With 100 questions most changes that are as good get `cannot tell`:** 70% of those that change 4% of the questions, and 80% of those from one search system to another ([D110](DECISIONS.md)). Where the line asks for more questions than you can write, read its interval. `reaches down to -0.0696` says that the candidate may lose up to 7 answers in 100, and you decide whether to release it.

**In CI,** commit `judge.py`, `questions.json` and `serving.json` to the root of your repository. In [the workflow](GATE.md#in-ci) these lines take the place of the script's and of the step `Gate`, and the script writes `candidate.json`:

```yaml
      - run: search/run-queries.sh
      - name: Gate
        run: python3 judge.py -out report.json 2> summary.txt
```

When you release the candidate, commit its `candidate.json` as `serving.json`, and its number in `PROMPT` as that of `serving`, in the same change. The run on GitHub keeps the file in `gate-report`. The gate cannot see that `serving.json` is old, or that the two files stand in each other's place, and a step back to a worse search then passes.

## Convert a JSON or CSV file

The gate and `bin/eval` read JSON as it is: a run `{"q1": {"d1": 0.9}}` with a score for each document, and qrels `{"q1": {"d1": 1}}` with a grade. An ID may hold spaces there. `"q2": {}` in a run says that the search was run on q2 and found nothing. The scores alone order the documents, since a JSON object has no order that the gate could check: give the documents of a reranked list minus their place as the score.

**The answer of Elasticsearch or OpenSearch to an `_msearch`** is a run for the gate too, saved whole, with `"size": 100` in each search. It names no query, so save the queries with it, `{"q1": "text of the query"}` in the order sent. In Python that is `json.dump({"queries": queries, **answer}, f)`, and with [jq](https://jqlang.org) `jq -c --slurpfile q queries.json '{queries: $q[0]} + .' answer.json`.

**Do this in the script that sends the searches,** never to an answer that was saved before. If the list of queries has changed since, answers go to other queries, and a worse candidate can pass. With the queries in it, the gate stops at a serving run that lacks a judged query or has another text for one. Record the run again then.

The gate stops at a search that failed, timed out or lost a shard or a cluster, and names its query. The engine [sends the part that it found](https://www.elastic.co/guide/en/elasticsearch/reference/8.18/search-search.html) without an error, and with such a serving run a worse candidate can pass. Only `timed_out`, `_shards` and `_clusters` in the answer show it, so save it without a `filter_path`. The gate stops at an answer without the first two. `_clusters` is there only for a search over several clusters, so the gate cannot tell that it was left out. With `"allow_partial_search_results": false` in the header line of each search, the engine sends an error in place of a part.

This Python turns a CSV run and CSV qrels into TREC files, with the names of their columns in place of `query_id`, `doc_id`, `rank`, `score` and `relevance`:

```python
import csv
import os

with open("run.csv", encoding="utf-8-sig", newline="") as f, open("run.txt", "w", encoding="utf-8") as out:
    for r in csv.DictReader(f):
        print(r["query_id"], "Q0", r["doc_id"], r["rank"], r["score"], "run", file=out)

if os.path.exists("qrels.csv"):
    with open("qrels.csv", encoding="utf-8-sig", newline="") as f, open("qrels.txt", "w", encoding="utf-8") as out:
        for r in csv.DictReader(f):
            print(r["query_id"], 0, r["doc_id"], r["relevance"], file=out)
else:
    print("run.txt is written; there is no qrels.csv, so qrels.txt is not")
```

The line of the document `none` says that a query found nothing. Write 0 for the rank of a run that has none; the scores of each query then have to fall in the order of its results. A higher score must mean a better document: for distances, and for nothing else, write the negated distance.

## Run the pipeline on your own corpus

The pipeline reads a directory laid out as a BEIR dataset:

- `corpus.jsonl`: a document per line, `{"_id": "d1", "title": "Espresso", "text": "Espresso forces hot water through ground coffee."}`
- `queries.jsonl`: a query per line, `{"_id": "q1", "text": "how is espresso made"}`
- `qrels/test.tsv`: a header line, then a line of query ID, document ID and grade, separated by tabs, for each judged document

It runs the queries of `qrels/test.tsv`. Each query's hits leave out the document whose ID is the query's, as Pyserini's `--remove-query` does for ArguAna, whose queries are documents of its corpus; `-keep-self` keeps it. `bin/bm25` and the exact run of `bin/dense` say on stderr for how many queries they left it out. When the qrels judge that document relevant, as they may when queries and documents are both numbered from 1, `bin/bm25` and `bin/dense` exit with 1 and name the queries. When your queries are not documents of your corpus but some query IDs are also document IDs, run `bin/bm25` and `bin/dense` with `-keep-self`, or the hits drop a real document and the score can come out too high. From the repository's root, with the directory at `mydata`, on Linux x86-64:

```bash
make build
bin/bm25 -data mydata -index mydata-index -run bm25.run
make dense-assets DENSE_DATASETS=
ort=../retrieval-lab-data/dense/onnxruntime-1.31.1/onnxruntime/capi/libonnxruntime.so.1.31.1
bin/embed -data mydata -out mydata-vectors -model ../retrieval-lab-data/dense -ort $ort
bin/dense -data mydata -vectors mydata-vectors -model ../retrieval-lab-data/dense -ort $ort -run bge.run
bin/fuse -bm25 bm25.run -bge bge.run -rrf hybrid.run -norm normalize.run
TOKENIZER_ONLY=gte-reranker-modernbert-base scripts/rerank.sh ../retrieval-lab-data/rerank
sha256sum hybrid.run > hybrid.sha256
bin/rerank -model cross-encoder/ms-marco-MiniLM-L6-v2 -assets ../retrieval-lab-data/rerank -ort $ort -data mydata -sums hybrid.sha256 -first hybrid.run@20 -scores minilm.scores -out .
bin/eval -data mydata -run hybrid.minilm-k20.run
bin/gate -qrels mydata/qrels/test.tsv -baseline hybrid.run -candidate hybrid.minilm-k20.run
```

These write the TREC runs of BM25, `bm25.run`; of exact search with BGE-base-en-v1.5, `bge.run`; of their fusion by RRF, `hybrid.run`; and of MiniLM reranking the hybrid's top 20, `hybrid.minilm-k20.run`. `bin/bm25` uses `mydata-index` again if it is there, and exits with 1 when `corpus.jsonl` has changed since the index was built: delete `mydata-index` and run the command again. The two downloads, BGE-base with ONNX Runtime and MiniLM, take 0.6 GB in `../retrieval-lab-data`. ONNX Runtime's official builds send telemetry to Microsoft by default, which these commands and `bin/serve` turn off with `ORT_DISABLE_TELEMETRY=1` unless you have set that variable yourself. `bin/eval` prints each query's nDCG@10 and Recall@100 and their means as `trec_eval -c` prints them, and the gate compares the reranked run with the hybrid.
