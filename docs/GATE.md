# The release gate

`gate` compares the run of a candidate release with the run serving now, query by query, on judged queries. It passes the candidate, fails it, or cannot tell. [OWN-DATA.md](OWN-DATA.md#gate-a-change-on-your-own-queries) walks through a first use; this page has every rule, default, error and output.

## Install

With Go 1.27.3 or later:

```bash
go install github.com/sHyanorn/retrieval-lab/cmd/gate@gate-v0.8.0
```

Name a version, as here: `@latest` follows the main branch, where the rules can change from one day to the next. `gate -version` prints the version and the commit. Each release tagged `gate-v*` on the [Releases](https://github.com/sHyanorn/retrieval-lab/releases) page holds a binary that needs nothing else installed, and its SHA-256 in `SHA256SUMS`:

| System | File |
|---|---|
| Linux x86-64 | `gate-linux-amd64` |
| Linux on 64-bit Arm | `gate-linux-arm64` |
| macOS on Apple silicon | `gate-darwin-arm64` |
| Windows x86-64 | `gate-windows-amd64.exe` |

Check the file with `sha256sum --ignore-missing -c SHA256SUMS`, on macOS with `shasum -a 256 --ignore-missing -c SHA256SUMS`. Rename it to `gate`, or `gate.exe` on Windows. On Linux and macOS make it executable with `chmod +x gate`. macOS quarantines a binary downloaded in a browser, and `xattr -d com.apple.quarantine gate` clears it once.

[CHANGELOG.md](../CHANGELOG.md) lists what changed since each release.

## Files

- The runs and the qrels are TREC files, or JSON: `{"q1": {"d1": 0.9}}` with a score for each document of a run, and `{"q1": {"d1": 1}}` with a grade for each of the qrels. An ID with a space needs JSON. BEIR's `qrels/test.tsv`, three columns under a header, reads as TREC qrels with iteration 0.
- A run may hold the texts of the documents too, the best first: `{"q1": [{"id": "d1", "text": "text of the document"}]}`. The [page to judge with](#judge-in-a-browser) then shows them. `"q2": []` says that the search found nothing. Where the two runs give a document different texts, a line of the summary says so: a grade counts for the ID, so give a passage that was cut anew an ID of its own.
- A run may be the answer of Elasticsearch or OpenSearch to an `_msearch`, saved whole [with its queries](OWN-DATA.md#convert-a-json-or-csv-file).
- `-groups` takes lines of query ID, tab and group name. Spaces around the name do not count.
- `-must` takes one query ID per line. Each needs a relevant document in the qrels.
- Each file is UTF-8 text, or that text compressed with gzip, as a `.gz` file holds it.

The gate scores a run as `trec_eval -c` does. It orders a query's documents by score and scores a query that the run lacks 0. The answer to an `_msearch` with `sort` keeps the order of its hits: where a hit has a higher score than one before it, the whole file is taken in that order, and [the summary](#the-summary) says so. A search that sorts by fields alone needs `"track_scores": true`, or its scores are null, which is an error. Ranks that say another order than the scores are [an error](#exit-status-and-errors). A document the qrels do not judge counts as not relevant. Two scores are equal when they print the same to four decimals.

## Flags

| Flag | Default | Meaning |
|---|---|---|
| `-qrels` |  | the qrels file; required, but for the first page of `-judge` |
| `-baseline` |  | the run serving now; required. Given again, a run of a [rebuild of its index](#rebuilds-of-an-approximate-index) |
| `-candidate` |  | the candidate's run; required |
| `-groups` |  | groups of queries, each [judged by itself](#groups) too |
| `-must` |  | queries whose top k must keep a relevant document |
| `-queries` |  | the text of the queries, `{"q1": "text of the query"}`. The summary then shows the first 60 characters beside each ID, and the report the whole text. A run that answers an `_msearch` has them itself |
| `-judge` |  | file for a [page to judge with](#judge-in-a-browser). Without `-qrels` the gate compares nothing and writes the page alone, for the first look |
| `-out` |  | file for the [JSON report](#the-json-report), which goes to stdout without it |
| `-metric` |  | `recall@20`, or with another depth: judge [Recall](#recall-in-place-of-ndcg) in place of nDCG |
| `-k` | `10` | the depth of nDCG |
| `-drop` | `0.5` | the change in a query's nDCG@k that counts as large, above 0 and at most 1 |
| `-max-drops` |  | the number of large drops allowed; without it, the sign test judges them |
| `-max-loss` | `5%` | the [loss in the mean that you accept](#what-a-pass-takes), a number such as `0.02` or a share of the serving run's mean such as `3%`. Given, it also accepts a loss that the queries prove |
| `-min-change` |  | gone since gate-v0.5.0, an error that says what to write in its place |
| `-worst` | `20` | the number of the worst queries in the report; the summary names the first five of them |
| `-version` |  | print the gate's version and the commit it was built from, and exit |

## Rules

The candidate fails when any of these holds, with the default flags:

1. **A `-must` query is lost.** It has a relevant document in the serving run's top 10 and none in the candidate's.
2. **Large drops outnumber large gains.** The queries that lose 0.5 or more of their nDCG@10 significantly outnumber those that gain 0.5 or more, by a one-sided exact sign test with p at most 0.025. With `-max-drops N`, more than N queries lose 0.5 or more.
3. **The mean falls.** The paired t 95% interval of the change in the mean lies wholly below 0. With `-max-loss`, it lies wholly below minus that loss.
4. **A query was not run.** Without `-max-drops`, the candidate's run lacks a query whose nDCG@10 was 0.5 or more in the serving run, as a run cut short does. With `-max-drops`, such a query counts as a large drop. Where the search was run and found nothing, write that into the run, `"q7": {}` in JSON or the line `q7 Q0 none 1 0 none` in a TREC file. The query then scores 0 like one without a relevant result, for rules 2 and 3 to judge, and the last line names it. An export script may write that line for either run, unless the qrels judge a document of the ID `none`. Where a search failed or timed out, let the script end with an error, since the line would say that it found nothing. The line of any other document counts as an answer.

A failure by rule 2 or 3 becomes `cannot tell` where it may come from [documents that nobody has judged](#documents-that-nobody-has-judged). Rules 1 and 4 fail the candidate in any case.

**A search that failed and is written as `none` can pass.** The query then scores 0, and a few of these are less than the accepted loss. Here the candidate is the serving run, the hybrid search on NQ, but for the searches that failed. It passes in these shares of the tries, and passed in the second ones by the rule of gate-v0.6.0, which failed it for a single such query that had scored 0.5 or more ([D112](DECISIONS.md)):

| Searches that failed | 100 queries | 300 queries |
|---|---|---|
| 1% | 73%, 60% | 91%, 23% |
| 2% | 52%, 37% | 53%, 4.5% |
| 5% | 13%, 7.9% | 1.2%, 0.0% |

With `-groups`, rules 2 and 3 also judge [each group](#groups). Runs of rebuilds widen both, as [below](#rebuilds-of-an-approximate-index).

The sign test needs six large drops to fail a candidate, so five against no gain are left to the mean. Where the loss of a single query matters, give `-must`, or `-max-drops`, which also [stops many gains](#over-many-releases). `-max-drops 0` is the default rule of gate-v0.1.0, which failed a candidate on a single query that loses 0.5 or more.

Of 180 pairs of this repository's own runs in which the second is better on the mean, `-max-drops 0` fails 109 and the default 1. Both fail all 180 in which it is worse ([D082](DECISIONS.md)). [D066](DECISIONS.md) has the reasons for the other rules.

## What a pass takes

A candidate that no rule fails passes when the queries show that the average loses at most the accepted loss: the lower end of the 95% interval is not below minus that loss, at the four decimals that the summary prints. Otherwise the verdict is `cannot tell`, with exit status 3.

- **The accepted loss** is 5% of the serving run's mean, or what `-max-loss` gives. A share suits high scores and low ones alike: 0.02 is 4% of a search that scores 0.45 and 23% of a recommender that scores 0.09. Choose it before you see a result and write it into the CI file. A loss that is raised after a red result makes the green one worth nothing.
- **Without the flag, a loss that the queries prove still fails, however small.** `-max-loss 5%` therefore passes more than the default does: you have then said that a loss of 2% is acceptable, even a known one. The sentence of the failure says when it would.
- **For proof that the candidate is no worse,** write `-max-loss 0`. It passes only when the interval does not reach below 0.
- **Fewer than 6 queries never pass,** since that few cannot show anything at this level.
- **Two runs without a relevant document never pass.** Where both means are 0 there is nothing to compare. The last line shows a query ID and a document ID of the qrels and of the serving run, since these may be written in two ways.
- **A pass needs judgements of both searches.** Where only the new one's results were judged, the verdict is [`cannot tell`](#documents-that-nobody-has-judged).
- **A group cannot hold back a pass.** It can [fail the candidate](#groups), and the line of a pass names the group whose interval reaches lowest.

**About how many more queries.** The interval narrows with the root of the number of queries. The gate takes the number n at which half the interval's width h would be the distance D from the mean change to the line that it reaches first, the accepted loss for a pass or 0 for a failure. Half of all tries would fall short there, so it doubles the number: 2n(h/D)² queries in all, less those you have. This assumes more queries like the ones you have, with the same mean change and spread. In draws from this repository's runs, the verdict was settled, either way, in 91% of the cases once that many were judged, and on [WANDS](#how-often-each-verdict-comes) in 92%. When the mean change itself loses more than is accepted, the line says that more queries like these would probably not pass the candidate. With the same number added, it still passed in 7.1% and 8.7%. The line says so: treat this as a failure. To release it knowing what it loses, write a larger `-max-loss` for it alone.

**Add the number that the line names, and judge once more.** Judging after every small batch gives a candidate that loses too much more chances to pass. These are the candidates that lose 5% to 10% and pass, starting with 100 queries, in draws of their own:

| Data | Judged once | A second time, with the number of the line on top | After every 100 more, up to 1,000 |
|---|---|---|---|
| WANDS | 1.0% | 1.2% | 1.7% |
| ESCI | 1.7% | 2.7% | 5.0% |
| The repository's runs | 1.0% | 1.2% | 1.7% |

**When one week has too few queries,** as the customers of a small shop, judge several weeks together: put the week before each query ID in every file, as in `2026-12-07/c42`, and join the qrels, the serving runs and the candidate runs of the weeks. Three things have to hold:

- **Both versions stay the same over all the weeks.** Run the same two on the customers of each week. A version that was changed on the way is another candidate.
- **Each customer counts once.** The interval takes the queries as independent. The weeks of one customer resemble each other, so with all of them in, the interval is narrower than it should be. Keep one week of each customer, chosen without a look at the scores, such as the first. The same goes for a search that comes back every week with the same right answers.
- **The number of weeks is set before the first look,** for the reason above.

## Documents that nobody has judged

**When the gate asks for them.** This takes qrels that judge at least 80% of the serving run's top 10. A candidate that fails by rule 2 or 3 gets `cannot tell` instead if it would not fail with each unjudged document as good as the judged ones at its place in the serving run are on average. And where the queries cannot tell, the last line asks for the unjudged documents of both top 10s before it asks for more queries. In draws from five public collections where the queries could not tell at first, a better candidate then took a third of the judgements for each right verdict that more queries took. One that loses more than 5% took about as many ([D116](DECISIONS.md)).

**What to do.** Run the same command with `-judge judge.html` and [judge the documents of the page](#judge-in-a-browser), which are the first 300 of `to_judge` in the report, or all where the last line asks for all. Or add these to the qrels yourself, those that are not relevant with the grade 0. Then run the command again, until the list is empty or the verdict is another. With the relevant ones alone added, a bad candidate stays at `cannot tell`.

**How often a worse candidate passes.** Of candidates that lose 5% to 8%, 20 pairs of systems on six collections, 1.2% of the draws of 50 queries pass and 0.7% of those of 100 when both top 10s are judged before the first look. Where the serving run's top 10 is judged to begin with, judging the list 300 documents at a time lets no more of them pass. Adding queries as the last line asks, up to 1,000, does: 1.7% and 1.0%, and on the collection with the most 3.2% and 2.3%. Over the six together, gate-v0.5.0 passed 0.2% or fewer from the same start, because it counted what only the new search had found as not relevant. That held back the better candidates too ([D116](DECISIONS.md)).

**A broken search** can get this verdict too, and the last line shows it by the known relevant documents in the serving run's top 10 that the candidate lacks: nearly all of them where every query gets random results, and about half where half of the queries do ([D100 and D102](DECISIONS.md)). With a misspelt field name nearly all lines of [relevant documents that fell](#the-summary) end in `to none`: look at the query that the search sends before you judge anything.

**When only the new search's results were judged,** a pass can come from unjudged documents too: what the serving run alone had counts as not relevant, good or bad. Where the qrels hold a grade of 0 or below and judge at least 80% of the candidate's top 10, but less than 80% of the serving run's or a rebuild's, a pass becomes `cannot tell`. `to_judge` then lists the unjudged documents of that run alone. **Judge the whole list before you run the gate again,** since the rule holds back no more once 80% is judged. In draws of 50, 100 and 300 queries from six public collections, a candidate that loses 5% or more passed in 50% of the tries when only its own top 10 was judged. Nearly all of these passes are `cannot tell` now, and 0.5% of them pass once the list is judged. In rounds of 300 documents it was 4.2%, and 15% on WANDS. Of the candidates that pass with all judgements of the collection, 96% pass again. Qrels that list relevant documents alone get the verdict that they got.

**Judge the top 10 of both runs in full.** From 80% up the gate takes the judgements as they are, and a tenth that is missing on one side alone can pass a worse candidate. With the candidate's top 10 judged and 90% of the serving run's, 39% of these draws on WANDS still passed a candidate that loses 5% or more, and 11% over the six collections ([D136](DECISIONS.md)).

## Judge in a browser

```bash
gate -queries questions.json -baseline serving.json -candidate candidate.json -judge judge.html -out report.json
```

`judge.html` shows a question and one document at a time. Press 1 if the document answers the question and 0 if it does not, and save `qrels.json` at the end or at any time before. The browser puts it into your folder of downloads: move it to where the gate reads it.

- **What it holds.** Without `-qrels`, the first 10 documents of both runs for each query of `-queries`, or as many as `-k` or `-metric` says. `-groups`, `-must` and further `-baseline` flags do nothing then, and a line says so. With `-qrels`, what the last line of the summary asks for: the first 300 documents of `to_judge`, or all of them where [a pass hangs on the whole list](#documents-that-nobody-has-judged), or, where it asks for more queries, those that have a text and no judgement. Where nothing is to be judged, it says so.
- **It does not say which search found a document,** or where. One list gives it away: that of [a pass that hangs on the whole list](#documents-that-nobody-has-judged) holds one run's documents alone, and the last line names the run. Have it judged by someone who has not read that line. On WANDS, with 100 queries and the candidate's own results judged in full, a judge who finds 70% of the right documents on this list lets 5.0% of the candidates that lose more than 5% pass, and one who finds 61% lets 25%. A person lets 0.3% ([D141](DECISIONS.md)).
- **It gives the grades 0 and 1 alone.** Where your qrels have higher ones, such as 1 to 3, a good document that you judge here counts for less than one judged 3. That speaks against the candidate that brings it, and the page and the summary say so. In the file that the page saves, write the grade that the document should have in place of 1, or use 0 and 1 in all of your qrels. To Recall every grade above 0 is the same.
- **The file that it saves** has the judgements of `-qrels`, those of each file that you load into the page, and the new ones, and takes the place of the old file. What the page does not show stays as it was. Of a query with documents that you have not judged yet the new grades are left out, since a missing grade counts as not relevant.
- **Load the old `qrels.json`** into a page that you made without `-qrels`, as for the next candidate. The page takes the grades of its own documents from it and keeps all others for the file that it saves. Of two files with another grade for the same document, the one that you load later counts. It takes files with whole grades from 0 up and no others, and none that names a question twice, or a document twice for a question.
- **You can stop and go on.** The browser keeps the grades of each page. In a private window it loses them when you close it, so save the file first and load it into the page later. The same goes for a browser that keeps nothing, and the page then says so.
- **The queries stand in a random order,** the same each time. The first 50 are a fair sample of all. Say before you start how many you will judge.
- **The page loads nothing from the network.** It holds the questions and the documents, so handle the file as you handle them.

## How often each verdict comes

Two sets of product searches show it, and this repository's own runs. Each has six or more search systems, and each ordered pair of two is a serving run and a candidate. Queries are drawn from a set at random, 1,000 or 2,000 times for each pair and number of queries, and the whole set gives the truth. The gate judges each draw with the default flags, and every document that the qrels do not list counts as not relevant. The rules on [unjudged documents](#documents-that-nobody-has-judged) are not in these tables. The rule on a loss makes some of the failures `cannot tell`. It was tried last on ESCI (D102): with 100 queries and only the serving run's top 10 judged, gate-v0.5.0 fails 91% of the better candidates and the gate now none, nor any that is worse. The rule on a pass does so on WANDS with 15% to 17% of the passes, until the list is judged, some 200 documents with 100 queries. All of them pass then. In nine of ten of these the serving run is alltext, which has 20% of its top 10 unjudged (D136).

- **WANDS** is Wayfair's: 480 queries, 42,994 products and 233,448 judgements, under the [MIT licence](https://github.com/wayfair/WANDS). The rule and what it had to reach were [written down](DECISIONS.md) before the data was downloaded (D096).
- **ESCI** is Amazon's: the 22,458 US queries of the test set of its [Shopping Queries Dataset](https://github.com/amazon-science/esci-data), with 360,873 products, under the Apache licence 2.0. It was looked at when the rule was made (D095), so it does not test the rule as WANDS does.
- **The repository's runs** are on six English test collections, and the rule was made on them.

These are the shares that pass, cannot tell and fail. On WANDS:

| True change of the mean | 25 queries | 50 queries | 100 queries | 300 queries |
|---|---|---|---|---|
| a loss of 5% to 10% (8 pairs) | 2.0%, 67%, 31% | 1.4%, 42%, 56% | 1.0%, 19%, 80% | 0.6%, 2.8%, 97% |
| a loss of less than 5% (7 pairs) | 12%, 80%, 7.6% | 17%, 70%, 14% | 25%, 52%, 23% | 35%, 23%, 42% |
| a gain of up to 5% (7 pairs) | 39%, 60%, 0.6% | 57%, 42%, 0.7% | 75%, 24%, 0.9% | 97%, 1.3%, 2.2% |
| a gain of more than 5% (8 pairs) | 71%, 29%, 0.1% | 90%, 10%, 0.0% | 98%, 1.8%, 0.0% | 100%, 0.0%, 0.0% |

On ESCI:

| True change of the mean | 25 queries | 50 queries | 100 queries | 300 queries |
|---|---|---|---|---|
| a loss of more than 10% (5 pairs) | 0.3%, 66%, 33% | 0.2%, 46%, 54% | 0.1%, 24%, 76% | 0.0%, 2.1%, 98% |
| a loss of 5% to 10% (2 pairs) | 2.0%, 87%, 11% | 2.0%, 80%, 18% | 1.9%, 67%, 31% | 1.4%, 26%, 72% |
| a loss of less than 5% (8 pairs) | 10%, 85%, 5.0% | 14%, 80%, 6.6% | 20%, 70%, 10% | 35%, 42%, 23% |
| a gain of up to 5% (8 pairs) | 21%, 77%, 1.3% | 35%, 64%, 1.0% | 55%, 45%, 0.7% | 87%, 12%, 0.6% |
| a gain of more than 5% (7 pairs) | 43%, 57%, 0.1% | 64%, 36%, 0.0% | 86%, 14%, 0.0% | 100%, 0.2%, 0.0% |

On the repository's runs:

| True change of the mean | 25 queries | 50 queries | 100 queries | 300 queries |
|---|---|---|---|---|
| a loss of more than 10% (80 pairs) | 0.1%, 42%, 58% | 0.1%, 22%, 77% | 0.0%, 7.9%, 92% | 0.0%, 0.5%, 100% |
| a loss of 5% to 10% (39 pairs) | 3.3%, 82%, 15% | 1.7%, 68%, 30% | 1.0%, 46%, 53% | 0.4%, 11%, 89% |
| a loss of less than 5% (66 pairs) | 21%, 74%, 5.0% | 24%, 66%, 11% | 28%, 51%, 21% | 30%, 25%, 45% |
| a gain of up to 5% (65 pairs) | 43%, 56%, 0.7% | 57%, 42%, 0.7% | 73%, 27%, 0.6% | 89%, 9.0%, 2.1% |
| a gain of more than 5% (120 pairs) | 60%, 40%, 0.1% | 81%, 19%, 0.0% | 94%, 5.9%, 0.0% | 99%, 0.6%, 0.1% |


**Judge 100 queries or more.** A candidate that moves few queries, some of them far, can hide its loss from a small draw. On this repository's runs the pair that hides it best is more than 5% worse and passes in 14% of the draws of 25 queries, 5.8% of 50, 3.8% of 100 and 1.6% of 300. On WANDS two of the 8 pairs that lose more than 5% pass more often than the 2.5% that the interval stands for: from hybrid to dense in 4.2% of the draws of 25 queries, and from hybrid-all to titleclass in 3.5% of those of 50. With 100 and 300 queries the highest rates are 2.9% and 2.6%, no more than chance makes of 2.5%.

## Recall in place of nDCG

**When the place of a result hardly matters,** as for passages that go into the prompt of a language model, or for a first stage before a reranker, gate on Recall:

```bash
gate -metric recall@20 -qrels qrels.txt -baseline serving.run -candidate candidate.run -out report.json
```

Recall@20 is the share of a query's relevant documents, those of any grade above 0, in the top 20, as trec_eval's `recall.20`. With one right passage a query it is the hit rate@20. nDCG@10 fails a candidate that finds the same passages in another order, and can pass one that loses those at place 8 while others rise. [OWN-DATA.md](OWN-DATA.md#judge-a-list-of-questions-with-answers) makes the judged file from a list of questions and answers.

The first line and the last one of 100 queries with one right passage each, of which 2 were lost and 6 found:

```console
gate: 100 queries, Recall@20 0.8900 to 0.9300, change +0.0400 [-0.0221, +0.1005]; 6 better, 92 equal, 2 worse, 2 lost every relevant document, 6 found a first one
gate: pass: the average search changed by +0.0400, the 95% interval reaches down to -0.0221, and a loss of at most 0.0445 is accepted (5% of 0.8900, the default of -max-loss), which lets the share missed rise from 0.1100 to 0.1545
```

The rules are those above, with these differences:

- **A query counts as lost when no relevant document is left in its top k.** The sign test holds the lost queries against those that found a first one, and `-max-drops` counts them. With one right passage the sign test and the interval say the same. With several the test finds the queries that lost everything while the average rose, so a candidate with a higher Recall can fail by it. `-drop` and `-k` are errors with `-metric`.
- **A query that the candidate's run lacks** fails it when the serving run's top k has a relevant document for it.
- **The interval allows for what has not happened yet.** With one right passage most queries do not change, and an interval of the few that do is too narrow. It is therefore taken as if two more queries had been judged, one that lost all it had and one that gained as much, each with the highest Recall that a query has in the serving run, or 1 where every query has 0 ([D105 and D113](DECISIONS.md)). Where Recall is 0.9, 30 queries are too few even for a candidate that finds everything.
- **A worse candidate can still pass by chance.** With one right passage a query, and other documents for each, as from a new model, one that loses just the accepted 5% passes in 6.5% of the tries at the worst number of queries, about 1 in 15, and one that loses 6% in 3.4%. A loss that falls on few queries can stay unseen: where 1 query in 100 has one right passage and the others have many, a candidate that loses nearly all of these few, 6% of the Recall, passes in 5.8% of the tries of 300 queries, since 6.4% of them hold none ([D113](DECISIONS.md)). Judge more such queries, as a [group](#groups) of their own, or list them in `-must`.
- **The same documents pass.** Where the top k of every query holds the same documents in both runs, in any order, the candidate passes however few the queries, from 6 on, unless the Recall is 0 in both. A pipeline that gates every change therefore stays green while the search does not change. With few queries a change can miss them all, so the last line says how many of all queries may still get other documents: up to 9.5% with 30 judged queries, 3.0% with 100 and 1.0% with 300. A candidate that loses the right passage of 1 answered query in 20, and changes nothing else, passes in 29% of the tries with 30 queries, 12% with 50 and 1.7% with 100 where Recall is 0.83, and in 60%, 42% and 16% where it is 0.35.
- **The last line gives the loss in misses too.** At a Recall of 0.95 the accepted 5% nearly doubles what is missed, from 0.0500 to 0.0975. Where that is too much, write `-max-loss 0.02`, which takes two to five times as many queries.

The summary has a line where one of these holds:

- **Some queries have no relevant document in the qrels, or more than k.** Recall@k then cannot reach 1, and the line says how high it can. The first kind scores 0 in every run and hardly moves a verdict.
- **Some queries have fewer than k results,** as with a limit on the score. What a run leaves out counts as not found. A run that was cut below k for nearly all queries is an [error](#exit-status-and-errors). Where only some were cut, this line is what shows it.
- **The document IDs may have changed,** the last line. One Recall is less than half of the other, and less than a third of the candidate's top k is in the baseline's. That is so where one search is far worse, and after the documents were cut into other passages. The qrels then fit one of the two runs alone, and the verdict, a pass too, says nothing about the search. Judge [answers in place of passages](OWN-DATA.md#judge-a-list-of-questions-with-answers). The line may not come where the passages changed only a little.

**A passage that nobody judged counts as wrong,** though it may hold the same answer. The [rule on such documents](#documents-that-nobody-has-judged) helps only where the first k results of the serving run are judged, the wrong ones too. A passage judged under two IDs, its own and its document's, halves each Recall and changes no verdict, as long as each run holds one of the two. Where one run holds both and the other one of them, the copies count as found: take the second copy of a passage out of the qrels and the runs first.

**How many queries to judge.** Divide 70 by the Recall of the search that serves, and never judge fewer than 100: 175 at a Recall of 0.4, 350 at 0.2. A candidate that brings other documents and changes no Recall then passes in about 99% of the tries or more ([D113](DECISIONS.md)). With fewer than 100 a pass can mean that the change missed all of your queries. A harmless change that moves the Recall of some takes about 300. Keep one of several wordings of a question: they are answered or lost together, and the interval takes each query as a sample of its own.

These shares pass, cannot tell and fail on NQ, WANDS and ESCI ([D110](DECISIONS.md)). NQ and ESCI helped to choose the size of the two further queries, and WANDS had no part in the rule. A query whose Recall does not change keeps its documents here:

| Relevant documents a query | Candidate | 30 queries | 50 queries | 100 queries | 300 queries | 1,000 queries |
|---|---|---|---|---|---|---|
| one | 5% worse | 25%, 74%, 0.2% | 12%, 86%, 1.7% | 3.9%, 80%, 16% | 2.5%, 22%, 75% | 0.5%, 3.3%, 96% |
| one | as good, 4% of the queries change | 30%, 70%, 0.0% | 18%, 82%, 0.0% | 30%, 70%, 0.2% | 74%, 25%, 1.5% | 96%, 2.3%, 2.2% |
| one | 5% better | 26%, 74%, 0.0% | 33%, 67%, 0.0% | 70%, 30%, 0.0% | 94%, 5.5%, 0.0% | 100%, 0.2%, 0.0% |
| two to five | 5% worse | 12%, 88%, 0.3% | 4.3%, 93%, 2.6% | 1.2%, 72%, 27% | 1.1%, 7.1%, 92% | 0.2%, 0.4%, 99% |
| two to five | as good, 4% of the queries change | 29%, 71%, 0.0% | 15%, 85%, 0.0% | 41%, 59%, 0.0% | 97%, 2.4%, 0.7% | 98%, 0.0%, 2.4% |
| two to five | 5% better | 10%, 90%, 0.0% | 26%, 74%, 0.0% | 78%, 22%, 0.1% | 99%, 1.3%, 0.0% | 100%, 0.0%, 0.0% |
| more than five | 5% worse | 7.2%, 93%, 0.1% | 2.8%, 96%, 1.2% | 0.3%, 83%, 17% | 0.2%, 25%, 75% | 0.1%, 0.2%, 100% |
| more than five | as good, 4% of the queries change | 29%, 71%, 0.0% | 13%, 87%, 0.0% | 13%, 87%, 0.0% | 67%, 33%, 0.0% | 100%, 0.0%, 0.2% |
| more than five | 5% better | 0.4%, 100%, 0.0% | 7.8%, 92%, 0.0% | 43%, 57%, 0.0% | 95%, 5.0%, 0.3% | 99%, 0.0%, 1.0% |

In the rows as good, half of the queries that change get better. With 30 and 50 queries those that pass are mostly draws in which none changed. Where a new model brings other documents to every query, fewer pass: with one right passage and 30, 50 and 100 queries, 0.0%, 0.2% and 2.2% of those that are 5% worse, and 0.1%, 4.9% and 30% of those as good. One that is as good seldom fails: in at most 2.4% of the tries where few queries change, and in 3.4% where the results of two systems are mixed.

**The lower the Recall, the more queries it takes.** With the number beside the Recall, a candidate that brings other documents and changes no Recall passes in about 49% of the tries or more, and with a quarter more in about 99%:

| k | NQ | FiQA | ESCI | DBpedia-Entity | NFCorpus | WANDS |
|---|---|---|---|---|---|---|
| 10 | 0.70, 79 | 0.40, 139 | 0.27, 203 | 0.20, 273 | 0.17, 332 | 0.06, 512 |
| 20 | 0.81, 68 | 0.48, 115 | 0.40, 140 | 0.28, 195 | 0.21, 263 | 0.12, 387 |

That is about 56 divided by the Recall, and less where no query finds all that it has, as on WANDS. If it is too many, a larger k raises Recall, where the prompt has room.

## Groups

A class of queries that breaks while the others improve can pass every rule on the whole. Name the classes that must not break, such as part numbers, questions or a language, in a `-groups` file, and a candidate that breaks one fails:

- **Each group is judged by rules 2 and 3** as the whole is. The groups share the level: with G groups, each is tested at 0.025/G and shown with its 1 − 0.05/G interval, which is 98.75% for four. The whole's own rules stay as they are without groups.
- **A group of few queries cannot fail.** The least that can is 6 queries for one group, 7 for two or three, 8 for four to six and 9 for seven to twelve. When a group would pass even if none of its queries found anything, the summary says so. Give its queries to `-must`.
- **Name few groups.** Each further one lowers the level of all of them. A query may be in several groups, and one in none counts in the whole alone.
- **With `-max-drops`**, which counts the drops over all queries, a group is judged on its mean alone.
- **`-max-loss` holds for each group** too, a share as one of the group's own mean in the serving run.

What counts is how many queries of the class found something in the serving run, and how many of them break. These are the candidates that fail without `-groups` and with it, in draws of 50 queries and more from this repository's runs, with at most four groups. Some queries of a class get another query's results, and all others get better:

| Queries of the class that scored above 0 before | All of the class break | Half break | A third break |
|---|---|---|---|
| 1 to 4 | 1%, with it 2% | 0%, with it 1% | 0%, with it 1% |
| 5 to 7 | 12%, with it 42% | 2%, with it 4% | 1%, with it 2% |
| 8 to 11 | 44%, with it 99% | 9%, with it 18% | 3%, with it 6% |
| 12 to 19 | 71%, with it 100% | 32%, with it 53% | 14%, with it 22% |
| 20 to 49 | 74%, with it 100% | 46%, with it 75% | 29%, with it 48% |
| 50 or more | 91%, with it 100% | 76%, with it 94% | 58%, with it 79% |

Groups that say nothing, with each query put into one of 4 or of 10 at random, failed the 180 better pairs above in 2 of 72,000 tries. Of candidates as good as the serving run, they failed at most 1.8% over the seven datasets, and 2.8% on NQ, the one with the most. [D085](DECISIONS.md) has the reasons and all counts.

## Exit status and errors

| Exit status | Verdict |
|---|---|
| 0 | pass |
| 1 | an error, whose cause it prints |
| 2 | fail |
| 3 | cannot tell: [too few queries](#what-a-pass-takes), [too few judged documents](#documents-that-nobody-has-judged), or no relevant document in either run |

It is an error, with the line or flag named, when:

| Error | What to do |
|---|---|
| the serving run lacks a query with a relevant document that the candidate's run holds, as when the query is new to the qrels or the run was cut short | run production on the query and add the results to the serving run. Only for a query that production was run on and found nothing for, write the line `q7 Q0 none 1 0 none`, with `none` as the document, or `"q7": {}` in JSON. It scores the query 0 in production, so on a query that production was never run on it hides what the candidate loses |
| the run of a rebuild lacks such a query that the serving run holds | the same, with a search of the rebuild |
| a run or qrels file is CSV, or JSON of another form | [convert it](OWN-DATA.md#convert-a-json-or-csv-file) |
| one run was cut at fewer documents a query than another holds, and that changes the verdict, or a rebuild's run was cut below `-k` | save [as many documents](OWN-DATA.md#gate-a-change-on-your-own-queries) in every run, or as few |
| with `-metric`, a run was cut below k: it has k results for no query, or more than half of its queries have one smaller number and no more than a tenth have more | save k results for each query in every run. Where one search uses fewer on purpose, as a new prompt with fewer and longer passages does, fill each query up to k with lines of made-up documents below its own, such as `empty-4`, and give them the grade 0 if your qrels judge wrong documents too. Give the smaller depth that the error names only where both searches use no more: at 3, what a search that uses 5 finds at places 4 and 5 counts for nothing, and its loss stays hidden ([D123](DECISIONS.md)) |
| the answer to an `_msearch` lacks its queries, or two files differ in the text of a query | [save the queries](OWN-DATA.md#convert-a-json-or-csv-file) in the script that sends the searches, and record each run with the old text again; if the candidate rewrites queries, save the text that the user typed in both |
| a search of an `_msearch` failed, timed out or lost a shard or a cluster | send it again, once every shard is assigned and every cluster is reached |
| an answer of an `_msearch` lacks `timed_out` or the total of `_shards`, as with a `filter_path` | send the searches again without the filter and save the answer whole |
| more than 85% of the answers of an `_msearch`, and at least 3, hold more documents that the qrels list for another query than for their own, in their first 10 | save the queries in the order that they were sent; if they are, the search mostly finds what answers other queries, or most of a very small corpus is judged; a JSON run that names its queries is not checked |
| a line of a TREC file has too many fields, as when an ID holds a space | write the file as JSON |
| a file is in UTF-16, as `>` writes one in Windows PowerShell 5.1 | save it as UTF-8 |
| a file is compressed with bzip2, xz or zstd | decompress it, or compress it with gzip |
| a line after the first starts with a UTF-8 byte order mark, as in two files joined | remove the mark from the line the error names |
| the file of `-groups` or `-must` holds no entry, so it would judge nothing | write its lines, or leave the flag out |
| the qrels judge no document relevant | give relevant documents a grade above 0 |
| a run writes a query ID of the qrels, or the IDs of 3 or more judged documents, in another way, without the leading zeros or with `.0` after it, as a table does that reads the IDs as numbers | keep the IDs as text in every file, as `dtype=str` does in pandas. Where 7 and 007 are both IDs of yours, the error says what to add |
| the serving run and the candidate's both lack more than half of the queries with a relevant document and hold queries that the qrels lack | write the qrels' query IDs into the runs, or take the queries that were not run out of the qrels |
| a run shares no query ID with the qrels | write the qrels' query IDs into the run |
| a run's top 10 holds no document the qrels judge for any query | write the qrels' document IDs into the run, unless it found no judged document. The error shows an ID of each |
| a run's score rises with the rank in most queries, as a distance does | for a distance, write the negated distance. If users see the order of the ranks, as after a reranker, write minus the rank as the score. Write 0 as the rank only if users see the order of the scores, and list the documents in that order |
| in some query of a run a document has a higher score than one at an earlier rank, where the ranks of that query are whole numbers and all different, as when a reranker wrote its rank and left the first search's score | the gate orders a run by score. If users see the order of the ranks, as after a reranker, write minus the rank as the score. Write 0 as the rank only if users see the order of the scores, and list the documents in that order |
| every line of most of a run's queries has the same score and the order is in the rank column, or a JSON file's own order, alone | write a score that falls with the rank, such as the negated rank |
| a run lists a document twice for a query, as where the hits are passages of documents | keep the document's line with the highest score |
| a score has a decimal comma, or a grade is no whole number | write the score with a point, `0.9`, and the grade as `1` |
| `-min-change` is given | write the `-max-loss` that the error names |
| a flag other than `-baseline` is given twice, of which the last alone would count | give it once; `-must` and `-groups` take one file each, with all lines |
| an argument has no flag, as when the shell expands `-baseline rebuild-*.run` | give each run its own `-baseline` |

## The summary

The gate prints a summary to stderr. This one has six queries, five of them in two groups, one `-must` query and `-max-drops 0`. The candidate lacks one query, loses the `-must` query's relevant document and drops 0.5 or more on three queries, those two among them:

```text
gate: 6 queries, nDCG@10 0.8333 to 0.5218, change -0.3115 [-1.0000, +0.4744]; 1 better, 1 equal, 4 worse, 3 worse by at least 0.5, 1 better by at least 0.5
gate: unjudged share of the top 10: baseline 0.1667, candidate 0.5278
gate: on judged documents only: nDCG@10 0.8333 to 0.8333, change +0.0000 [-0.6637, +0.6637]
gate: groups: 2, each judged at p 0.0125, 0.025 shared over them, and shown with its 97.5% interval
gate: group nav: 2 queries, nDCG@10 1.0000 to 0.2500, change -0.7500 [-1.0000, +1.0000]; 0 better, 0 equal, 2 worse, 2 worse by at least 0.5, 0 better by at least 0.5
gate: group nav would pass even if none of its 2 queries found anything; give them to -must, which judges each alone
gate: group tail: 3 queries, nDCG@10 1.0000 to 0.5436, change -0.4564 [-1.0000, +1.0000]; 0 better, 1 equal, 2 worse, 1 worse by at least 0.5, 0 better by at least 0.5
gate: group tail would pass even if none of its 3 queries found anything; give them to -must, which judges each alone
gate: 1 queries missing from the candidate run, scored 0: q5
gate: worst queries: q2 1.0000 to 0.0000, q5 1.0000 to 0.0000, q1 1.0000 to 0.5000, q4 1.0000 to 0.6309
gate: q2: relevant documents that fell: r2 from place 1 to 11
gate: q5: relevant documents that fell: r5 from place 1 to none
gate: q1: relevant documents that fell: r1 from place 1 to 3
gate: q4: relevant documents that fell: r4 from place 1 to 2
gate: fail: searches of -must with no relevant document left in the top 10: 1, q2
gate: fail: searches that got much worse: 3, more than -max-drops 0; each lost at least 0.5 on nDCG@10's scale from 0 to 1
```

- **The first line** covers all queries: the mean nDCG@10 of the serving run and of the candidate, the change with its paired t 95% interval, the numbers of queries better, equal and worse, and the numbers of large drops and large gains. A line then gives the level and the interval of [the groups](#groups), and each group has a line of the first one's form.
- **Unjudged share** is the share of each run's top 10 that the qrels do not judge.
- **On judged documents only** gives the change with those documents left out of both runs, as `trec_eval -J` scores them. When it is much higher than the first line's change, the candidate ranks documents that nobody has judged above good ones. When it is lower, the serving run ranks more of them above its relevant ones, and what the candidate gains by dropping them is real only if they are bad. No rule reads this line, since a run cut at 10 documents loses here what it moved below them.
- **The sign test** has a line without `-max-drops`, after the third. Here it would be `gate: sign test of the 3 queries worse by at least 0.5 against the 1 better by as much: p 0.312, above 0.025`, and the last line would name the missing query, q5.
- **Missing queries** have a line for each run that lacks some, with their number and the first five, and another for those that the run holds without a result, as `"q7": {}` or the line of the document `none` says. Both score 0.
- **A line that starts with `gate hint:`** says what may be wrong with the files or the flags. The verdict does not depend on it. There are three: the answer to an `_msearch` was taken in the order of its hits; the qrels hold grades above 1 and none of 0 or below, so that every judged document counts as relevant, which is right where you listed useful documents alone; and `-max-loss` accepts a loss as large as the serving run's mean, as `-max-loss 1` does where 1% was meant.
- **Queries that the qrels lack** have a line with their number and the first five when the serving run or the candidate's holds some, since a query taken out of the qrels no longer counts. Runs that hold more such queries than the qrels hold queries have no such line.
- **Worst queries** names the five that lose the most, the largest drop first, with their nDCG@10 in the two runs. A `-worst` below 5 shortens it. A line for each then says which relevant documents of the serving run's top 10 it lost or let fall, and from which place to which: `none` when the candidate's run does not hold the document. Equal scores stand in trec_eval's order, by document ID descending, which may not be your engine's. The line names three documents, and the report all.
- **The last lines** are `gate: fail:` with a reason, one for each rule that the candidate or a group fails, or one line `gate: pass:` or `gate: cannot tell:`. A reason says what happened to the searches, then names the rule, and that of a group ends with its worst five queries. The line of a pass, and that of `cannot tell` for [too few queries](#what-a-pass-takes), gives the lower end of the interval beside the accepted loss and says where that comes from:

```text
gate: cannot tell: the average search changed by +0.1057, the 95% interval reaches down to -0.0388, and a loss of at most 0.0385 is accepted (5% of 0.7693, the default of -max-loss); about 41 more judged queries like these would settle it either way
```

An interval knows only the changes among these queries. When none of them changes it is [0, 0], which passes and says little about other searches.

## Rebuilds of an approximate index

A rebuild moves no query when both runs search the same build of the index, or a deterministic one such as exact search, so any large drop between such runs is the change's own.

When the candidate's run comes from a new build of an approximate index, the rebuild alone moves queries. Build the serving index three more times with other seeds, run the queries on each, and give each run after a `-baseline` of its own, the serving run first:

```bash
gate -qrels qrels.txt -baseline serving.run -baseline rebuild-1.run -baseline rebuild-2.run -baseline rebuild-3.run -candidate candidate.run
```

The gate compares each of these runs with each other one and allows for what it finds:

- **Large drops:** as many are allowed as the most it counts from one of these runs to another, whatever the sign test gives, or `-max-drops` if that is given and more. Rule 4 still fails a candidate whose run lacks a query.
- **The mean:** a loss is accepted, proven or not, that is as large as the largest from one of these runs to another, or the [accepted loss](#what-a-pass-takes) if that is larger.

A group of `-groups` is allowed what the rebuilds move among its own queries. The summary and the report name the pair of each.

On NQ, BM25 fused by RRF with BGE-base on HNSW at ef 100 has 13 to 33 queries drop by 0.5 or more between two builds that differ only in their seed, and its mean nDCG@10 changes by at most 0.0040 (12 ordered pairs; 5 to 48 drops over all eight models of the [study](STUDY.md)).

## In CI

This GitHub Actions workflow gates each pull request. `search/run-queries.sh` stands for your own script, which runs the judged queries on the changed search and prints a run:

```yaml
name: search-gate
on: pull_request
permissions:
  contents: read
jobs:
  gate:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7
      - run: search/run-queries.sh > candidate.run
      - uses: sHyanorn/retrieval-lab@gate-v0.8.0
        with:
          qrels: search/qrels.txt
          queries: search/queries.json
          baseline: search/serving.run
          candidate: candidate.run
```

`search/serving.run` is what the same script prints for the search in production. Commit it beside the qrels, and replace it with `candidate.run` when that candidate is released, never before: a serving run taken from a candidate that failed hides what it lost. Run the script on production again as well when its documents or the judged queries change, so that both runs search the same documents.

**What the action does.** It downloads the [binary](#install) of its own version for the runner's system, checks it against `SHA256SUMS`, runs the gate and ends with its [exit status](#exit-status-and-errors). [action.yml](../action.yml) has each step. It has these inputs, and none has to be there:

| Input | What it is |
|---|---|
| `qrels`, `queries`, `baseline`, `candidate`, `groups`, `must` | the files of the [flags](#flags) of these names. Leave `queries` out if you have no file with the texts |
| `flags` | further flags, such as `-metric recall@20 -max-loss 3%`, split at the spaces |
| `command` | what to run in place of the gate, such as [`python3 judge.py`](OWN-DATA.md#judge-a-list-of-questions-with-answers) |
| `name` | the name under which the run keeps the files, `gate-report` without it. Two gates in one workflow need two names |

**What you see.** The reasons for a failure, or the last line of the summary with the exit statuses 1 and 3, stand on the pull request's page as errors. The first reason ends with the three queries that lost the most. [Hints](#the-summary) stand there as warnings with every verdict. With a pass it also warns of the queries that one of the two runs lacks, of those for which the serving run holds no result or the candidate found nothing, and where the document IDs or texts may have changed. The run's page has the whole summary. These lines hold the texts of your queries where you give them, and in a public repository everyone can read the log of a job.

**What the run keeps.** `gate-report` holds the [report](#the-json-report), the candidate's run and the [page](#judge-in-a-browser) with the documents that are left to judge. In a public repository anyone who is signed in to GitHub can download it, with the texts of your documents where the runs hold them.

**When the queries cannot tell,** the job is red too. The last line says how many documents or queries to judge. To let such a release through, give the step of the gate `id: gate` and `continue-on-error: true`, and put this step after it:

```yaml
      - if: steps.gate.outcome == 'failure'
        run: jq -e '.verdict == "cannot tell" and .to_judge == [] and .more_queries > 0' report.json
```

It stops at a failure, while [documents are left to judge](#documents-that-nobody-has-judged), where more queries [would probably not pass](#what-a-pass-takes) the candidate, and with fewer than 6 queries.

**With another CI,** these lines do the same on Linux x86-64, and the job ends with the gate's status:

```bash
curl -fsSLO "https://github.com/sHyanorn/retrieval-lab/releases/download/gate-v0.8.0/{gate-linux-amd64,SHA256SUMS}"
sha256sum --ignore-missing -c SHA256SUMS && install gate-linux-amd64 gate
./gate -qrels search/qrels.txt -queries search/queries.json -baseline search/serving.run -candidate candidate.run -out report.json -judge judge.html
```

Keep the gate out of a pipe: in `gate ... | tee`, most shells take the exit status of `tee`, and a failed candidate turns the job green.

## Over many releases

A verdict on one release can be wrong, and over a season the errors add up. These numbers come from this repository's own runs: pairs of its search systems on six English test collections, judged on queries drawn at random from each collection, whose queries all together give the truth. [D093 and D094](DECISIONS.md) have every count. Two things differ for releases of your own:

- **You see less** where your judged queries are no fair sample of your searches, and they seldom are.
- **You see more** where a release moves the queries little or mostly one way, as the change of one setting often does. Two systems move many queries far in both directions, and that noise hides the mean.

**Some releases that change nothing fail.** In 3,000 seasons of 12 releases for each number of queries, every query was as likely to gain as to lose, and the four groups were drawn at random. These seasons had at least one failure:

| Judged queries | By default | With four groups | With `-max-drops 0` |
|---|---|---|---|
| 25 | 21% | 22% | 80% |
| 50 | 25% | 29% | 85% |
| 100 | 29% | 37% | 91% |
| 300 | 30% | 42% | 99% |

**A slow slide can ship.** The accepted loss is that of one release, so eight releases that each lose a little can all pass. Here a loss of 0.03 to 0.07 comes in eight releases, each with an eighth of it, and only a release that passes ships. How much ships depends on how the loss is spread. When each query changes once, in one of the eight, a release moves few queries by all they lose, and shows little. When every query changes by an eighth each time, every release shows the loss about as plainly as all eight together. Releases of your own mostly lie between the two. This is the part of the loss that ships, gated against the run released last, and against the season's first run too:

| Judged queries | Each query changes once | And against the first run | Every query changes each time | And against the first run |
|---|---|---|---|---|
| 25 | 58% | 55% | 67% | 18% |
| 50 | 61% | 47% | 55% | 17% |
| 100 | 69% | 42% | 32% | 13% |
| 300 | 65% | 37% | 5.7% | 3.2% |

**Where a slow slide matters, gate against the season's first run too,** in a call of its own, and release only what passes both. At 100 queries this keeps back 39% of the loss that ships without it when each query changes once, and 61% when every query changes each time. It costs releases that change nothing: at 100 queries 73% of them pass in place of 85% with the first spread, and 63% in place of 98% with the second. With 300 queries, 86% and 83% pass both.

Keep the run released last as the serving run of the first call. A further `-baseline` flag is for [rebuilds](#rebuilds-of-an-approximate-index) and would allow the loss.

## The JSON report

| Key | Value |
|---|---|
| `verdict` | "pass", "fail" or "cannot tell" |
| `pass` | true with the verdict "pass" alone |
| `failures` | a sentence for each rule the candidate or one of its groups fails, as the summary prints it; empty with the other two verdicts |
| `to_judge` | with "cannot tell", the [documents to judge](#documents-that-nobody-has-judged) before more queries: the `qid`, the `query`, its text where a file gives it, the `document`, its `text` where a run [gives it](#files), and its place in the top k of the `baseline` and of the `candidate`, 0 where it is not in it, and in both for a document of a rebuild's run alone; the last line says whether to judge the first 300 or all; else empty. Without `-qrels` it has every document of the two top k, and the report says nothing else |
| `max_loss` | the [accepted loss](#what-a-pass-takes) in the mean nDCG@k: the number of `-max-loss`, or its share of `baseline`, or what the rebuilds lose if that is more |
| `more_queries` | with "cannot tell", about how many more judged queries like these would settle the verdict, at most 1,000,000; 0 with the other verdicts, with fewer than 6 queries, where more would probably not pass the candidate, and where `to_judge` comes first |
| `metric` | the value of `-metric`, and only with it. Every nDCG@k below is then Recall@k, and a query is worse or better by `drop` when it lost every relevant document from its top k or found a first one |
| `k`, `drop`, `max_drops` | the values of `-k`, `-drop` and `-max-drops`; `max_drops` is −1 when `-max-drops` is not given. With `-metric` its depth and 0 |
| `drop_rule` | the rule that judged the large drops, `sign-test` or, with `-max-drops`, `max-drops` |
| `rebuild_floor` | with more than one `-baseline` only: the most queries worse by at least `-drop` from one baseline run to another, `worse_by_drop`, from the run `from` to the run `to`, and the most negative change in the mean, `change`, from `change_from` to `change_to` |
| `queries` | the number of queries of the qrels |
| `baseline`, `candidate` | the mean nDCG@k of the first baseline run and of the candidate run |
| `change`, `interval` | the candidate's mean minus the baseline's, and its paired t 95% interval within [−1, 1], the range of a change in nDCG@k and the interval of a single query |
| `better`, `equal`, `worse`, `worse_by_drop`, `better_by_drop` | the numbers of queries whose nDCG@k is higher, the same and lower in the candidate at four decimals, lower by at least `-drop`, and higher by at least `-drop` |
| `sign_test_p` | the p-value of the one-sided exact sign test of `worse_by_drop` against `better_by_drop`, whichever rule judged the large drops |
| `unjudged` | 1 − Judged@k as ir-measures computes it, for the first baseline run, `baseline`, and the candidate run, `candidate`: over the queries of the qrels, the mean share of the documents a run lists in a query's top k that the qrels do not list, a query the run lacks counting as wholly unjudged |
| `judged_only` | the mean nDCG@k of the first baseline run, `baseline`, and of the candidate run, `candidate`, their `change` and its paired t 95% `interval`, with the documents the qrels do not judge, or judge below 0, left out of each run before it is ranked, as `trec_eval -J` and ir-measures' `judged_only` score them |
| `groups` | for each group of `-groups`, in name order, its `name` and the keys from `queries` to `sign_test_p` over its queries, with the 1 − 0.05/G `interval` for G groups; with more than one `-baseline`, the `rebuild_floor` of its queries; `fails_if_all_zero`, false when the group would pass even if every query in it scored 0; and `pass`, false when it fails the candidate |
| `worst` | up to `-worst` queries worse in the candidate, the largest drop first, each with its `qid`, its `query`, `baseline`, `candidate` and `change`, and `fell`: each relevant `document` of the baseline's top k that stands lower in the candidate, its `grade`, and its place in the two runs, `from` and `to`, 0 when the candidate's run does not hold it |
| `missing_from_baseline`, `missing_from_candidate` | the IDs of the queries of the qrels that each run lacks or holds without a result, which score 0 |
| `must_lost` | the IDs of the `-must` queries whose top k lost every relevant document |
