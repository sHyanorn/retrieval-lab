# Changelog

Changes to `cmd/gate`, which the [Releases](https://github.com/sHyanorn/retrieval-lab/releases) page ships as `gate-v*`. The commit that releases a version dates its section: `## gate-vX.Y.Z - YYYY-MM-DD`.

## gate-v0.8.0 - 2027-01-21

Changes since gate-v0.7.0. **Some lines of the summary and some sentences of `failures` in the report read differently on the same files.** No verdict, no exit status and no other value of the report changes.

**Qrels in which every grade is 1 now get a line `gate hint:`,** where they judge at least 80% of the serving run's top 10. If you listed relevant documents alone, leave them as they are. If some of the documents are useless, give these the grade 0: a worse candidate can pass without it.

**What to do:**

- **If a script reads the lines of missing queries,** or of queries without a result, note that they now end with the names: `gate: 2 queries missing from the candidate run, scored 0: q7, q9`. `missing_from_candidate` in the report stays as it was.
- **If you copied the workflow,** it works as before. [One step](https://github.com/sHyanorn/retrieval-lab/blob/main/docs/GATE.md#in-ci), `uses: sHyanorn/retrieval-lab@gate-v0.8.0`, can take the place of its steps from `setup-go` on, but for your own script. If you keep the copy, add `missing from the candidate run` to its step `Warn on the pull request`. A candidate that did not run some of the queries can pass, and the pull request then names them.
- **If you have no judgements yet,** run the gate with `-judge judge.html` in place of `-qrels` and open the page that it writes.

### Changed

- **Each line that names a query has its text beside the ID,** the first 60 characters, where `-queries` or the answer to an `_msearch` gives it: `q197 "how do I return a bag"`. Before, the lines of relevant documents that fell had it alone, in full. The report has the whole text, as before ([D125](https://github.com/sHyanorn/retrieval-lab/blob/main/docs/DECISIONS.md)).
- The lines of queries that are missing from a run, or that it holds without a result, name the first five.
- Where more queries would probably not pass the candidate, the last line ends with `, so treat this as a failure`.
- `judge.py` in docs/OWN-DATA.md hands the questions to the gate, so that the lines show them. It writes the judgements as `quotes-qrels.json`, since `qrels.json` is the file that the new page saves.
- Without `-qrels` the error names `-judge`.

### Added

- **`-judge judge.html` writes a page to judge the results with,** in a browser. It shows each document of both top 10s beside its question, does not say which search found it, and saves the grades as the qrels. With `-qrels` it holds what the last line asks for, all documents of the list where that line asks for all, and the last line names the page ([D126 and D140](https://github.com/sHyanorn/retrieval-lab/blob/main/docs/DECISIONS.md)).
- **A GitHub action,** `uses: sHyanorn/retrieval-lab@gate-v0.8.0`, in place of the workflow to copy, which has left docs/GATE.md. It runs the released binary on Linux, macOS on Apple silicon and Windows, and shows the lines `gate hint:` on the pull request as the workflow did ([D128](https://github.com/sHyanorn/retrieval-lab/blob/main/docs/DECISIONS.md)).
- [docs/OWN-DATA.md](https://github.com/sHyanorn/retrieval-lab/blob/main/docs/OWN-DATA.md#start-without-judgements) says how long judging takes and what 50, 100 and 200 questions settle, and has Python that lets a language model judge beside a person. A model that leans to what the new search finds lets bad candidates pass ([D127](https://github.com/sHyanorn/retrieval-lab/blob/main/docs/DECISIONS.md)).
- A run may hold the texts of its documents, `{"q1": [{"id": "d1", "text": "text of the document"}]}`, the best first, as `judge.py` reads them. The gate took this form for an error before. `to_judge` in the report then has the `text`, and a line of the summary says where the two runs give a document different texts. Where the documents have a `score` and those of a query rise and fall more than once, or at all in a list of fewer than ten, the run is an error ([D142](https://github.com/sHyanorn/retrieval-lab/blob/main/docs/DECISIONS.md)).

## gate-v0.7.0 - 2027-01-14

Changes since gate-v0.6.0. **A candidate that found nothing for a query no longer fails for that alone.** It scores 0 there, as with results that are not relevant, and the interval and the large drops judge it. On files without such queries every verdict stays without the new option, but for one case with `-k` above 10.

**With `-k` above 10 a candidate that passed can now get `cannot tell`,** where only its own first 10 documents were judged, and not the serving run's. gate-v0.6.0 looked at the top k alone, of which less than 80% is judged then. Judge all documents of `to_judge` in the report and run the same command again, or gate at the depth to which you judged. In draws from six public collections a candidate that loses 5% or more of its nDCG@20 passed in 41.73% of the draws so judged, and now in 0.02% ([D139](https://github.com/sHyanorn/retrieval-lab/blob/main/docs/DECISIONS.md)).

**What to do:**

- **If your runs are TREC files,** let the export write the line `q7 Q0 none 1 0 none` for a query that was run and found nothing, and end with an error where a search failed. A run without a line for it still fails, since it may have been cut short, and the failure now says what to write. In JSON it is `"q7": {}`. Never write it for a search that failed: a candidate that is the serving run but for 2% of failed searches passes in 53% of the tries of 300 queries, where 4.5% passed before ([the table](https://github.com/sHyanorn/retrieval-lab/blob/main/docs/GATE.md#rules)).
- **If no query may come back empty,** add a step after the gate's: `jq -e '.missing_from_candidate == []' report.json`. No option does it for all queries. `-must` does for those that you list, and `-max-drops 0` for those that scored 0.5 or more.
- **If you copied the workflow,** add its new step `Warn on the pull request`. A green job then says on the pull request's page for which queries the candidate found nothing, how many queries the serving run holds nothing for, and that a release was let through though the queries cannot tell. Copy the step `Keep the report` too: it now keeps the candidate's run, which becomes the serving run with the release.

### Changed

- **A query with an empty answer in the candidate's run scores 0,** where one that had scored 0.5 or more failed the candidate. The last line says how many such queries there are and names the first five: `; the candidate found nothing for 2 queries that scored above 0 in the baseline run: q7, q9`. The more queries a team judged, the more good candidates failed for a single one ([D112](https://github.com/sHyanorn/retrieval-lab/blob/main/docs/DECISIONS.md)).
- **The line of a pass says what the queries leave open where none of them got another document,** by nDCG too: `; the top 10 of every query holds the same documents in both runs; with 30 judged queries, up to 9.5% of all queries may still get others (95% confidence)`. Such a candidate passed before as well, and the verdict, the exit status and the report stay ([D121](https://github.com/sHyanorn/retrieval-lab/blob/main/docs/DECISIONS.md)).
- **A change of 0 is 0** in the report and in every line. Where the same scores stood at other queries, the last place of their sums could differ, and `change` was `-1.11e-16` or the line said `-0.0000`. With `-max-loss 0` such a change between two builds of an index stood as the accepted loss. No verdict changes ([D124](https://github.com/sHyanorn/retrieval-lab/blob/main/docs/DECISIONS.md)).
- The failure for queries that the candidate's run lacks says to run them again if they were left out or the search failed, and which line to write where it ran and found nothing.

### Added

- **`-metric recall@20` judges whether the right results are among the first 20, whatever their place,** or among as many as you name. It is for passages that go into the prompt of a language model and for a first stage before a reranker. nDCG@10 fails a candidate there that only changes the order, and can pass one that loses the passage at place 8. A query counts as lost when no relevant document is left in its top k ([D105](https://github.com/sHyanorn/retrieval-lab/blob/main/docs/DECISIONS.md)). [docs/GATE.md](https://github.com/sHyanorn/retrieval-lab/blob/main/docs/GATE.md#recall-in-place-of-ndcg) has its rules, and how often each verdict comes.
- With it, a candidate that finds the same documents for every query passes, and the gate says when a run was cut above k, when Recall cannot reach 1 by your judgements, and when the document IDs may have changed, as they do after the documents were cut into other passages ([D107 and D108](https://github.com/sHyanorn/retrieval-lab/blob/main/docs/DECISIONS.md)). The line on the document IDs starts with `gate hint:`, so the workflow shows it on the pull request.
- [docs/OWN-DATA.md](https://github.com/sHyanorn/retrieval-lab/blob/main/docs/OWN-DATA.md#judge-a-list-of-questions-with-answers) has `judge.py`, which judges a list of questions with answers and runs the gate on it. It judges the answer and not the passage, so the judgements stay right when the passages change, and when one prompt takes fewer passages than the other ([D122](https://github.com/sHyanorn/retrieval-lab/blob/main/docs/DECISIONS.md)). It stops at a question number that stands twice in a file, of which Python would keep the last alone. Give a new question a new number, and leave the old ones theirs ([D139](https://github.com/sHyanorn/retrieval-lab/blob/main/docs/DECISIONS.md)).
- The report has `metric`, with `-metric` alone.

## gate-v0.6.0 - 2027-01-07

Changes since gate-v0.5.0. **A candidate that failed with exit status 2 can now get `cannot tell`, 3,** when the qrels judge at least 80% of the serving run's top 10 and its loss may come from documents that they do not judge. Where they judge less of it, nothing changes, and so it is with most qrels that list relevant documents alone, such as purchases or clicks. The second line of the summary shows the unjudged share.

**A candidate that passed can now get an error, 1, or `cannot tell`, 3, in five cases.** In each of them gate-v0.5.0 passed worse candidates without a word. On all other files a candidate that passed still passes.

| The pass came from | Now | What to do |
|---|---|---|
| runs saved to different depths, where that decides the verdict | an error | save the first 100 documents of each query in both |
| a run whose ranks say another order than its scores in some query, as when a reranker writes its rank and leaves the first search's score, or from the answer to an `_msearch` with `sort` that was converted to a TREC file | an error | if users see the order of the ranks, as after a reranker, write minus the rank as the score, or give the answer to the `_msearch` as it is; write 0 as the rank only if users see the order of the scores, and list the documents in that order |
| qrels with a 0 in them that judge the candidate's top 10 and not the serving run's | `cannot tell` | judge all documents of `to_judge` in the report, add them to the qrels and run the same command again |
| a flag given twice, such as `-must a.txt -must b.txt`, of which only the last counted | an error | give it once, with one file that holds all lines |
| two runs that both score 0, as when query IDs count from 0 in the runs and from 1 in the qrels | `cannot tell` | write the same IDs in all files; the last line shows one of each side |

**What to do about the new `cannot tell` in place of a failure:**

- **If your workflow lets status 3 through** with `|| [ $? -eq 3 ]`, change that line, or it lets such candidates through as well, a search that returns random results among them. This one stops at them: `|| { [ $? -eq 3 ] && jq -e '.to_judge == [] and .more_queries > 0' report.json; }`. It needs `-out report.json`. It lets fewer through than your line did with gate-v0.5.0: it stops at every `cannot tell` with documents left to judge, and where the last line says that more queries would probably not pass the candidate.
- **If you get the new line,** judge the documents of `to_judge` in the report, from the top, add them to the qrels and run the same command again. The candidate then passes, fails, or needs more queries.
- **If you threw a new search away** because the gate failed it on judgements made from the old one's results, gate it again.

**Why:** most teams start with judgements of what the serving search found, and a better search finds other documents. With 100 queries and the serving run's top 10 judged, gate-v0.5.0 failed 30% of the better candidates on five public collections and all of them on Wayfair's product searches. **What it costs:** on such judgements a worse candidate gets `cannot tell` too, even a broken one, until the list is judged. The line says how many of the known relevant documents it lost, which are nearly all where the search is broken ([D100](https://github.com/sHyanorn/retrieval-lab/blob/main/docs/DECISIONS.md)). Once the list is judged, a candidate that loses 5% to 8% passes in 1.7% of the draws that start with 50 queries and in 1.0% with 100, on six public collections and with queries added as the last line asks. gate-v0.5.0 passed 0.2% or fewer, since it failed most new searches on such judgements, 38% and 45% of the better ones among them ([D116](https://github.com/sHyanorn/retrieval-lab/blob/main/docs/DECISIONS.md)).

### Changed

- **A pass needs judgements of both searches.** What the serving run alone found counts as not relevant while nobody has judged it. In draws from six public collections a candidate that loses 5% or more passed in 50% of the draws when only its own top 10 was judged. Once the whole list is judged, 0.5% of these pass. Judge all of it before you run the gate again: in rounds of 300 documents 4.2% passed. The rule holds where the qrels have a grade of 0 or below and judge at least 80% of the candidate's top 10 and less than 80% of the serving run's or a rebuild's. On complete judgements near that line it can ask for some documents that change nothing ([D136](https://github.com/sHyanorn/retrieval-lab/blob/main/docs/DECISIONS.md)).
- **A run whose ranks contradict its scores, a flag other than `-baseline` given twice, and two runs without a relevant document** no longer pass ([D135 and D137](https://github.com/sHyanorn/retrieval-lab/blob/main/docs/DECISIONS.md)).
- An error in the flags is the last line that the gate prints, without the usage after it, so that the workflow shows it on the pull request. The error for document IDs that are not the qrels' shows one of each.
- The summary has a line of its own for queries that a run holds without a result, such as `"q7": {}`. It called them missing from the run.
- **A failure by the large drops or by the mean stands only if the candidate also fails with each unjudged document at the average grade of the judged ones at its place in the serving run.** Else the verdict is `cannot tell`, and the last line says how many documents to judge: `gate: cannot tell: the loss may come from documents that nobody has judged; the candidate's top 10 lacks 137 of the 741 relevant ones in the baseline's; to_judge in the report lists 1276: judge the first 300 and gate again`. The rule holds back where more than 0.2 of the serving run's top 10 is unjudged. A lost `-must` query and missing results fail as before.
- **Where the queries cannot tell, the last line asks for the unjudged documents of both top 10s before it asks for more queries,** where the qrels judge at least 80% of the serving run's top 10. They are in `to_judge`, and `more_queries` is 0 until none is left. The verdict is the same as before. In draws from five public collections a better candidate took a third of the judgements for each right verdict that asking for more queries first took. One that loses more than 5% took about as many ([D116](https://github.com/sHyanorn/retrieval-lab/blob/main/docs/DECISIONS.md)).
- **Runs saved to different depths, such as 12 documents a query and 10, are an error where that changes the verdict,** as it can where scores are equal. This holds for the runs of rebuilds too. The summary has a line where only the scores change, and where a run was cut below `-k`. [Save the first 100 in both](https://github.com/sHyanorn/retrieval-lab/blob/main/docs/OWN-DATA.md#gate-a-change-on-your-own-queries) ([D119](https://github.com/sHyanorn/retrieval-lab/blob/main/docs/DECISIONS.md)).
- The errors for a run that lacks queries, for one whose order is in the ranks alone and for a TREC line with too many fields say what to write in JSON too.
- The error for scores that rise with the rank says what to do where they are no distances. If users see the order of the ranks, as after a reranker, write minus the rank as the score. Write 0 as the rank only if users see the order of the scores, and list the documents in that order.
- The binaries are built with Go 1.27.5. With Go up to 1.27.4 a made-up JSON file can take far more memory and time than its size ([GO-2026-7038](https://pkg.go.dev/vuln/GO-2026-7038)).

### Added

- **Lines that start with `gate hint:`** in the summary, which leave the verdict as it is. They come where the qrels have grades above 1 and none of 0 or below, so that every judged document counts as relevant, which is right for a list of useful documents alone; where `-max-loss` accepts a loss as large as the serving run's mean, as `-max-loss 1` does where 1% was meant; and where the answer to an `_msearch` was taken in the order of its hits. A new step of the workflow in [docs/GATE.md](https://github.com/sHyanorn/retrieval-lab/blob/main/docs/GATE.md#in-ci), `Show hints on the pull request`, shows them as warnings, also where the job is green ([D138](https://github.com/sHyanorn/retrieval-lab/blob/main/docs/DECISIONS.md)).
- `to_judge` in the report, the documents to judge, with their places in both runs. [docs/GATE.md](https://github.com/sHyanorn/retrieval-lab/blob/main/docs/GATE.md#documents-that-nobody-has-judged) says what to do with it.
- **The summary and the report say which relevant documents were lost or fell** in the queries that got worst, and from which place to which: `gate: q2: relevant documents that fell: d7 from place 1 to 14, d9 from place 2 to none`. In the report they are in `fell` of each query of `worst`. Both show the text of the query where `-queries` or an `_msearch` gives it ([D101](https://github.com/sHyanorn/retrieval-lab/blob/main/docs/DECISIONS.md)).
- **A red job says why on the pull request's page,** with every reason for a failure, by a new step of the workflow in [docs/GATE.md](https://github.com/sHyanorn/retrieval-lab/blob/main/docs/GATE.md#in-ci), `Say why on the pull request`. Another, `Keep the report`, uploads the report, which has the documents to judge. Copy both.
- **The gate reads JSON as it is,** a run `{"q1": {"d1": 0.9}}` and qrels `{"q1": {"d1": 1}}`, where it was an error that asked for a conversion. IDs may hold spaces there. What it refuses in a TREC file it refuses in JSON: IDs written another way, a document given twice, scores that rise with the rank, qrels without a relevant document ([D099](https://github.com/sHyanorn/retrieval-lab/blob/main/docs/DECISIONS.md)).
- **It reads the answer of Elasticsearch or OpenSearch to an `_msearch`,** [saved with the queries that were sent](https://github.com/sHyanorn/retrieval-lab/blob/main/docs/OWN-DATA.md#convert-a-json-or-csv-file). It stops at a search that failed, timed out or lost a shard or a cluster, where most answers belong to other queries ([D104](https://github.com/sHyanorn/retrieval-lab/blob/main/docs/DECISIONS.md)), and where the text of a query differs between two files ([D115](https://github.com/sHyanorn/retrieval-lab/blob/main/docs/DECISIONS.md)). Where a hit has a higher score than one before it, as with `sort`, it takes the whole file in the order of its hits ([D135](https://github.com/sHyanorn/retrieval-lab/blob/main/docs/DECISIONS.md)). The script of [docs/OWN-DATA.md](https://github.com/sHyanorn/retrieval-lab/blob/main/docs/OWN-DATA.md#convert-a-json-or-csv-file) that did this is gone; its TREC files read as before. It did not see a shard that was not assigned, which OpenSearch does not count as failed (tried with 2.19.3; Elasticsearch 8.18.0 does, [D114](https://github.com/sHyanorn/retrieval-lab/blob/main/docs/DECISIONS.md)). If you made a run with it while a shard was not assigned, record it again. An answer that you kept shows it: `successful` is below `total` in its `_shards`. The gate also stops at an answer that was saved without `timed_out` or `_shards`, as with a `filter_path`.

## gate-v0.5.0 - 2026-12-31

Changes since gate-v0.4.0. **A CI job that was green can now be red with the new exit status 3, `cannot tell`.** Every candidate that failed on the same files still fails, with exit status 2.

**What 3 means:** no rule fails the candidate, and the judged queries do not show that its average loses at most 5% of the serving run's. gate-v0.4.0 passed it. With few queries that was nearly every candidate: on 100 queries of Amazon's product search data it passed one that is 13% worse in 31 of 100 draws.

**What to do,** whichever suits you:

- Judge more queries, 100 at least. The last line says about how many more would settle it. Add that number and judge once more, since judging after every small batch lets more bad candidates pass. A new engine or model can take several hundred: with 100 queries, such candidates still got 3 in 23% of the draws on Wayfair's product searches and in 41% on Amazon's.
- Where a week has too few queries, [judge several weeks together](https://github.com/sHyanorn/retrieval-lab/blob/main/docs/GATE.md#what-a-pass-takes).
- Say what loss you accept, as in `-max-loss 10%`. Choose it before you see a result.
- Let these releases through as before: end the gate's line in the workflow with `|| [ $? -eq 3 ]`.

**If your CI file has `-min-change`,** the gate stops with exit status 1 and says what to write: `-max-loss 0.02` in place of `-min-change -0.02`, nothing in place of 0, and `-max-loss 0` where you asked for a gain. A number such as 0.02 can be a large loss where scores are low: it is 4% of a search that scores 0.45 and 25% of a recommender that scores 0.08. If in doubt, write `-max-loss 5%`.

### Changed

- **Three verdicts in place of two:** pass, 0, fail, 2, and cannot tell, 3. Errors keep 1. A candidate passes when no rule fails it and the lower end of the 95% interval of the change is not below minus the accepted loss, 5% of the serving run's mean by default ([D095](https://github.com/sHyanorn/retrieval-lab/blob/main/docs/DECISIONS.md)). Fewer than 6 queries never pass.
- `gate: pass` is now `gate: pass:` with the lower end of the interval and the accepted loss, and `gate: cannot tell:` is new. The sentence `these 25 queries do not rule out a loss of` is gone.
- `-max-loss` takes the place of `-min-change`. It gives the accepted loss, `0.02` or `3%`. With it, a loss that the queries prove passes too if it is no larger, as with `-min-change` before. Without it, a proven loss fails however small, as before.
- In the report, `max_loss` takes the place of `min_change`, and `pass` is false for `cannot tell` too. `failures` is then empty, so a script that reads it needs `verdict`.

### Added

- The report's `verdict`, "pass", "fail" or "cannot tell", and `more_queries`.
- [docs/GATE.md](https://github.com/sHyanorn/retrieval-lab/blob/main/docs/GATE.md#how-often-each-verdict-comes) says how often each verdict comes with 25 to 300 queries. On Wayfair's WANDS it was measured by criteria that were written down before the data was downloaded: of the candidates that lose more than 5%, 2.0% of the draws of 25 queries passed and 1.0% of those of 100 ([D096](https://github.com/sHyanorn/retrieval-lab/blob/main/docs/DECISIONS.md)). Amazon's ESCI and this repository's own runs stand beside it.
- [docs/GATE.md](https://github.com/sHyanorn/retrieval-lab/blob/main/docs/GATE.md#over-many-releases) recommends a second call against the season's first run where a slow slide matters. With the new verdict it keeps back 39% to 61% of the loss that would ship without it at 100 queries ([D097](https://github.com/sHyanorn/retrieval-lab/blob/main/docs/DECISIONS.md)).

### Fixed

- **The conversion in [docs/OWN-DATA.md](https://github.com/sHyanorn/retrieval-lab/blob/main/docs/OWN-DATA.md#convert-a-json-or-csv-file) stops at a search of an `_msearch` that timed out or lost a shard or a cluster,** and names its query. Elasticsearch and OpenSearch send what the others found and report no error. A serving run made from that scores too low, and a worse candidate passes. If you kept the answers of earlier runs, convert them again with the new script.

## gate-v0.4.0 - 2026-12-23

Changes since gate-v0.3.0. No rule changed. On the same files a verdict can differ only where the names of groups have spaces around them.

**If you followed the error of gate-v0.3.0 or gate-v0.2.0 and wrote the line `q7 Q0 none 1 0 none` for a query that production was never run on, run production on it, put its results in place of the line and gate again.** The line scores the query 0 in production, so the candidate can only gain on it, and a candidate that is worse can pass.

### Changed

- The error for a serving run or a rebuild's run that lacks queries says first to run production, or the rebuild, on them. The line `q7 Q0 none 1 0 none` is for a query that was run and found nothing ([D090](https://github.com/sHyanorn/retrieval-lab/blob/main/docs/DECISIONS.md)).
- **`gate: pass` goes on with a loss that the queries do not rule out,** the lower end of the interval of the whole and of the group whose interval reaches lowest: `gate: pass; these 25 queries do not rule out a loss of 0.2314 for the average search, on nDCG@5's scale from 0 to 1` ([D091](https://github.com/sHyanorn/retrieval-lab/blob/main/docs/DECISIONS.md)). A script that looks for a whole line `gate: pass` needs the exit status or the report's `pass`.
- Spaces around a group's name in the `-groups` file do not count. A name with a space at its end made a further group, and each group lowers the level of all.

### Added

- The summary names queries that the runs hold and the qrels lack, unless they outnumber the queries of the qrels, so that a query taken out of the qrels shows ([D092](https://github.com/sHyanorn/retrieval-lab/blob/main/docs/DECISIONS.md)).
- [docs/GATE.md](https://github.com/sHyanorn/retrieval-lab/blob/main/docs/GATE.md#over-many-releases) says how often a season of 12 releases that change nothing has a failure, how large a loss 25 to 300 queries show, what `-max-drops 0` adds and costs, and how much of a loss spread over eight releases ships, from 32% to 92% at 100 queries by the way it is spread. It also says how often the true loss is larger than the one a pass names ([D093, D094](https://github.com/sHyanorn/retrieval-lab/blob/main/docs/DECISIONS.md)).
- The GitHub Actions workflow of [docs/GATE.md](https://github.com/sHyanorn/retrieval-lab/blob/main/docs/GATE.md#in-ci) gives `-groups`.

### Fixed

- README.md and docs/GATE.md said to judge the candidate's new documents when the change on judged documents only differs from the change. That favours the candidate. Judge the documents that nobody has judged in the top 10 of both runs.
- The conversions of [docs/OWN-DATA.md](https://github.com/sHyanorn/retrieval-lab/blob/main/docs/OWN-DATA.md#convert-a-json-or-csv-file) write run.txt and end without an error when there are no qrels to convert.

## gate-v0.3.0 - 2026-12-23

Changes since gate-v0.2.0. Those under Changed can turn a verdict around or stop a comparison that gave one.

### Changed

- **The groups of `-groups` are judged.** Each is tested as the whole is, on its large drops and on its mean, and a group that fails fails the candidate ([D085](https://github.com/sHyanorn/retrieval-lab/blob/main/docs/DECISIONS.md)). gate-v0.2.0 printed their lines and could pass a candidate that broke one class of queries while the others improved: in draws from this repository's runs it passed 17% of those that broke every query of a class of which 20 or more had found something before, and this version none. When half of the class broke, it passed 39% and this version 15%. The groups share the level of 0.025, so with four each is tested at 0.00625, and the verdict on the whole is the same with groups and without. A group so small that it would pass even if none of its queries found anything is named in the summary; list its queries with `-must`. The sentence of a failed group ends with its worst five queries.
- In the report, a group's `interval` is the one it is judged by, 98.75% for four groups, where it was the 95% interval.
- **IDs that are not the qrels' are an error,** exit status 1, which shows one ID of the run beside one of the qrels ([D086](https://github.com/sHyanorn/retrieval-lab/blob/main/docs/DECISIONS.md)). gate-v0.2.0 scored such queries and documents 0 in both runs and could pass the candidate. The errors are a run that writes a query ID of the qrels, or the IDs of 3 or more judged documents, without the leading zeros or with `.0` after it, as a table does that reads the IDs as numbers, and a serving run and a candidate's that both lack more than half of the queries with a relevant document and hold queries the qrels lack.
- **The line `q7 Q0 none 1 0 none` means no result in every run.** The gate asks for it in a serving run whose engine finds nothing for a query. An export script then writes it for the candidate too, where gate-v0.2.0 took it for an answer, so that a query that had lost its results was no longer missing ([D087](https://github.com/sHyanorn/retrieval-lab/blob/main/docs/DECISIONS.md)). A query whose only document is `none` now counts as missing from the run, unless the qrels judge a document of that ID. The line of any other document is an answer as before.
- A file of `-groups` or `-must` without an entry is an error, where it judged nothing without a word.
- `-version` prints the version and the commit, `gate-v0.3.0, commit` and 12 digits, for a downloaded binary and after `go install` alike. It printed the Go module's version, such as `gate v0.0.0-20261222150022-c89354eda056`.
- The sentences of `gate: fail:` and of the report's `failures` first say what happened to the searches and then name the rule ([D088](https://github.com/sHyanorn/retrieval-lab/blob/main/docs/DECISIONS.md)). A script that searches them for the old words needs the new ones.

### Added

- [docs/GATE.md](https://github.com/sHyanorn/retrieval-lab/blob/main/docs/GATE.md#in-ci) has a GitHub Actions workflow that installs a fixed version, shows the summary and fails when the gate does.
- The conversion in [docs/OWN-DATA.md](https://github.com/sHyanorn/retrieval-lab/blob/main/docs/OWN-DATA.md#convert-a-json-or-csv-file) reads the answer of Elasticsearch or OpenSearch to an `_msearch`.
- The report gives each group's `sign_test_p`, `fails_if_all_zero`, false when the group would pass even if every query in it scored 0, and `pass`, and with more than one `-baseline` its `rebuild_floor`.

### Fixed

- The error for a score with a decimal comma, or a grade that is no whole number, says what to write in place of Go's `strconv.ParseFloat`.

## gate-v0.2.0 - 2026-12-23

Changes since gate-v0.1.0. Those under Changed can turn a verdict around or stop a comparison that gave one.

### Changed

- **The default verdict is less strict.** Without `-max-drops`, the queries worse by at least `-drop` fail the candidate only when they significantly outnumber the queries better by at least `-drop`, by a one-sided exact sign test with p at most 0.025 ([D082](https://github.com/sHyanorn/retrieval-lab/blob/main/docs/DECISIONS.md)). gate-v0.1.0 failed a candidate on a single such query; give `-max-drops 0` to keep that rule. A candidate whose run lacks a query that scored at least `-drop` in the baseline still fails, however few they are. In 180 pairs of this repository's runs whose second is better on the mean, the old default failed the second in 109 and the new one in 1.
- **Input that would give a wrong verdict is an error,** exit status 1, whose message says what to write instead. gate-v0.1.0 passed or failed the candidate on it. The errors are:
  - a first `-baseline` that lacks a query with a relevant document which the candidate's run holds ([D074](https://github.com/sHyanorn/retrieval-lab/blob/main/docs/DECISIONS.md)); for a query the engine finds nothing for, write a line of a document the qrels do not judge, such as `q7 Q0 none 1 0 none`;
  - a run that shares no query ID with the qrels, or whose top k holds no document the qrels judge for any query ([D074](https://github.com/sHyanorn/retrieval-lab/blob/main/docs/DECISIONS.md));
  - a run whose score rises with the rank in most of its queries, as a distance does; write the negated distance;
  - a run in which every line of more than half of the queries has the same score and the order is in the rank column alone ([D080](https://github.com/sHyanorn/retrieval-lab/blob/main/docs/DECISIONS.md)); write a score that falls with the rank;
  - qrels that judge no document relevant, on which every run scored 0;
  - a line after a file's first that starts with a UTF-8 byte order mark, as where two files that each start with one are joined; the mark joined the line's query ID, so its document or judgment was lost;
  - an argument that no flag takes, such as the second run of `-baseline rebuild-*.run` once the shell expands it;
  - `-k` below 1, `-max-drops` or `-worst` below 0 and `-drop` outside (0, 1].
- The interval of the change, which the rule on the mean reads, is the paired t 95% interval within [−1, 1], where it was a paired bootstrap of 10,000 samples ([D079](https://github.com/sHyanorn/retrieval-lab/blob/main/docs/DECISIONS.md)). For a candidate equal in quality to the baseline, the bootstrap's interval lay wholly below 0 in up to 4.9% of 4,000 trials at 6 to 100 queries, against 2.5% for a 95% interval, and the t interval's in at most 2.9%. One query's interval is [−1, 1], so the rule on the mean no longer fails a candidate on a single query.
- With more than one `-baseline`, the rule on the mean allows an upper end of the interval as low as the most negative change in the mean from one of these runs to another, when that is below `-min-change` ([D071](https://github.com/sHyanorn/retrieval-lab/blob/main/docs/DECISIONS.md)). gate-v0.1.0 held the candidate of a rebuilt index to `-min-change` alone.
- `max_drops` in the report is −1 when `-max-drops` is not given, where it was 0.
- A rebuild's run that lacks a query of the qrels with no relevant document, which scores 0 in every run, is no longer an error ([D074](https://github.com/sHyanorn/retrieval-lab/blob/main/docs/DECISIONS.md)).

### Added

- The summary and the report give the queries better by at least `-drop` beside those worse by as much, and the sign test's p-value. The report's keys are `better_by_drop`, `drop_rule`, which is `sign-test` or `max-drops`, and `sign_test_p` ([D082](https://github.com/sHyanorn/retrieval-lab/blob/main/docs/DECISIONS.md)).
- The summary names the five queries that lose the most, the largest drop first, with their nDCG@k in the two runs.
- The summary and the report's `unjudged` give the share of each run's top k that the qrels do not judge, 1 − Judged@k as ir-measures computes it ([D076](https://github.com/sHyanorn/retrieval-lab/blob/main/docs/DECISIONS.md)). A candidate failed by documents nobody has judged shows it. The verdict does not read it.
- The summary and the report's `judged_only` give the change in the mean and its interval with the documents the qrels do not judge left out of each run, as `trec_eval -J` scores them ([D077](https://github.com/sHyanorn/retrieval-lab/blob/main/docs/DECISIONS.md)). The verdict does not read them.
- BEIR's qrels, a dataset's `qrels/test.tsv` with a header line and three columns, read as TREC qrels with iteration 0 ([D081](https://github.com/sHyanorn/retrieval-lab/blob/main/docs/DECISIONS.md)).
- A file compressed with gzip reads as the file it holds ([D078](https://github.com/sHyanorn/retrieval-lab/blob/main/docs/DECISIONS.md)).
- `-version` prints the gate's module version, which ends with the commit the binary was built from.
- `gate-linux-arm64`, a binary for Linux on 64-bit Arm ([D072](https://github.com/sHyanorn/retrieval-lab/blob/main/docs/DECISIONS.md)).

### Fixed

- A file that starts with a UTF-8 byte order mark, as Windows PowerShell's `-Encoding utf8` and Excel's CSV UTF-8 write one, reads as the same file without it. The mark joined the query ID on the first line, so that line's document or judgment was lost.
- The error for a file in JSON, CSV or UTF-16, or compressed with bzip2, xz or zstd, names the format and what to do, where it was about the fields of the file's first line. [docs/OWN-DATA.md](https://github.com/sHyanorn/retrieval-lab/blob/main/docs/OWN-DATA.md#convert-a-json-or-csv-file) converts JSON and CSV ([D078](https://github.com/sHyanorn/retrieval-lab/blob/main/docs/DECISIONS.md)).
