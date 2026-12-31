package main

import (
	"bytes"
	"cmp"
	"fmt"
	"hash/fnv"
	"maps"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/sHyanorn/retrieval-lab/internal/eval"
)

// teams are the collections of D111: the questions of one article, over the
// passages of all, as many as a team writes by hand.
var teams = []struct {
	article string
	queries int
}{
	{"Normans", 30}, {"Packet_switching", 30}, {"Oxygen", 50}, {"Pharmacy", 50}, {"Kenya", 75}, {"Geology", 100}, {"Warsaw", 100}, {"Steam_engine", 100},
	{"Huguenot", 150}, {"European_Union_law", 200}, {"Rhine", 250}, {"Doctor_Who", 300},
}

// change is a case of D111: what a team has and what it does to its search.
type change struct {
	name, metric string
	qrels        eval.Qrels
	base, cand   eval.Run
	groups       func(qid string) string // a query's group for -groups, or nil
	must         bool                    // -must with the first five queries that the baseline answers, of which one is lost
	inAndOut     bool                    // one query of the collection loses its relevant documents, and one that had none gets one
	says         string                  // what the summary or the error has to hold
}

// under is whether the text falls into the first share of 100 parts.
func under(text string, share uint32) bool {
	h := fnv.New32a()
	h.Write([]byte(text))
	return h.Sum32()%100 < share
}

// each returns the run with the hits that f gives for each query.
func each(run eval.Run, f func(qid string, hits []eval.Hit) []eval.Hit) eval.Run {
	out := eval.Run{}
	for qid, hits := range run {
		out[qid] = f(qid, slices.Clone(hits))
	}
	return out
}

// movedTo returns the hits with the relevant documents of the places from first to
// last at place to, or without them for 0.
func movedTo(judged map[string]int, hits []eval.Hit, first, last, to int) []eval.Hit {
	var taken, rest []eval.Hit
	for i, h := range hits {
		if judged[h.DocID] > 0 && i+1 >= first && i+1 <= last {
			taken = append(taken, h)
		} else {
			rest = append(rest, h)
		}
	}
	if to == 0 {
		return rest
	}
	return slices.Insert(rest, min(to-1, len(rest)), taken...)
}

// changes are the cases of D111, on the passages of 400 characters, of 400 that
// share 100 with the next, and of 800.
func changes(small, lapped, large chunked) []change {
	hybrid := small.runs["hybrid"]
	lacking := func(share uint32) eval.Run {
		return each(hybrid, func(_ string, hits []eval.Hit) []eval.Hit {
			return slices.DeleteFunc(hits, func(h eval.Hit) bool { return under(h.DocID, share) })
		})
	}
	// called gives the documents their names in the text of the passages.
	called := func(c chunked, run eval.Run) eval.Run {
		return each(run, func(_ string, hits []eval.Hit) []eval.Hit {
			for i := range hits {
				hits[i].DocID = c.names["text"][hits[i].DocID]
			}
			return hits
		})
	}
	judged := func(c chunked) eval.Qrels {
		out := eval.Qrels{}
		for qid, judged := range c.qrels {
			out[qid] = map[string]int{}
			for doc, g := range judged {
				out[qid][cmp.Or(c.names["text"][doc], doc)] = g
			}
		}
		return out
	}
	// As docs/OWN-DATA.md has it: the first passage with the answer is the
	// document "answer", and every other keeps its name.
	answers := func(c chunked) eval.Run {
		return each(c.runs["hybrid"], func(qid string, hits []eval.Hit) []eval.Hit {
			if i := slices.IndexFunc(hits, func(h eval.Hit) bool { return c.qrels[qid][h.DocID] > 0 }); i >= 0 {
				hits[i].DocID = "answer"
			}
			return hits
		})
	}
	answer, some, both := eval.Qrels{}, eval.Qrels{}, eval.Qrels{}
	for qid, judged := range small.qrels {
		answer[qid], some[qid], both[qid] = map[string]int{"answer": 1}, maps.Clone(judged), maps.Clone(judged)
		for doc := range judged {
			if under(qid, 20) {
				some[qid][doc] = 0
			}
		}
		both[qid]["the whole article"] = 1
	}
	const ids, most, short, cut = "the document IDs changed", "can be at most", "queries with fewer than 10 results: 0 in the baseline run", "was cut there"
	names := func(qid string) string {
		if under(qid, 30) {
			return "names"
		}
		return "others"
	}
	return []change{
		{name: "the same search again", metric: "recall@10", qrels: small.qrels, base: hybrid, cand: hybrid},
		{name: "one question lost, another found", metric: "recall@10", qrels: small.qrels, base: hybrid, cand: hybrid, inAndOut: true},
		{name: "embeddings added to words", metric: "recall@5", qrels: small.qrels, base: small.runs["bm25"], cand: hybrid},
		{name: "embeddings in place of words", metric: "recall@10", qrels: small.qrels, base: small.runs["bm25"], cand: small.runs["dense"]},
		{name: "words alone in place of both", metric: "recall@20", qrels: small.qrels, base: hybrid, cand: small.runs["bm25"]},
		{name: "words in place of embeddings", metric: "recall@5", qrels: small.qrels, base: small.runs["dense"], cand: small.runs["bm25"]},
		{name: "5% of the passages missing", metric: "recall@10", qrels: small.qrels, base: hybrid, cand: lacking(5)},
		{name: "20% of the passages missing", metric: "recall@10", qrels: small.qrels, base: hybrid, cand: lacking(20)},
		{name: "passages that overlap", metric: "recall@10", qrels: lapped.qrels, base: lapped.runs["dense"], cand: lapped.runs["hybrid"]},
		{name: "longer passages, IDs by number", metric: "recall@10", qrels: small.qrels, base: hybrid, cand: large.runs["hybrid"], says: ids},
		{name: "longer passages, IDs from the text", metric: "recall@10", qrels: judged(small), base: called(small, hybrid), cand: called(large, large.runs["hybrid"]), says: ids},
		{name: "longer passages, the new ones judged", metric: "recall@10", qrels: judged(large), base: called(small, hybrid), cand: called(large, large.runs["hybrid"]), says: ids},
		{name: "longer passages, answers judged", metric: "recall@10", qrels: answer, base: answers(small), cand: answers(large)},
		{name: "a run cut at 5", metric: "recall@10", qrels: small.qrels, base: hybrid, says: cut, cand: each(hybrid, func(_ string, hits []eval.Hit) []eval.Hit { return hits[:5] })},
		{name: "a limit on the score", metric: "recall@10", qrels: small.qrels, base: hybrid, says: short, cand: each(hybrid, func(qid string, hits []eval.Hit) []eval.Hit {
			for i := 3; i < 10; i++ {
				if under(fmt.Sprint(qid, i), 20) {
					return hits[:i]
				}
			}
			return hits
		})},
		{name: "questions without an answer", metric: "recall@10", qrels: some, base: small.runs["bm25"], cand: hybrid, says: most},
		{name: "passage and article both judged", metric: "recall@10", qrels: both, base: small.runs["bm25"], cand: hybrid},
		{name: "another order of the first 100", metric: "recall@100", qrels: small.qrels, base: hybrid, cand: each(hybrid, func(_ string, hits []eval.Hit) []eval.Hit { slices.Reverse(hits); return hits })},
		{name: "places 6 to 10 lost, the others first", metric: "recall@10", qrels: small.qrels, base: hybrid, cand: each(hybrid, func(qid string, hits []eval.Hit) []eval.Hit {
			return movedTo(small.qrels[qid], movedTo(small.qrels[qid], hits, 6, 10, 0), 1, 5, 1)
		})},
		{name: "names lost, the others found", metric: "recall@10", qrels: small.qrels, base: hybrid, groups: names, cand: each(hybrid, func(qid string, hits []eval.Hit) []eval.Hit {
			if names(qid) == "names" {
				return movedTo(small.qrels[qid], hits, 1, 100, 0)
			}
			return movedTo(small.qrels[qid], hits, 1, 100, 1)
		})},
		{name: "a question of -must lost", metric: "recall@10", qrels: small.qrels, base: hybrid, must: true, cand: hybrid, says: "searches of -must with no relevant document left in the top 10: 1"},
	}
}

// TestRecallCases runs the command on each case of D111 for each collection, from
// what scripts/gate-chunks.py writes for the 48 articles of SQuAD's dev set, and
// writes results/gate-recall/cases.tsv: the Recall of the baseline over all
// questions of the article and the true change there, the verdict on the
// collection's questions, or "error", that of nDCG@10 without -metric, and
// whether the case says what it has to, "-" where it has to say nothing, and
// whether it says that IDs may have changed:
//
//	RL_RECALL_CASES=../retrieval-lab-data/squad-dev go test -run TestRecallCases -v ./cmd/gate
func TestRecallCases(t *testing.T) {
	dir := os.Getenv("RL_RECALL_CASES")
	if dir == "" {
		t.Skip("set RL_RECALL_CASES to a directory of scripts/gate-chunks.py to run the cases of D111")
	}
	cases := changes(readChunked(t, filepath.Join(dir, "400-0")), readChunked(t, filepath.Join(dir, "400-100")), readChunked(t, filepath.Join(dir, "800-0")))
	b, err := os.ReadFile(filepath.Join(dir, "questions.tsv"))
	if err != nil {
		t.Fatal(err)
	}
	of := map[string][]string{}
	for line := range strings.Lines(string(b)) {
		f := strings.Split(strings.TrimSpace(line), "\t")
		of[f[1]] = append(of[f[1]], f[0])
	}
	out := "case\tmetric\tcollection\tqueries\tbaseline\tchange\tverdict\tndcg_verdict\tsays\tids\n"
	for _, c := range cases {
		opt := defaults()
		if err := opt.setMetric(c.metric); err != nil {
			t.Fatal(err)
		}
		gains := opt.gains(c.qrels)
		for _, team := range teams {
			all := slices.Sorted(slices.Values(of[team.article]))
			qids := []string{}
			for _, i := range rand.New(rand.NewPCG(111, uint64(len(team.article)))).Perm(len(all))[:team.queries] {
				qids = append(qids, all[i])
			}
			slices.Sort(qids)
			must, cand := []string{}, c.cand
			if c.must {
				for _, qid := range qids {
					if len(must) < 5 && opt.score(gains[qid], c.base[qid]) > 0 {
						must = append(must, qid)
					}
				}
				cand = maps.Clone(cand)
				cand[must[2]] = movedTo(c.qrels[must[2]], slices.Clone(cand[must[2]]), 1, 100, 0)
			}
			if c.inAndOut {
				cand = maps.Clone(cand)
				had := func(qid string) bool { return opt.score(gains[qid], c.base[qid]) > 0 }
				out, in := qids[slices.IndexFunc(qids, had)], ""
				for _, qid := range qids {
					if in == "" && !had(qid) && relevant(c.qrels[qid]) {
						in = qid
					}
				}
				if in != "" { // else the baseline finds every answer, and nothing changes
					cand[out] = movedTo(c.qrels[out], slices.Clone(cand[out]), 1, 100, 0)
					found := eval.Hit{DocID: slices.Min(slices.Collect(maps.Keys(c.qrels[in])))}
					cand[in] = append([]eval.Hit{found}, movedTo(c.qrels[in], slices.Clone(cand[in]), 1, 100, 0)...)
				}
			}
			var base, change float64
			for _, qid := range all {
				was := opt.score(gains[qid], c.base[qid])
				base += was / float64(len(all))
				change += (opt.score(gains[qid], cand[qid]) - was) / float64(len(all))
			}
			text := map[string]string{"must": strings.Join(must, "\n") + "\n"}
			var qrels, groups strings.Builder
			for _, qid := range qids {
				for _, doc := range slices.Sorted(maps.Keys(c.qrels[qid])) {
					fmt.Fprintf(&qrels, "%s 0 %s %d\n", qid, strings.ReplaceAll(doc, " ", "-"), c.qrels[qid][doc])
				}
				if c.groups != nil {
					fmt.Fprintf(&groups, "%s\t%s\n", qid, c.groups(qid))
				}
			}
			text["qrels"], text["groups"] = qrels.String(), groups.String()
			for name, run := range map[string]eval.Run{"baseline": c.base, "candidate": cand} {
				var w strings.Builder
				for _, qid := range qids {
					if len(run[qid]) == 0 {
						fmt.Fprintf(&w, "%s Q0 none 1 0 none\n", qid)
					}
					for i, h := range run[qid] {
						fmt.Fprintf(&w, "%s Q0 %s %d %d t\n", qid, h.DocID, i+1, 1000-i)
					}
				}
				text[name] = w.String()
			}
			f := files(t, text)
			args := []string{"-qrels", f["qrels"], "-baseline", f["baseline"], "-candidate", f["candidate"]}
			if c.groups != nil {
				args = append(args, "-groups", f["groups"])
			}
			if c.must {
				args = append(args, "-must", f["must"])
			}
			judge := func(args ...string) (verdict, summary string) {
				var stdout, stderr bytes.Buffer
				verdict = map[int]string{0: pass, 1: "error", 2: fail, 3: cannotTell}[gate(args, &stdout, &stderr)]
				return verdict, stderr.String()
			}
			verdict, summary := judge(append(args, "-metric", c.metric)...)
			ndcg, _ := judge(args...)
			lines := strings.Split(strings.TrimSpace(summary), "\n")
			t.Logf("%s, %s: %s", c.name, team.article, lines[len(lines)-1])
			// Where no ID of the qrels is left in a run, the error says so.
			ids := strings.Contains(summary, "the document IDs changed") || strings.Contains(summary, "either its document IDs are not the qrels'")
			says := "-"
			if c.says != "" {
				says = map[bool]string{true: "yes", false: "no"}[strings.Contains(summary, c.says) || ids && strings.Contains(c.says, "IDs changed")]
			}
			out += fmt.Sprintf("%s\t%s\t%s\t%d\t%.4f\t%+.4f\t%s\t%s\t%s\t%s\n", c.name, c.metric, team.article, len(qids), base, change, verdict, ndcg, says, map[bool]string{true: "yes", false: "no"}[ids])
		}
	}
	writeRecall(t, "cases.tsv", out)
}

// TestStatedRecallCases holds the counts of D111 to its lines, and the table of
// docs/DECISIONS.md to the counts.
func TestStatedRecallCases(t *testing.T) {
	if _, err := os.Stat(filepath.Join(recallResults, "cases.tsv")); err != nil {
		t.Skip("D111 is not measured yet")
	}
	rows, at := recallTable(t, "cases.tsv")
	type tally struct {
		verdicts, ndcg map[string]int
		says, ids, of  int
	}
	tallies, order := map[string]*tally{}, []string{}
	var worse, worsePassed, held, heldFailed int
	named, sameAgain, unnamed, otherNamed := true, true, 0, 0
	for _, f := range rows {
		name := f[at["case"]]
		c := tallies[name]
		if c == nil {
			c = &tally{verdicts: map[string]int{}, ndcg: map[string]int{}}
			tallies[name], order = c, append(order, name)
		}
		c.of++
		c.verdicts[f[at["verdict"]]]++
		c.ndcg[f[at["ndcg_verdict"]]]++
		var base, change float64
		if _, err := fmt.Sscan(f[at["baseline"]], &base); err != nil {
			t.Fatal(err)
		}
		if _, err := fmt.Sscan(f[at["change"]], &change); err != nil {
			t.Fatal(err)
		}
		verdict, ids := f[at["verdict"]], strings.HasPrefix(name, "longer passages") && name != "longer passages, answers judged"
		if f[at["says"]] == "yes" {
			c.says++
		}
		if f[at["ids"]] == "yes" {
			c.ids++
		}
		switch {
		case ids && f[at["ids"]] == "no":
			unnamed++
		case !ids && f[at["ids"]] == "yes":
			otherNamed++
		}
		if !ids && f[at["says"]] == "no" {
			named = false
		}
		if !ids && change < -0.05*base {
			worse++
			if verdict == pass {
				worsePassed++
			}
		}
		if !ids && change >= 0 && name != "names lost, the others found" && name != "a question of -must lost" && name != "a run cut at 5" {
			held++
			if verdict == fail {
				heldFailed++
			}
		}
		if name == "the same search again" {
			sameAgain = sameAgain && verdict == pass
		}
	}
	meets(t, "D111, line 1", 40*worsePassed <= worse)
	meets(t, "D111, line 2", 20*heldFailed <= held)
	meets(t, "D111, line 3", named)
	meets(t, "D111, line 5", sameAgain)
	meets(t, "D111, line 4", 10*unnamed <= 36 && otherNamed == 0)
	const log = "docs/DECISIONS.md"
	says(t, log, fmt.Sprintf("%d of the %d runs with a true loss above 5%% pass, and %d of the %d without a true loss fail", worsePassed, worse, heldFailed, held))
	says(t, log, fmt.Sprintf("other passages are named in %d of 36 runs, and in %d of the others", 36-unnamed, otherNamed))
	for _, name := range order {
		c := tallies[name]
		row := func(v map[string]int) string {
			return fmt.Sprintf("%d, %d, %d, %d", v[pass], v[cannotTell], v[fail], v["error"])
		}
		says(t, log, fmt.Sprintf("  | %s | %s | %s |\n", name, row(c.verdicts), row(c.ndcg)))
	}
}
