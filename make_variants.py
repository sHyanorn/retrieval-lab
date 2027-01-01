# From docs.jsonl: the queries, the qrels and a config.json for each search
import json, os, random
docs = [json.loads(l) for l in open("docs.jsonl")]
random.seed(7)
pick = set(random.sample(range(len(docs)), 120))
os.makedirs("search", exist_ok=True)
for q_path, r_path, keep in (("all-queries.tsv", "all-qrels.txt", range(len(docs))), ("search/queries.tsv", "search/qrels.txt", pick)):
    with open(q_path, "w") as q, open(r_path, "w") as r:
        for i, d in enumerate(docs):
            if i in keep:
                print(f"q{i}\t{d['query']}".replace("\n", " "), file=q)
                print(f"q{i} 0 {d['id']} 1", file=r)
plain = "unicode61"
variants = {
    "serving": {"tokenize": plain, "weights": "1,1,1"},
    "better": {"tokenize": "porter unicode61", "weights": "1,1,1"},
    "code": {"tokenize": plain, "weights": "1,1,0.3"},
    "nodocs": {"tokenize": plain, "weights": "1,0,1"},
    "equal": {"tokenize": plain, "weights": "1,1,1.1"},
}
os.makedirs("v", exist_ok=True)
for name, config in variants.items():
    with open(f"v/{name}.json", "w") as f:
        json.dump(config, f)
