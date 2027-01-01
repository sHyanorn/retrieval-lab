import json, re, sqlite3, sys
CONFIG = json.load(open("search/config.json"))

def index(docs):
    db = sqlite3.connect(":memory:")
    db.execute(f"create virtual table d using fts5(id unindexed, title, text, code, tokenize='{CONFIG['tokenize']}')")
    db.executemany("insert into d values(?,?,?,?)", ((d["id"], d["title"], d["text"], d["code"]) for d in docs))
    return db

def search(db, query, k=100):
    words = re.findall(r"\w+", query.lower())
    words = [w for w in words if w not in CONFIG.get("stop", [])] or words
    match = " OR ".join(f'"{w}"' for w in dict.fromkeys(words))
    sql = f"select id, bm25(d, 0, {CONFIG['weights']}) s from d where d match ? order by s limit ?"
    return db.execute(sql, (match, k)).fetchall()

if __name__ == "__main__":
    docs = [json.loads(l) for l in open("docs.jsonl")]
    queries = [l.rstrip("\n").split("\t") for l in open(sys.argv[1])]
    db = index(docs)
    for qid, text in queries:
        for rank, (doc, score) in enumerate(search(db, text), 1):
            print(qid, "Q0", doc, rank, -score, "fts5")
