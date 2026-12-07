"""Write reference tokens and logits of one of the reranking stage's cross-encoders.

The test queries of a BEIR dataset are sorted by the SHA-256 of their IDs and
the first --queries kept. Each is paired with the documents of its first
--depth lines in a run file, the document's text built as BEIR's
beir/reranking/rerank.py builds it at ef83d29: title, a space and text,
stripped. With --extra the pairs of EXTRA, which test the tokenizer's edges,
come first. sentence-transformers' CrossEncoder tokenizes every pair, at most
512 tokens, longest_first, and scores every pair of EXTRA and the first
--logit-depth documents of each query: the raw logit, with no activation.
internal/rerank is checked against the output (D043).

With --hash, or with --hash-file applied to a file written without it, each
pair of the dataset keeps its IDs, its number of tokens, the SHA-256 of its
tokens (token_hash) and its logit, and not the tokens, from which its text
could be read back; the pairs of EXTRA, whose texts are this script's, keep
their tokens.

usage: python rerankref.py --model ID --dir MODEL_DIR [--data DIR --run RUN]
       [--queries N] [--depth K] [--logit-depth L] [--extra] [--hash] > OUT.json
       python rerankref.py --hash-file FULL.json[.gz] > OUT.json
"""

import argparse
import gzip
import hashlib
import json
import os
import sys

import encode

# The weights each reference is computed from, in MODEL_DIR: MiniLM's of
# 2021, as BEIR scored with it, and gte's only file.
MODELS = {
    "cross-encoder/ms-marco-MiniLM-L6-v2": (
        "233902d25c440f23af6f7d6e94d2946bac0bee0a",
        "pytorch_model.bin",
        "3ae17b87eda3d184502a821fddff43d82feb7c206f665a851c491ec715b497ed",
    ),
    "Alibaba-NLP/gte-reranker-modernbert-base": (
        "f7481e6055501a30fb19d090657df9ec1f79ab2c",
        "model.safetensors",
        "13c533d902d6a48fa97375c6856c3e60854f9228ea760e3fc18ebde057e0cf31",
    ),
}
WEIGHTS = ("pytorch_model.bin", "model.safetensors")
MAX_LENGTH = 512

LONG_Q = " ".join(f"word{i}" for i in range(600))
LONG_D = " ".join(f"text{i}" for i in range(600))
# Format characters, which MiniLM's normalizer drops and gte's keeps; both
# sides too long, the query alone and the document alone; runs of
# whitespace, which gte's tokenizer holds as added tokens; accents and
# composition; CJK and emoji; special tokens written as text; an empty
# query; contractions, numbers and an added token; a word over 100
# characters.
EXTRA = [
    ("soft­hyphen, zero​width and left‎to‎right", "a soft­hyphen, a zero​width space, a left‎to‎right mark"),
    (LONG_Q, LONG_D),
    (LONG_Q, "a short document"),
    ("a short query", LONG_D),
    ("tabs\tand  two  spaces", "line one\n\nline two    four spaces\r\nno break and ideographic　space   end"),
    ("Café naïve résumé", "é composed, Ångström, ﬁ ligature, Ⅳ"),
    ("什么是人工智能 \U0001f916", "日本語のテキスト and emoji \U0001f600 ✓ ★ \U0001f1e6\U0001f1fa"),
    ("what is [SEP] in BERT", "[CLS] and [SEP] written in text, [MASK] too"),
    ("", "a document for an empty query"),
    ("don't it's we're they'll", "pi 3.14159, 1,000,000 and |||IP_ADDRESS||| and x" + "y" * 120),
]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def first_queries(ids, texts, n):
    """The n test queries first by the SHA-256 of their IDs, in that order."""
    order = sorted(range(len(ids)), key=lambda i: hashlib.sha256(ids[i].encode()).hexdigest())
    return [(ids[i], texts[i]) for i in order[:n]]


def read_run(path, qids, depth):
    """The first depth documents of each query of qids, in the run's line order."""
    docs = {q: [] for q in qids}
    with open(path, encoding="utf-8") as f:
        for line in f:
            q, _, d = line.split()[:3]
            if q in docs and len(docs[q]) < depth:
                docs[q].append(d)
    return docs


def doc_text(doc):
    """BEIR's rerank.py: title, a space and text, stripped."""
    return (doc.get("title", "") + " " + doc.get("text", "")).strip()


def read_docs(data, wanted):
    """The texts of the documents in wanted, by ID."""
    out = {}
    with open(os.path.join(data, "corpus.jsonl"), encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            if d["_id"] in wanted:
                out[d["_id"]] = doc_text(d)
    missing = wanted - out.keys()
    if missing:
        raise ValueError(f"{len(missing)} documents of the run are not in corpus.jsonl, e.g. {sorted(missing)[0]}")
    return out


def load(name, model_dir):
    """The cross-encoder from model_dir, its weights checked against MODELS."""
    torch = encode.setup_torch()
    from sentence_transformers import CrossEncoder

    _, weights, digest = MODELS[name]
    present = [w for w in WEIGHTS if os.path.exists(os.path.join(model_dir, w))]
    if present != [weights]:
        raise ValueError(f"{model_dir} holds {present}, want only {weights}")
    if sha256_file(os.path.join(model_dir, weights)) != digest:
        raise ValueError(f"{weights} in {model_dir} is not {digest}")
    ce = CrossEncoder(
        model_dir,
        device="cpu",
        max_length=MAX_LENGTH,
        activation_fn=torch.nn.Identity(),
        local_files_only=True,
        model_kwargs={"dtype": torch.float32},
    )
    if ce.num_labels != 1 or ce.max_seq_length != MAX_LENGTH:
        raise ValueError(f"{name}: {ce.num_labels} labels, max_seq_length {ce.max_seq_length}")
    return torch, ce


def reference(name, model_dir, pairs, scored, dataset):
    """Tokens of every pair, and the logit of each pair whose index is in scored.

    A pair of EXTRA carries its texts; a pair of the dataset only its IDs, so
    that the file holds no text of the dataset and the check builds the texts
    from the corpus itself."""
    torch, ce = load(name, model_dir)
    examples = []
    for qid, did, q, d in pairs:
        f = ce.preprocess([[q, d]])
        ex = {"query": qid, "doc": did}
        if not did:
            ex["q"], ex["d"] = q, d
        ex["ids"] = f["input_ids"][0].tolist()
        if "token_type_ids" in f:
            ex["types"] = f["token_type_ids"][0].tolist()
        examples.append(ex)
    idx = sorted(scored)
    logits = ce.predict(
        [[pairs[i][2], pairs[i][3]] for i in idx],
        batch_size=16,
        activation_fn=torch.nn.Identity(),
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    for i, v in zip(idx, logits):
        examples[i]["logit"] = float(v)
    revision, weights, digest = MODELS[name]
    return {
        "model": name,
        "revision": revision,
        "weights": weights,
        "sha256": digest,
        "max_length": MAX_LENGTH,
        "dataset": dataset,
        "threads": torch.get_num_threads(),
        "examples": examples,
    }


def token_hash(ids, types):
    """The SHA-256, in hexadecimal, of a pair's tokens written as ASCII text:
    the token IDs in decimal separated by single spaces and, for a model
    that takes token types, a newline and the types in the same way."""
    text = " ".join(str(i) for i in ids)
    if types is not None:
        text += "\n" + " ".join(str(t) for t in types)
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def hashed(ref):
    """ref with the tokens of each pair of the dataset replaced by their
    number and token_hash; hash_types says whether the hashes hold types."""
    out = dict(ref, examples=[])
    out["hash_types"] = any("types" in ex for ex in ref["examples"])
    for ex in ref["examples"]:
        if ex["doc"]:
            h = {
                "query": ex["query"],
                "doc": ex["doc"],
                "tokens": len(ex["ids"]),
                "tokens_sha256": token_hash(ex["ids"], ex.get("types")),
            }
            if "logit" in ex:
                h["logit"] = ex["logit"]
            ex = h
        out["examples"].append(ex)
    return out


def build_pairs(data, run, n, depth, logit_depth, extra):
    """The pairs, (query ID, document ID, query, document), and the indexes of those to score."""
    pairs, scored = [], set()
    if extra:
        for i, (q, d) in enumerate(EXTRA):
            scored.add(len(pairs))
            pairs.append((f"extra-{i}", "", q, d))
    if data:
        queries = first_queries(*encode.read_test_queries(data), n)
        docs = read_run(run, {q for q, _ in queries}, depth)
        texts = read_docs(data, {d for ds in docs.values() for d in ds})
        for qid, q in queries:
            for rank, did in enumerate(docs[qid]):
                if rank < logit_depth:
                    scored.add(len(pairs))
                pairs.append((qid, did, q, texts[did]))
    return pairs, scored


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model", choices=sorted(MODELS))
    p.add_argument("--dir", help="the model's files at its revision")
    p.add_argument("--data", help="BEIR dataset directory")
    p.add_argument("--run", help="run file whose documents are paired with the queries")
    p.add_argument("--queries", type=int, default=20)
    p.add_argument("--depth", type=int, default=100, help="documents per query, tokens only")
    p.add_argument("--logit-depth", type=int, default=0, help="documents per query also scored")
    p.add_argument("--extra", action="store_true", help="add the pairs of EXTRA")
    p.add_argument("--hash", action="store_true", help="hash the tokens of the dataset's pairs")
    p.add_argument("--hash-file", help="a reference written without --hash, to hash instead")
    a = p.parse_args(argv)
    if a.hash_file:
        opener = gzip.open if a.hash_file.endswith(".gz") else open
        with opener(a.hash_file, "rt", encoding="utf-8") as f:
            ref = hashed(json.load(f))
    else:
        if not a.model or not a.dir:
            p.error("--model and --dir are needed without --hash-file")
        if bool(a.data) != bool(a.run):
            p.error("--data and --run go together")
        pairs, scored = build_pairs(a.data, a.run, a.queries, a.depth, a.logit_depth, a.extra)
        dataset = os.path.basename(os.path.normpath(a.data)) if a.data else ""
        ref = reference(a.model, a.dir, pairs, scored, dataset)
        if a.hash:
            ref = hashed(ref)
    json.dump(ref, sys.stdout)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
