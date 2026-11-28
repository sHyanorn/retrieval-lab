"""Write reference query vectors and tokens of one of the serving stage's models.

Each test query of a BEIR dataset, and with --extra a few texts that test the
tokenizer's edges, is encoded as encode.py encodes queries, with the model's
prompt, and tokenized as the model's tokenizer tokenizes it. The serving
encoders of internal/dense are checked against the output (D035).

usage: python queryref.py --model ID --data DIR [--limit N] [--extra] > OUT.json
"""

import argparse
import json
import sys

import encode

# Format characters, which the tokenizer drops, and a text longer than every
# model's token limit, which it cuts.
EXTRA = [
    "soft­hyphen, zero​width space and left‎to‎right marks",
    " ".join(f"word{i}" for i in range(600)),
]


def reference(name, texts, ids, device="cpu"):
    m = encode.MODELS[name]
    st = encode.load(name, device)
    vecs = encode.encoder(st, m.query_prompt, 32)(texts)
    examples = []
    for qid, text, vec in zip(ids, texts, vecs):
        tokens = st.tokenize([m.query_prompt + text])["input_ids"][0].tolist()
        examples.append({"id": qid, "text": text, "tokens": tokens, "vector": [float(x) for x in vec]})
    return {"model": name, "revision": m.revision, "examples": examples}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model", required=True, choices=sorted(encode.MODELS))
    p.add_argument("--data", required=True, help="BEIR dataset directory")
    p.add_argument("--limit", type=int, help="only the first LIMIT test queries")
    p.add_argument("--extra", action="store_true", help="add the texts of EXTRA")
    a = p.parse_args(argv)
    ids, texts = encode.read_test_queries(a.data)
    ids, texts = ids[: a.limit], texts[: a.limit]
    if a.extra:
        ids += [f"extra-{i}" for i in range(len(EXTRA))]
        texts += EXTRA
    json.dump(reference(a.model, texts, ids), sys.stdout)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
