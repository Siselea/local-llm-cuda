"""Independent re-tokenisation of the three reference prompts.

Uses HuggingFace `tokenizers` (plain byte-level BPE + the pack's Qwen4 pre-token regex +
the pack's special tokens) -- i.e. NOT Strata's strata_tokenizer.py -- and compares the
result against prompt-*.ids.json produced by make_prompts.py.

Usage:
  D:\\p0\\py312\\python.exe engine\\build\\ref-qwen4\\tokenizer_crosscheck.py
"""
from __future__ import annotations
import json
import pathlib

from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, pre_tokenizers

HERE = pathlib.Path(__file__).resolve().parent
PACK_TOK = pathlib.Path(r"D:\stratamodle\packs\qwen4-35b-a3b-ud-iq4_xs\tokenizer")


def build():
    vocab = json.loads((PACK_TOK / "vocab.json").read_text(encoding="utf-8"))
    merges = [tuple(l.split(" ", 1)) for l in (PACK_TOK / "merges.txt").read_text(encoding="utf-8").split("\n")[1:] if l.strip()]
    tcfg = json.loads((PACK_TOK / "tokenizer.json").read_text(encoding="utf-8"))
    specials = [AddedToken(k, normalized=False, special=True) for k in vocab
                if k.startswith("<|") or k in ("<think>", "</think>")]
    tk = Tokenizer(models.BPE(vocab=vocab, merges=merges))
    tk.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(tcfg["pre_pattern"]), behavior="isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tk.decoder = decoders.ByteLevel()
    tk.add_special_tokens(specials)
    return tk


def main():
    tk = build()
    out = {}
    for name in ("prompt-raw", "prompt-chat", "prompt-chat-think"):
        text = (HERE / (name + ".txt")).read_text(encoding="utf-8")
        want = json.loads((HERE / (name + ".ids.json")).read_text(encoding="utf-8"))
        ids = tk.encode(text).ids
        out[name] = {"n": len(ids), "match_strata_tokenizer": ids == want}
        print("%-18s n=%3d  %s" % (name, len(ids), "MATCH" if ids == want else "DIFF"))
    (HERE / "tokenizer_crosscheck.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
