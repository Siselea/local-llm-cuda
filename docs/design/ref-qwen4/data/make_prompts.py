"""Tokenize the fixed reference prompts with Strata's reference tokenizer (strata_tokenizer.py).

Usage:
  D:\\starata\\Strata\\control\\python\\python.exe engine\\build\\ref-qwen4\\make_prompts.py

Outputs (next to this script):
  prompt-raw.txt / prompt-raw.ids.txt       plain text, no chat template
  prompt-chat.txt / prompt-chat.ids.txt     chat template (enable_thinking=false -> effort off)
  prompt-chat-think.txt / .ids.txt          chat template (enable_thinking=true -> effort high)
"""
from __future__ import annotations
import json
import pathlib
import sys

TOOLS = pathlib.Path(r"D:\starata\Strata\control\tools")
sys.path.insert(0, str(TOOLS))
import strata_tokenizer as ST  # noqa: E402
from jinja2 import Environment  # noqa: E402

PACK_TOK = pathlib.Path(r"D:\stratamodle\packs\qwen4-35b-a3b-ud-iq4_xs\tokenizer")
HERE = pathlib.Path(__file__).resolve().parent


def load_tok():
    vocab = json.loads((PACK_TOK / "vocab.json").read_text(encoding="utf-8"))
    tokens = [None] * len(vocab)
    for t, i in vocab.items():
        tokens[i] = t
    merges = (PACK_TOK / "merges.txt").read_text(encoding="utf-8").split("\n")
    types = json.loads((PACK_TOK / "token_type.json").read_text())
    tcfg = json.loads((PACK_TOK / "tokenizer.json").read_text(encoding="utf-8"))
    tok = ST.Tokenizer(tokens, merges, types, tcfg.get("pre") or "qwen35",
                       tcfg.get("special_ids") or None, normalizer=tcfg.get("normalizer"))
    return tok, tcfg


def render_chat(enable_thinking: bool):
    tpl = (PACK_TOK / "chat_template.jinja").read_text(encoding="utf-8")
    # `{% generation %}` is a transformers-only template extension (assistant-token mask);
    # it does not change the rendered text, so strip it for plain Jinja.
    tpl = tpl.replace("{%- generation -%}", "").replace("{%- endgeneration -%}", "")
    env = Environment()
    env.filters.setdefault("tojson", json.dumps)
    msgs = [{"role": "user", "content": "What is the capital of France? Answer with one word."}]
    return env.from_string(tpl).render(messages=msgs, add_generation_prompt=True,
                                       enable_thinking=enable_thinking, tools=None)


def main():
    tok, tcfg = load_tok()
    print("tokenizer: vocab=%d pre=%s special_ids=%s" % (len(tok.tokens), tok.pre, tok.special_ids))
    cases = {"prompt-raw": "The capital of France is",
             "prompt-chat": render_chat(False),
             "prompt-chat-think": render_chat(True)}
    manifest = {}
    for name, text in cases.items():
        ids = tok.encode(text, parse_special=True)
        assert tok.decode(ids) == text, name
        (HERE / (name + ".txt")).write_text(text, encoding="utf-8", newline="")
        (HERE / (name + ".ids.txt")).write_text(",".join(map(str, ids)), encoding="utf-8")
        (HERE / (name + ".ids.json")).write_text(json.dumps(ids), encoding="utf-8")
        manifest[name] = {"text": text, "n_ids": len(ids), "ids": ids, "first_ids": ids[:12], "last_ids": ids[-12:]}
        print("%-18s n=%3d  ids=%s" % (name, len(ids), ids))
    (HERE / "prompts.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote prompts.json")


if __name__ == "__main__":
    main()
