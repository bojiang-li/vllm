"""Select real public long-context tasks by domain and size before reading labels."""
import hashlib
import json
from pathlib import Path
from transformers import AutoTokenizer

root = Path("/job")
data = root / "longbench-public"
with (data / "data.json").open("rb") as stream:
    assert hashlib.file_digest(stream, "sha256").hexdigest() == "15d61c22d92c96900b3c4948b6aeea218d3214b676a65df48e7b8555604c7fe2"
with (data / "data.json").open() as stream:
    rows = json.load(stream)
assert len(rows) == 503
template = (data / "0shot.txt").read_text()
tokenizer = AutoTokenizer.from_pretrained(str(root / "weights-c7a82dbb"), local_files_only=True, trust_remote_code=True)
out = root / "longbench-inputs"
out.mkdir(exist_ok=True)
domains = [("Multi-Document QA", "Financial"), ("Long Structured Data Understanding", "Table QA")]
def tokens(row, context):
    text = template.replace("$DOC$", context.strip()).replace("$Q$", row["question"].strip())
    for k in "ABCD":
        text = text.replace("$C_" + k + "$", row["choice_" + k].strip())
    rendered = tokenizer.apply_chat_template([{"role":"user", "content":text}], add_generation_prompt=True, tokenize=False, enable_thinking=False)
    return tokenizer.encode(rendered, add_special_tokens=False)
audit = []
for domain, subdomain in domains:
    population = sorted((r for r in rows if (r["domain"], r["sub_domain"]) == (domain, subdomain)
                         and 800000 <= len(r["context"]) <= 1800000), key=lambda r:r["_id"])
    choices = []
    fallback = None
    for row in population:
        ids = tokens(row, row["context"])
        choices.append([row["_id"], len(ids)])
        if fallback is None and 385000 < len(ids) <= 500000:
            fallback = (row, ids)
        if 265000 <= len(ids) <= 385000:
            selected = row
            break
    else:
        if fallback is None:
            raise RuntimeError(f"No eligible case in {domain}/{subdomain}: {choices}")
        selected, ids = fallback
    ident = selected["_id"]
    short = ids[:131008] + ids[-131008:]
    assert len(short) == 262016 and len(ids) > 262144 and short[:4096] == ids[:4096] and short[-4096:] == ids[-4096:]
    cases = {}
    for shape, seq in (("full", ids), ("capped", short), ("question", tokens(selected, ""))):
        payload = json.dumps(seq, separators=(",", ":")).encode()
        path = out / f"{ident}-{shape}.json"
        if path.exists():
            assert path.read_bytes() == payload
        else:
            path.write_bytes(payload)
        cases[shape] = {"tokens":len(seq), "input_sha256":hashlib.sha256(payload).hexdigest()}
    audit.append({"source_id":ident, "domain":domain, "sub_domain":subdomain, "source_difficulty":selected["difficulty"],
                  "actual_selection_order":choices, "source_answer":selected["answer"],
                  "source_data_sha256":"15d61c22d92c96900b3c4948b6aeea218d3214b676a65df48e7b8555604c7fe2",
                  "source_revision":"2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9", "cases":cases})
    print(domain, subdomain, ident, {k:v["tokens"] for k,v in cases.items()}, flush=True)
(out / "selection.json").write_text(json.dumps(audit, indent=2) + "\n")
