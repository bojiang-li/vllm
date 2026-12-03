"""Score one native streamed request using the pinned LongBench answer extractor."""
import ast
import hashlib
import json
from pathlib import Path
import re
import sys
import time
from urllib.request import Request, urlopen

job = Path("/job")
name, index, shape = sys.argv[1:4]
records = json.loads((job / "longbench-inputs/selection.json").read_bytes())
item = records[int(index)]
meta = item["cases"][shape]
ident = item["source_id"]
raw = (job / "longbench-inputs" / f"{ident}-{shape}.json").read_bytes()
assert hashlib.sha256(raw).hexdigest() == meta["input_sha256"]
source = (job / "longbench-public/pred.py").read_text()
parser_fn = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == "extract_answer")
env = {"re": re}
exec(compile(ast.Module(body=[parser_fn], type_ignores=[]), "pinned_longbench_grader.py", "exec"), env)
request = {"model":"interns2", "prompt":json.loads(raw), "max_tokens":128, "temperature":0,
           "return_token_ids":True, "cache_salt":f"gb10-longbench-{ident}-{shape}",
           "stream":True, "stream_options":{"include_usage":True}}
url = Request("http://localhost:8460/v1/completions", data=json.dumps(request).encode(), headers={"Content-Type":"application/json"})
start = time.monotonic()
first = None
parts = []
usage = None
ids = []
finish = None
done = False
with urlopen(url, timeout=3600) as response:
    status = response.status
    for line in response:
        if not line.startswith(b"data: "):
            continue
        data = line[6:].strip()
        if data == b"[DONE]":
            done = True
            break
        obj = json.loads(data)
        if obj.get("error"):
            raise RuntimeError(obj["error"])
        usage = obj.get("usage") or usage
        for ch in obj.get("choices", []):
            part = ch.get("text", "")
            if part and first is None:
                first = time.monotonic()
            parts.append(part)
            ids.extend(ch.get("token_ids") or [])
            finish = ch.get("finish_reason") or finish
assert status == 200 and done and usage["prompt_tokens"] == meta["tokens"] and first is not None
assert len(ids) == usage["completion_tokens"]
answer = "".join(parts)
letter = env["extract_answer"](answer)
row = {"source_id":ident, "domain":item["domain"], "sub_domain":item["sub_domain"], "shape":shape,
       "input_tokens":meta["tokens"], "input_sha256":meta["input_sha256"], "answer_key":item["source_answer"],
       "grader_prediction":letter, "grader_correct":letter == item["source_answer"], "reply":answer,
       "ttft_seconds":first - start, "elapsed_seconds":time.monotonic() - start, "usage":usage,
       "finish_reason":finish, "sse_done":done, "http_status":status}
dest = job / name / f"bench-{index}-{shape}.json"
assert not dest.exists()
dest.write_text(json.dumps(row, indent=2) + "\n")
print(json.dumps({k:v for k,v in row.items() if k != "reply"}), flush=True)
