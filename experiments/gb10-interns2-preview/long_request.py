"""Send the exact prepared token IDs to the OpenAI endpoint and record measured usage."""
import hashlib
import json
from pathlib import Path
import sys
import time
from urllib.request import Request,urlopen

root=Path("/job")
label,case=sys.argv[1:3]
source=root/"long-inputs"
meta=json.loads((source/(case+"-meta.json")).read_bytes())
raw=(source/(case+".json")).read_bytes()
assert hashlib.sha256(raw).hexdigest()==meta["input_sha256"]
payload={"model":"interns2","prompt":json.loads(raw),"temperature":0,"max_tokens":24,"return_token_ids":True,"cache_salt":"interns2-20261203-"+case,"stream":True,"stream_options":{"include_usage":True}}
req=Request("http://localhost:8460/v1/completions",data=json.dumps(payload).encode(),headers={"Content-Type":"application/json"})
start=time.monotonic();first=None;parts=[];ids=[];usage=None;done=False;reason=None
with urlopen(req,timeout=4500) as response:
    status=response.status
    for line in response:
        if not line.startswith(b"data: "):continue
        data=line[6:].strip()
        if data==b"[DONE]":done=True;break
        msg=json.loads(data)
        if msg.get("error"):raise RuntimeError(msg["error"])
        if msg.get("usage"):usage=msg["usage"]
        for ch in msg.get("choices",[]):
            fresh=ch.get("text","")
            if fresh and first is None:first=time.monotonic()
            parts.append(fresh);ids.extend(ch.get("token_ids") or [])
            reason=ch.get("finish_reason") or reason
assert status==200 and done and usage and usage["prompt_tokens"]==meta["tokens"]
answer="".join(parts)
out={"case":case,"status":status,"sse_done":done,"ttft_s":None if first is None else first-start,"elapsed_s":time.monotonic()-start,"usage":usage,"output":answer,"expected_digits_found":meta["expected_digits"] in answer,"finish_reason":reason,"output_ids":ids,"input":meta}
dest=root/label/(case+"-result.json")
assert not dest.exists();dest.write_text(json.dumps(out,indent=2)+"\n")
print(json.dumps(out),flush=True)
