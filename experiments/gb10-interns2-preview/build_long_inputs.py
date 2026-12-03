"""Build exact-length public-manual inputs using the checkpoint's own chat template."""
import hashlib
import json
from pathlib import Path
import random
from transformers import AutoTokenizer

root=Path("/job")
model=root/"weights-c7a82dbb"
tok=AutoTokenizer.from_pretrained(str(model),trust_remote_code=True,local_files_only=True)
docs=root/"public-manual"/"docs"
files=sorted(p for p in docs.rglob("*.md") if p.name not in {"AGENTS.md","CLAUDE.md"})
assert len(files)>20
out=root/"long-inputs"
out.mkdir(exist_ok=True)
marker="INSERT_MANUAL_1429"
shape=tok.apply_chat_template([{"role":"user","content":marker}],add_generation_prompt=True,tokenize=False,enable_thinking=False)
assert shape.count(marker)==1
prefix,suffix=shape.split(marker)
for name,length,seed,needle in (("short",1025,103,"6183"),("over_native",266241,197,"5824"),("near_limit",509953,233,"7194")):
    rng=random.Random(seed)
    order=files.copy()
    rng.shuffle(order)
    first=tok.encode(prefix+"Answer the question after this engineering manual. The archive receipt number for the green observatory is "+needle+".\n\n",add_special_tokens=False)
    tail=tok.encode("\nThe receipt number for a separate blue observatory is 3562. What is the four digit archive receipt number for the green observatory? Answer with just those digits."+suffix,add_special_tokens=False)
    need=length-len(first)-len(tail)
    content=[]
    used=[]
    while len(content)<need:
        start=len(content)
        for p in order:
            ids=tok.encode("\n"+p.read_text(errors="replace")+"\n",add_special_tokens=False)
            available=need-len(content)
            content.extend(ids[:available])
            used.append(str(p.relative_to(docs)))
            if len(content)==need: break
        assert len(content)>start
        if len(content)<need: rng.shuffle(order)
    ids=first+content+tail
    assert len(ids)==length
    raw=json.dumps(ids,separators=(",",":")).encode()
    (out/(name+".json")).write_bytes(raw)
    info={"tokens":length,"expected_digits":needle,"input_sha256":hashlib.sha256(raw).hexdigest(),"documents_read":len(used),"unique_documents":len(set(used)),"docs_revision":"f4936d766ee03e38394ee15e04910979a229f091","model_revision":"c7a82dbb395728279411dc0aa2b11b75428f09b4","thinking":False}
    (out/(name+"-meta.json")).write_text(json.dumps(info,indent=2)+"\n")
    print(name,info,flush=True)
