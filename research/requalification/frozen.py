"""Standalone Colab preflight. Emit each completed trajectory before the next batch."""
import gzip
import base64
import hashlib
import json
import random
import subprocess
import sys
import time
from urllib.request import urlopen


def run(instruct=False):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==4.57.6"], check=True)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

    model_id = "Qwen/Qwen2.5-Math-1.5B"
    rev = "4a83ca6e4526a4f2da3aa259ec36c259f66b2ab2"
    if instruct:
        model_id += "-Instruct"
        rev = "aafeb0fc6f22cbf0eaeed126eff8be45b0360a35"
    source = "https://raw.githubusercontent.com/openai/grade-school-math/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/train.jsonl"
    raw = urlopen(source, timeout=60).read()
    assert hashlib.sha256(raw).hexdigest() == "17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465"
    rows = {}
    for line in raw.splitlines():
        row = json.loads(line)
        q = " ".join(row["question"].split())
        rows[hashlib.sha256(q.encode()).hexdigest()] = (q, row["answer"].rsplit("####", 1)[1].strip())
    keys = sorted(rows)[64:]
    random.Random(941).shuffle(keys)
    if instruct:
        keys = sorted(set(keys)-set(keys[:8]))
        random.Random(947).shuffle(keys)
    keys = keys[:8]
    tok = AutoTokenizer.from_pretrained(model_id, revision=rev, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(model_id, revision=rev, dtype=torch.float16,
                                                attn_implementation="sdpa").to("cuda").eval()
    eos = model.generation_config.eos_token_id
    stops = {eos} if isinstance(eos, int) else set(eos)
    torch.manual_seed(947 if instruct else 941)
    for draw in range(5):
        prompts = ["Solve the problem and put the final answer in \\boxed{}.\n\nProblem: " + rows[k][0] + "\nSolution:" for k in keys]
        if instruct:
            system = r"Please reason step by step, and put your final answer within \boxed{}."
            prompts = [tok.apply_chat_template([dict(role="system",content=system),
                                                dict(role="user",content=rows[k][0])],
                                               tokenize=False,add_generation_prompt=True) for k in keys]
        encoded = tok(prompts, padding=True, return_tensors="pt").to("cuda")
        cfg = GenerationConfig(max_new_tokens=1024, do_sample=draw > 0, top_k=0 if draw else 50,
                               eos_token_id=eos, pad_token_id=tok.pad_token_id, use_cache=True)
        start = time.monotonic()
        with torch.inference_mode():
            batch = model.generate(**encoded, generation_config=cfg)[:, encoded.input_ids.shape[1]:].tolist()
        for key, ids in zip(keys, batch, strict=True):
            end = next((i+1 for i, t in enumerate(ids) if t in stops), None)
            ids = ids[:end]
            prefixes = {str(n): tok.decode(ids[:n], skip_special_tokens=True) for n in (256, 512, 1024)}
            row = dict(key=key, question=rows[key][0], gold=rows[key][1], draw=draw, ids=ids,
                       prefixes=prefixes, eos=end is not None)
            print("TRAJECTORY", base64.b64encode(gzip.compress(json.dumps(row).encode())).decode(), flush=True)
        print("BATCH", draw, time.monotonic()-start, torch.cuda.max_memory_allocated(), flush=True)


if __name__ == "__main__":
    import signal
    signal.alarm(4800)
    run(instruct="--instruct" in sys.argv[1:])
