"""Emit all hard-panel baseline draws during execution so a lost VM cannot erase completed evidence."""

import argparse
import base64
import gzip
import json
from pathlib import Path
import time

import torch
from math_verify import parse, verify, LatexExtractionConfig
from peft import get_peft_model, LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer

from research.final_project.train import split
from research.requalification.evaluate import evaluate
from research.requalification.overfit import MODEL, REV


class Records:
    def write(self, line):
        print(
            "EVAL_ROW",
            base64.b64encode(gzip.compress(line.encode())).decode(),
            flush=True,
        )

    def flush(self):
        pass


def run(data):
    manifest = json.loads(Path(__file__).with_name("hard_panel.json").read_text())
    rows = {r[0]: r for r in split(data)[0]}
    validation = [rows[k] for k in manifest["validation"]]
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(959)
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REV, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REV, dtype=torch.float32, attn_implementation="sdpa"
    ).cuda()
    model = get_peft_model(
        model,
        LoraConfig(
            task_type="CAUSAL_LM",
            r=16,
            lora_alpha=32,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            lora_dropout=0.0,
        ),
    ).eval()

    def expression(box):
        return (
            parse(
                "$" + box + "$",
                extraction_config=[LatexExtractionConfig()],
                fallback_mode="no_fallback",
            )
            if box
            else []
        )

    start = time.monotonic()
    result = evaluate(
        model, tok, validation, 1024, 959, 0, Records(), expression, verify
    )
    print("EVAL_RESULT", json.dumps(result), flush=True)
    print(
        "COMPUTE",
        time.monotonic() - start,
        torch.cuda.max_memory_allocated(),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    run(p.parse_args().data)
