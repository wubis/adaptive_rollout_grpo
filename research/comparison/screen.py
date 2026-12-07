"""Frozen four-draw screen. Stream each completed group to stdout."""

import json
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
from research.comparison.task import (
    MODEL,
    MODEL_REV,
    GENERAL,
    GENERAL_REV,
    GSM,
    GSM_REV,
    population,
    grade,
)
from research.requalification.evaluate import chat


def main(gsm=False):
    rows = (population(GSM_REV, GSM) if gsm else population())[:16]
    model_name, revision = (GENERAL, GENERAL_REV) if gsm else (MODEL, MODEL_REV)
    tok = AutoTokenizer.from_pretrained(model_name, revision=revision)
    model = (
        AutoModelForCausalLM.from_pretrained(
            model_name,
            revision=revision,
            dtype=torch.float32,
            attn_implementation="sdpa",
        )
        .cuda()
        .eval()
    )
    eos = model.generation_config.eos_token_id
    stops = {eos} if isinstance(eos, int) else set(eos)
    cfg = GenerationConfig(
        do_sample=True,
        top_k=0,
        top_p=1.0,
        temperature=1.0,
        num_return_sequences=4,
        max_new_tokens=2048,
        eos_token_id=eos,
        pad_token_id=tok.pad_token_id,
    )
    for slot, (key, question, gold, solution) in enumerate(rows):
        prompt = tok.apply_chat_template(
            chat(question), add_generation_prompt=True, return_tensors="pt"
        ).cuda()
        torch.manual_seed(3961 + slot)
        start = time.monotonic()
        with torch.no_grad():
            seqs = model.generate(
                prompt, attention_mask=torch.ones_like(prompt), generation_config=cfg
            )[:, prompt.shape[1] :].tolist()
        seconds = time.monotonic() - start
        for draw, seq in enumerate(seqs):
            end = next((i + 1 for i, t in enumerate(seq) if t in stops), None)
            text = tok.decode(seq[:end], skip_special_tokens=True)
            reward, missing = grade(gold, text)
            print(
                "SCREEN_ROW",
                json.dumps(
                    dict(
                        key=key,
                        question=question,
                        gold=gold,
                        solution=solution,
                        draw=draw,
                        text=text,
                        length=len(seq[:end]),
                        capped=end is None,
                        missing=missing,
                        reward=reward,
                        group_seconds=seconds,
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    import sys

    main("--gsm" in sys.argv)
