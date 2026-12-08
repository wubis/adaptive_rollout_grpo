"""Batched conventional-answer validation on the same questions at every checkpoint."""

import hashlib
import json

import torch
from transformers import GenerationConfig

from research.requalification.caps import first_box


MATH_SYSTEM = r"Please reason step by step, and put your final answer within \boxed{}."


def chat(question):
    return [
        dict(role="system", content=MATH_SYSTEM),
        dict(role="user", content=question),
    ]


@torch.no_grad()
def evaluate(
    model,
    tok,
    rows,
    cap,
    seed,
    step,
    log,
    expression=None,
    verify=None,
    *,
    grader=None,
    samples=4,
):
    scores = {key: [] for key, _, _ in rows}
    greedy, costs, lengths, missing, truncated = {}, 0, [], 0, 0
    inputs = 0
    eos = model.generation_config.eos_token_id
    stops = {eos} if isinstance(eos, int) else set(eos)
    for draw in range(samples + 1):
        for i in range(0, len(rows), 8):
            batch = rows[i : i + 8]
            prompts = [
                tok.apply_chat_template(
                    chat(q), tokenize=False, add_generation_prompt=True
                )
                for _, q, _ in batch
            ]
            encoded = tok(prompts, return_tensors="pt", padding=True).to(model.device)
            inputs += int(encoded.attention_mask.sum())
            sampled = draw > 0
            cfg = GenerationConfig(
                do_sample=sampled,
                max_new_tokens=cap,
                use_cache=True,
                eos_token_id=eos,
                pad_token_id=tok.pad_token_id,
                **(dict(top_k=0, top_p=1.0, temperature=1.0) if sampled else {}),
            )
            key = f"{seed}/validation/{draw}/{i}".encode()
            torch.manual_seed(int.from_bytes(hashlib.sha256(key).digest()[:8], "big"))
            generated = model.generate(**encoded, generation_config=cfg)[
                :, encoded.input_ids.shape[1] :
            ].tolist()
            for (key, _, gold), seq in zip(batch, generated, strict=True):
                end = next((j + 1 for j, t in enumerate(seq) if t in stops), None)
                ids = seq[:end]
                text = tok.decode(ids, skip_special_tokens=True)
                if grader is None:
                    pred = expression(first_box(text))
                    label = int(
                        bool(
                            pred
                            and verify(
                                expression(r"\boxed{" + gold.replace(",", "") + "}"),
                                pred,
                            )
                        )
                    )
                    absent = not pred
                else:
                    label, absent = grader(gold, text)
                if sampled:
                    scores[key].append(label)
                else:
                    greedy[key] = label
                missing += absent
                truncated += end is None
                costs += len(ids)
                lengths.append(len(ids))
                log.write(
                    json.dumps(
                        dict(
                            step=step,
                            key=key,
                            draw=draw,
                            gold=gold,
                            ids=ids,
                            text=text,
                            eos=end is not None,
                            reward=label,
                        )
                    )
                    + "\n"
                )
            log.flush()
    return dict(
        step=step,
        scores=scores,
        greedy=greedy,
        pass1=sum(map(sum, scores.values())) / (samples * len(rows)),
        greedy_accuracy=sum(greedy.values()) / len(rows),
        generated=costs,
        input_tokens=inputs,
        lengths=lengths,
        unparseable=missing,
        truncated=truncated,
    )
