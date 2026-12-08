"""A sampled reasoning trace followed by a model-written signed integer field.

The template supplies only the answer cue. Every digit, sign and closing brace
is a policy action. Both parts contribute to one response's GRPO token mean.
"""

from dataclasses import dataclass
import re
import torch

from smoke_fixed8 import completion_logps


ANSWER_CAP = 16
CUE = "\nFinal answer: \\boxed{"


def field_reward(field, gold):
    if not re.fullmatch(r"-?\d+}", field, flags=re.ASCII):
        return 0
    gold = gold.replace(",", "")
    if not re.fullmatch(r"-?\d+", gold, flags=re.ASCII):
        raise ValueError("This task requires a signed integer reference")
    return int(int(field[:-1]) == int(gold))


def alphabet(tokenizer):
    chars = "0123456789-}"
    tokens = [tokenizer.encode(c, add_special_tokens=False) for c in chars]
    if any(len(t) != 1 for t in tokens) or len({t[0] for t in tokens}) != len(chars):
        raise ValueError("Tokenizer lacks distinct one-token decimal symbols")
    return [t[0] for t in tokens]


def field_logits(logits, token_ids, position, previous):
    """Normalize in the same grammar for generation and differentiable replay."""
    selected = logits[..., token_ids]
    mask = torch.ones_like(selected, dtype=torch.bool)
    mask[..., 10] = position == 0
    mask[..., 11] = (position > 0) & (previous != 10)
    if position == ANSWER_CAP - 1:
        mask[..., :11] = False
    return selected.masked_fill(~mask, float("-inf")).log_softmax(-1)


@dataclass
class FieldResponse:
    ids: torch.Tensor
    old_logps: torch.Tensor | None
    text: str
    truncated: bool
    reasoning_ids: torch.Tensor
    answer_prompt: torch.Tensor
    characters: list
    token_ids: list
    field: str


@torch.no_grad()
def finish(model, tokenizer, prompt_draws, sample):
    device = model.device
    token_ids = alphabet(tokenizer)
    cue = torch.tensor(tokenizer.encode(CUE, add_special_tokens=False), device=device)
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    contexts = []
    for prompt, draw in prompt_draws:
        reasoning = draw.ids[:-1] if draw.ids[-1].item() in eos else draw.ids
        contexts.append(torch.cat((prompt, reasoning, cue)))
    n = len(contexts)
    width = max(r.numel() for r in contexts)
    tokens = torch.full(
        (n, width), tokenizer.eos_token_id, device=device, dtype=torch.long
    )
    attention = torch.zeros_like(tokens)
    for i, c in enumerate(contexts):
        tokens[i, -len(c) :] = c
        attention[i, -len(c) :] = 1
    completed = torch.zeros(n, dtype=torch.bool, device=device)
    previous = torch.full((n,), -1, dtype=torch.long, device=device)
    chars = [[] for _ in contexts]
    old = [[] for _ in contexts]
    symbols = torch.tensor(token_ids, device=device)
    for position in range(ANSWER_CAP):
        pos = (attention.cumsum(-1) - 1).clamp(min=0)
        logits = model(
            tokens,
            attention_mask=attention,
            position_ids=pos,
            use_cache=False,
            logits_to_keep=1,
        ).logits[:, -1]
        logp = field_logits(logits, token_ids, position, previous)
        char = torch.multinomial(logp.exp(), 1).flatten() if sample else logp.argmax(-1)
        for i in range(n):
            if not completed[i].item():
                ix = char[i].item()
                chars[i].append(ix)
                old[i].append(logp[i, ix])
        completed |= char == 11
        if completed.all().item():
            break
        tokens = torch.cat((tokens, symbols[char, None]), dim=1)
        attention = torch.cat((attention, (~completed).long()[:, None]), dim=1)
        previous = char
    result = []
    for i, (prompt, draw) in enumerate(prompt_draws):
        indices = chars[i]
        ids = symbols[indices]
        field = "".join("0123456789-}"[c] for c in indices)
        old_logps = torch.cat((draw.old_logps, torch.stack(old[i]))) if sample else None
        result.append(
            (
                prompt,
                FieldResponse(
                    torch.cat((draw.ids, ids)),
                    old_logps,
                    draw.text,
                    draw.truncated,
                    draw.ids,
                    contexts[i],
                    indices,
                    token_ids,
                    field,
                ),
            )
        )
    return result


def response_logps(model, prompt, draw):
    reasoning = completion_logps(model, prompt, draw.reasoning_ids)
    chars = draw.characters
    symbols = torch.tensor([draw.token_ids[c] for c in chars], device=prompt.device)
    inputs = torch.cat((draw.answer_prompt, symbols[:-1])).unsqueeze(0)
    logits = model(inputs, use_cache=False, logits_to_keep=len(chars)).logits[0]
    values = [
        field_logits(logits[t], draw.token_ids, t, chars[t - 1] if t else -1)[c]
        for t, c in enumerate(chars)
    ]
    return torch.cat((reasoning, torch.stack(values)))
