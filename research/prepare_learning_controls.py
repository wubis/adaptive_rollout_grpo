"""Freeze fresh development manifests without opening reserved responses."""
import argparse
import hashlib
import json
from pathlib import Path
from random import Random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from verifier import boxed_answer, parse_answer


def prepare(source, output, manifest_path, preflight):
    import pyarrow.parquet as parquet
    if output.exists() or manifest_path.exists():
        raise FileExistsError("Freeze outputs must be new")
    previous = json.loads((ROOT/"replay_feasibility.json").read_text())
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if digest != previous["dataset_sha256"]:
        raise ValueError("Unexpected dataset bytes")
    resource = json.loads(preflight.read_text())
    if resource["status"] != "passed":
        raise ValueError("Resource preflight must pass before freezing comparison")
    excluded = set()
    for name in ("pilot_math.json", "replay_feasibility.json", "calibration_study.json"):
        old = json.loads((ROOT/name).read_text())
        for field in ("training", "validation", "calibration", "held_out"):
            excluded.update(r["prompt_id"] for r in old.get(field, []))
        for field in ("prior_validation_ids", "excluded_ids"):
            excluded.update(old.get(field, []))
    for line in (ROOT/"validation_smoke.jsonl").read_text().splitlines():
        excluded.add(json.loads(line)["prompt_id"])
    excluded.update(r["prompt_id"] for r in json.loads((ROOT/"research/dev004_suffix_manifest.json").read_text())["prompts"])
    prior_v1 = json.loads((ROOT/"research/dev007_learning_manifest.json").read_text())
    for values in prior_v1["splits"].values():
        excluded.update(row["prompt_id"] for row in values)
    rows = parquet.read_table(source).to_pylist()
    normalized = lambda text: " ".join(text.casefold().split())
    seen = {normalized(rows[int(pid.rsplit("-", 1)[1])]["problem"]) for pid in excluded}
    strata = {f"Level {n}": [] for n in (3,4,5)}
    for index, row in enumerate(rows):
        pid = f"math-algebra-train-{index}"
        if pid in excluded or row["level"] not in strata or normalized(row["problem"]) in seen:
            continue
        answer = boxed_answer(row["solution"])
        if not answer or not parse_answer(answer):
            continue
        seen.add(normalized(row["problem"]))
        strata[row["level"]].append(dict(prompt_id=pid, problem=row["problem"], gold_answer=answer, level=row["level"]))
    rng = Random(4291)
    training, validation = [], []
    for level, n_val, n_train in ((3,16,32),(4,24,48),(5,24,48)):
        sample = rng.sample(strata[f"Level {level}"], n_val+n_train)
        validation.extend(sample[:n_val]); training.extend(sample[n_val:])
    rng.shuffle(training); rng.shuffle(validation)
    order = [4,8,16]
    Random(97).shuffle(order)
    protocol = dict(version="dev007-fixed-group-learning-v2", development_only=True, group_sizes=[4,8,16],
        arm_order=order, split_seed=4291, initialization_seed=83, rollout_seed=2099,
        answer_cap=384, generation_microbatch=4, responses_per_update=16,
        training_token_limit_per_arm=20480, total_generated_token_limit=153600,
        comparison_wall_seconds=2700, evaluation_batch_size=4, minimum_evaluation_questions=64,
        maximum_relative_spend_gap=.10, minimum_extra_correct_questions=4,
        one_sided_exact_p_limit=.025, maximum_training_time_ratio=1.10,
        seeds=1, independent_scorer_adjudication="pending", promotion_allowed=False,
        scorer="final-answer-v2", scorer_sha256=hashlib.sha256((ROOT/"verifier_v2.py").read_bytes()).hexdigest())
    config = dict(protocol=protocol, profile=resource["profile"], learning_rate=resource["learning_rate"],
        preflight_sha256=hashlib.sha256(preflight.read_bytes()).hexdigest(), dataset_sha256=digest,
        training=training, validation=validation, excluded_ids=sorted(excluded))
    from learning_controls import check_config
    check_config(config)
    manifest = dict(protocol=protocol, profile=config["profile"], learning_rate=config["learning_rate"],
        dataset_sha256=digest, preflight_sha256=config["preflight_sha256"],
        exclusions_sha256=hashlib.sha256(json.dumps(sorted(excluded)).encode()).hexdigest(),
        splits={name:[dict(prompt_id=r["prompt_id"], level=r["level"],
                problem_sha256=hashlib.sha256(r["problem"].encode()).hexdigest(),
                gold_sha256=hashlib.sha256(r["gold_answer"].encode()).hexdigest()) for r in values]
                for name, values in (("training",training),("validation",validation))})
    payload = json.dumps(config, indent=2)+"\n"
    manifest["config_sha256"] = hashlib.sha256(payload.encode()).hexdigest()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(payload)
    manifest_path.write_text(json.dumps(manifest, indent=2)+"\n")
    return dict(training=len(training), validation=len(validation), excluded=len(excluded),
                config_sha256=manifest["config_sha256"], arm_order=order)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--preflight", type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(prepare(a.source, a.output, a.manifest, a.preflight)))
