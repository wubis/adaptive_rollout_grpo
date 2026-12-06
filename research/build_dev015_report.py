"""Render the DEV-015 tables directly from the reconciled public numbers."""
import argparse
from pathlib import Path
from research.run_dev015 import read


def interval(bounds):
    return 'unavailable' if bounds is None else f'{bounds[0]:+.2f} to {bounds[1]:+.2f}'


def render(results, resources, audit):
    rows=results['arms']
    comparisons=results['comparisons']
    labels={'fixed8':'Fixed-8','adaptive':'Adaptive','random':'Random'}
    lines=['# DEV-015 · On-policy learning at matched token budgets','',
           f"The experiment completed {len(rows)} trajectories across {len(results['complete_triplets'])} "
           "paired seed triplets. Each trained two questions per update with all 16 generated responses. "
           "Recorded accuracy is the proportion of 128 held-out development questions credited by frozen verifier v2.",
           '', '## Primary endpoint','',
           '| Adaptive minus control | Per-seed differences, pp | Mean, pp | Seed SD, pp | 95% seed t interval, pp | 95% question-bootstrap interval, pp | Exact sign-flip p |',
           '|---|---|---:|---:|---|---|---:|']
    for control,r in comparisons.items():
        ds=', '.join(f'{d:+.2f}' for d in r['paired_seed_differences_pp'])
        sd='unavailable' if r['sample_sd_pp'] is None else f"{r['sample_sd_pp']:.2f}"
        lines.append(f"| {labels[control]} | {ds} | {r['mean_pp']:+.2f} | {sd} | "
                     f"{interval(r['seed_t_interval_pp'])} | {interval(r['conditional_question_interval_pp'])} | "
                     f"{r['sign_flip_p']:.3f} |")
    lines+=['','The seed columns use the registered seed order. Whole-question bootstrap resampling preserves '
           'all scores on a question and conditions on the trained models. The seed t interval treats the '
           'development population as fixed. With three seeds, the minimum two-sided exact sign-flip p-value is 0.25. A zero-width resampling interval can arise when every observed paired difference is zero. It supplies no equivalence guarantee for new seeds or questions.',
           '', '## Learning curves','',
           '| Seed | Arm | Recorded correct at 0 / 30k / 60k / 90k (of 128) | Actual training tokens at those checkpoints | Normalized AUC |',
           '|---:|---|---|---|---:|']
    for r in rows:
        scores=' / '.join(str(c['correct']) for c in r['curve'])
        xs=' / '.join(f"{c['actual']:,}" for c in r['curve'])
        lines.append(f"| {r['seed']} | {labels[r['arm']]} | {scores} | {xs} | {r['auc']:.4f} |")
    lines+=['','![Recorded accuracy against actual cumulative training tokens](figures/dev015_learning.png)',
           '', 'Concentric markers show coincident arm scores at their observed token coordinates. AUC uses linear interpolation between the four observed evaluation points. Dividing by each '
           "trajectory's actual terminal token count gives average recorded accuracy over its training budget.",
           '', '## Collection, optimization and compute','',
           '| Seed | Arm | Updates | Final group sizes 4/12 · 8/8 · 12/4 | Final mixed / groups | Short-cap updates | Training generated / optimized | Evaluation generated | Logical input | Worker min | Peak GiB |',
           '|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        sizes=' · '.join(str(r['group_sizes'].get(k,0)) for k in ('4/12','8/8','12/4'))
        lines.append(f"| {r['seed']} | {labels[r['arm']]} | {r['steps']} | {sizes} | {r['mixed_groups']} / {r['groups']} "
                     f"| {r['reduced_cap_updates']} | {r['train_tokens']:,} / {r['optimized']:,} | "
                     f"{r['evaluation_tokens']:,} | {r['input_tokens']:,} | {r['wall_seconds']/60:.1f} | "
                     f"{r['peak_bytes']/2**30:.2f} |")
    lines+=['','![Allocation rates and compute by seed and arm](figures/dev015_allocation_compute.png)',
           '','At each milestone the shared budget rule reduces the per-response cap when a full update '
           'could exceed the remaining tokens. This permits exact whole-update accounting at the cost of '
           'more truncation near a checkpoint. Actual update counts and the number of distinct questions can differ.',
           '', '| Arm, pooled descriptive counts | Prompt visits (unique within a seed) | Discordant probes | Uniform prompt given all eight extras | Uniform prompt ended mixed among discordant pairs | Final mixed groups per 1k training tokens |',
           '|---|---:|---:|---:|---:|---:|']
    for arm,label in labels.items():
        cells=[r for r in rows if r['arm']==arm]
        if not cells:continue
        total=lambda key:sum(r[key] for r in cells)
        lines.append(f"| {label} | {total('unique_train_prompts')} | {total('uniform_in_discordant_pairs')} | "
                     f"{total('uniform_given_eight')} | {total('uniform_ended_mixed')} | "
                     f"{1000*total('mixed_groups')/total('train_tokens'):.3f} |")
    lines+=['', '| Arm, summed over seeds | Training collection and scoring, min | Optimizer update, min | Held-out generation and scoring, min | Total worker time, min |',
            '|---|---:|---:|---:|---:|']
    for arm,label in labels.items():
        cells=[r for r in rows if r['arm']==arm]
        if cells:
            durations=[sum(r[key] for r in cells)/60 for key in
                       ('collection_seconds','update_seconds','evaluation_seconds','wall_seconds')]
            lines.append('| '+label+' | '+' | '.join(f'{minutes:.1f}' for minutes in durations)+' |')
    lines+=['', 'Total worker time also includes initialization, checkpointing and bookkeeping.']
    c=resources
    lines+=['',f"The completed learning arms generated **{c['comparative_training']:,} training tokens** "
           f"and **{c['comparative_evaluation']:,} greedy evaluation tokens**. They optimized "
           f"**{c['comparative_optimized']:,}** training tokens. Including the separate preflight, physical generation "
           f"totaled **{c['completed_and_preflight_generated']:,}** tokens with "
           f"**{c['completed_and_preflight_input']:,}** logical input tokens. The learning series occupied the device "
           f"for {c['series_wall_seconds']/3600:.2f} hours, with peak PyTorch allocation "
           f"{c['peak_bytes']/2**30:.2f} GiB on a {c['device_bytes']/2**30:.2f} GiB Tesla T4. "
           f"The displayed balance decreased by {c['displayed_units_consumed']:.2f} existing compute units. "
           f"The release check reported {c['remaining_assignments']} active assignments.",
           '', '## Scoring and independent review','',
           f"The stratified blind audit selected {audit['sampled_source_views']} of {audit['source_population']:,} "
           f"evaluation views and deduplicated them to {audit['unique_cases']} original-task cases. A reviewer "
           "must lock answer extraction before seeing the references. A subsequent non-independent Codex review "
           "covered both this packet and the 36 DEV-013 cases. Independent human adjudication remains open. "
           "[Audit sampling and packet hashes](dev015_audit_summary.json) · "
           "[Review findings and terminal-score sensitivity](final_report.md#what-the-scorer-review-changes)",'',
           '| Arm | Evaluation answers | Unparseable | Truncated | Strict numeric cross-check coverage | Strict disagreements |',
           '|---|---:|---:|---:|---:|---:|']
    for arm,label in labels.items():
        cells=[r for r in rows if r['arm']==arm]
        if not cells:continue
        count=lambda field,key:sum(r[field].get(key,0) for r in cells)
        lines.append(f"| {label} | {sum(sum(t['n'] for t in r['curve']) for r in cells)} | "
            f"{count('v2_status','evaluation_unparseable')} | {count('v2_status','evaluation_truncated')} | "
            f"{count('strict_literal','evaluation_covered')} | {count('strict_literal','evaluation_disagree')} |")
    lines+=['','The narrow cross-check covers a single closed terminal numeric box on an untruncated response '
           'with a numeric reference. Agreement is a restricted deterministic check. Mathematical correctness '
           'on the original task requires separate adjudication.',
           '', '## Interpretation','',
           ('The recorded-score comparison met its prespecified exploratory margins against both controls.'
            if results['favorable_recorded_endpoint'] else
            'The recorded-score comparison did not meet its prespecified exploratory margins against both controls.'),
           'The experiment measures the effect of the complete allocation rule, including outcome-dependent '
           'group size, probe reuse, budget-boundary truncation and optimizer dynamics. The registered bias '
           'example shows why equal prompt weighting cannot isolate a fixed-eight gradient effect. '
           'The finite Algebra population, three training seeds and extraction errors limit generalization. '
           'These results close the planned exploratory comparison. Independent scoring and a separately '
           'frozen confirmation would be needed for a mathematical-accuracy promotion claim.',
           '', '[Registered protocol](dev015_design.md) · [Machine-readable learning results](dev015_results.json) · '
           '[Resource summary](dev015_compute.json) · [Post-hoc adapter and greedy-response measurements](dev015_policy_sensitivity.json) · '
           '[Execution and adjudication instructions](workflow.md#reproduce-dev-015-probe-reusing-learning)']
    return '\n'.join(lines)+'\n'


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('results','resources','audit','output'):p.add_argument(name,type=Path)
    a=p.parse_args();a.output.write_text(render(read(a.results),read(a.resources),read(a.audit)))
