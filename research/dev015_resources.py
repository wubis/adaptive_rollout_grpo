"""Report physical generation and measured compute without charging a reused probe twice."""
import csv
from pathlib import Path
import argparse
from research.dev014_compute import usage_field
from research.run_dev015 import SPEC, read
from learning_controls import save


def resource_summary(results,preflight,control,watch):
    spec=read(SPEC);proof=read(control/'proof.json')
    status=read(watch/'latest.json')
    if status['series'] is None or len(results['arms'])!=status['series']['complete']:
        raise ValueError('Terminal series and reconciled arm counts differ')
    start=proof['deadline']-spec['max_series_seconds']
    end=status['series']['finished']
    pre_units=usage_field((control/'usage-preflight.txt').read_text(),'Current balance')
    end_usage=(control/'usage-end.txt').read_text()
    end_units=usage_field(end_usage,'Current balance')
    rows=results['arms']
    training=sum(r['train_tokens'] for r in rows); ev=sum(r['evaluation_tokens'] for r in rows)
    inputs=sum(r['input_tokens'] for r in rows); optimized=sum(r['optimized'] for r in rows)
    samples=[]
    if (control/'gpu-samples.csv').exists():
        with (control/'gpu-samples.csv').open() as f:
            samples=[{k:float(v) for k,v in row.items()} for row in csv.DictReader(f)]
    covered=active=energy=0.
    for a,b in zip(samples,samples[1:]):
        dt=b['unix']-a['unix']
        if 0<dt<=45 and start<=a['unix']<b['unix']<=end:
            covered+=dt;active+=dt*(a['utilization_pct']+b['utilization_pct'])/200
            energy+=dt*(a['power_w']+b['power_w'])/2
    return dict(comparative_completed_arms=len(rows),failed_arms=status['series']['failures'],
                comparative_training=training,comparative_optimized=optimized,
                comparative_evaluation=ev,comparative_input=inputs,
                preflight_train=preflight['update']['generated'],preflight_eval=preflight['eval']['generated'],
                preflight_input=preflight['inputs'],preflight_worker_seconds=preflight['seconds'],
                completed_and_preflight_generated=training+ev+preflight['tokens'],
                completed_and_preflight_optimized=optimized+preflight['update']['optimized'],
                completed_and_preflight_input=inputs+preflight['inputs'],
                completed_and_preflight_eval=ev+preflight['eval']['generated'],
                series_wall_seconds=end-start,completed_arm_seconds=sum(r['wall_seconds'] for r in rows),
                peak_bytes=max([preflight['peak']]+[r['peak_bytes'] for r in rows]),device_bytes=preflight['memory'],
                sampled_covered_seconds=covered,sampled_active_equivalent_seconds=active,
                sampled_energy_kwh=energy/3.6e6,sampled_board_peak_mib=max((r['memory_mib'] for r in samples),default=None),
                displayed_units_consumed=round(pre_units-end_units,2),
                remaining_assignments=int(usage_field(end_usage,'Active assignments')),
                source=proof['commit'],weight_sha256=proof['weights'],dataset_sha256=proof['dataset'])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('results',type=Path)
    for arg in ('control','downloads','output'):p.add_argument(arg,type=Path)
    a=p.parse_args();save(a.output,resource_summary(read(a.results),read(SPEC.parent/'dev015_preflight_results.json'),
                                                  a.control,a.downloads))
