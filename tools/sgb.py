#!/usr/bin/env python3
"""Run the main benchmark workflows from one entrypoint."""
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[1]
COMMANDS = {
    'manifest': 'evaluation/manifests/build_primary_pair_manifest.py',
    'evaluate': 'evaluation/metrics/evaluate_stereogenbench_metrics.py',
    'fid': 'evaluation/metrics/compute_fid_metrics.py',
    'fvd': 'evaluation/metrics/compute_fvd_metrics.py',
    'summary': 'evaluation/metrics/summarize_metrics_by_group.py',
    'summary-fid': 'evaluation/metrics/summarize_fid_by_group.py',
    'summary-fvd': 'evaluation/metrics/summarize_fvd_by_group.py',
    'paired-manifest': 'experiments/rebuttal/prepare_paired_manifest.py',
    'prepare-g0': 'experiments/rebuttal/prepare_g0_frame_inputs.py',
    'score-frames': 'experiments/rebuttal/score_frame_predictions.py',
    'merge-paired': 'experiments/rebuttal/merge_paired_metrics.py',
    'analyze-paired': 'experiments/rebuttal/analyze_paired_baseline.py',
    'analyze-resolution': 'experiments/rebuttal/analyze_resolution_ranking.py',
    'prepare-transfer-eval': 'experiments/transfer/preparation/prepare_m2svid_eval.py',
}


def main():
    if len(sys.argv) < 2 or sys.argv[1] in {'-h', '--help', '--list'}:
        print('Usage: python tools/sgb.py COMMAND [arguments]\n')
        for name, path in COMMANDS.items():
            print(f'  {name:23} {path}')
        return
    command = sys.argv[1]
    if command not in COMMANDS:
        raise SystemExit(f'Unknown command {command!r}; use --list.')
    script = ROOT / COMMANDS[command]
    sys.path[:0] = [str(script.parent), str(ROOT / 'generation')]
    sys.argv = [str(script), *sys.argv[2:]]
    runpy.run_path(str(script), run_name='__main__')


if __name__ == '__main__':
    main()
