"""Common CSV, JSON and Markdown summaries for grouped FID/FVD runs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from release_io import json_dumps
from table_utils import write_csv


def summarize(metric: str, output_root: Path) -> int:
    is_fid = metric == 'fid'
    real_key, pred_key = ('real_frames', 'pred_frames') if is_fid else ('i3d_real_clips', 'i3d_pred_clips')
    fields = ['split', 'group', 'model_name', 'variant', metric, real_key, pred_key,
              'num_samples', 'missing_predictions', 'frame_stride', 'max_frames']
    fields += ['metric_width', 'metric_height'] if is_fid else ['i3d_clip_stride', 'i3d_clip_len', 'i3d_feature_dim']
    fields += ['pred_root']

    rows = []
    for path in sorted(output_root.glob(f'*/*/*/{metric}_metrics.json')):
        payload = json.loads(path.read_text(encoding='utf-8'))
        # The source ledger is run-wide, so this count is repeated for each group.
        missing_count = len(payload.get('missing') or [])
        rows.extend({**row, 'missing_predictions': missing_count}
                    for row in payload.get('results', []))
    rows.sort(key=lambda row: tuple(str(row.get(key)) for key in ['group', 'model_name', 'variant']))
    stem = output_root / f'summary_{metric}_by_group'
    write_csv(stem.with_suffix('.csv'), rows, fields)
    stem.with_suffix('.json').write_text(json_dumps(rows, indent=2, sort_keys=True), encoding='utf-8')

    title, unit = metric.upper(), 'frames' if is_fid else 'clips'
    lines = [f'# {title} by Group', '',
             f'| Group | Model | Variant | {title} ↓ | Real {unit} | Pred {unit} | Samples | Missing |',
             '|---|---|---|---:|---:|---:|---:|---:|']
    for row in rows:
        value = row.get(metric)
        score = '' if value is None else f'{float(value):.4f}'
        cells = [row.get('group', ''), row.get('model_name', ''), row.get('variant', ''), score,
                 row.get(real_key, ''), row.get(pred_key, ''), row.get('num_samples', ''),
                 row.get('missing_predictions', '')]
        lines.append('| ' + ' | '.join(map(str, cells)) + ' |')
    stem.with_suffix('.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return len(rows)


def main(metric: str) -> int:
    parser = argparse.ArgumentParser(description=f'Summarize {metric.upper()} outputs by seen/unseen and uniform/IPD groups.')
    parser.add_argument('--output-root', type=Path, required=True)
    args = parser.parse_args()
    count = summarize(metric, args.output_root)
    print(json_dumps({'rows': count, 'output_root': 'OUTPUT_ROOT'}))
    return 0
