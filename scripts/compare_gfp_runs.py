"""Report measured same-input prediction differences without claiming acceptance."""
import argparse
import json
import os
from pathlib import Path
import numpy as np


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument('reference')
  parser.add_argument('candidate')
  parser.add_argument('--output', required=True)
  args = parser.parse_args()
  root = Path(os.environ['LOOP_BUILD_ROOT'])
  ref_dir, cand_dir = root / args.reference, root / args.candidate
  r, c = [json.loads((p / 'report.json').read_text()) for p in (ref_dir, cand_dir)]
  same = {k: r[k] == c[k] for k in
          ('sequence', 'seed', 'model', 'recycles', 'template_free', 'msa_sha256', 'settings')}
  if not all(same.values()):
    raise ValueError(f'Comparison inputs/settings differ: {same}')
  a, b = [np.load(p / 'prediction.npz') for p in (ref_dir, cand_dir)]
  x, y = a['positions'].astype(np.float64), b['positions'].astype(np.float64)
  mask = (a['atom_mask'] * b['atom_mask']) > 0
  ca_x, ca_y = x[:, 1], y[:, 1]
  xc, yc = ca_x - ca_x.mean(axis=0), ca_y - ca_y.mean(axis=0)
  u, _, vt = np.linalg.svd(xc.T @ yc)
  rotation = u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt
  report = dict(same_inputs_and_settings=same,
      plddt_max_abs_diff=float(np.abs(a['plddt'] - b['plddt']).max()),
      positions_max_abs_diff=float(np.abs(x - y)[mask].max()),
      ca_rmsd_unaligned=float(np.sqrt(np.mean(np.sum((ca_x - ca_y)**2, axis=-1)))),
      ca_rmsd_aligned=float(np.sqrt(np.mean(np.sum((xc @ rotation - yc)**2, axis=-1)))),
      reference_warm_s=r['warm_predict_s'], candidate_warm_s=c['warm_predict_s'],
      warm_speed_ratio=r['warm_predict_s'] / c['warm_predict_s'],
      reference_peak_rss_bytes=r['peak_rss_bytes'], candidate_peak_rss_bytes=c['peak_rss_bytes'],
      reference_fallback_counts=r.get('fallback_counts'), candidate_fallback_counts=c.get('fallback_counts'),
      historical_input_identity='UNVERIFIED: count-matched reproduction only',
      engineering_acceptance='NOT_VERIFIED')
  Path(args.output).write_text(json.dumps(report, indent=2))
  print(json.dumps(report, indent=2))


if __name__ == '__main__':
  main()
