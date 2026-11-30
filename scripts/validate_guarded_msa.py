"""Compare isolated guarded GFP execution against retained full GPU arrays."""
import argparse
import json
import os
from pathlib import Path
import numpy as np


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument('--label', required=True)
  parser.add_argument('--recycles', type=int, required=True)
  args = parser.parse_args()
  root = Path(__file__).resolve().parents[1]
  build = Path(os.environ['LOOP_BUILD_ROOT'])
  reference = build / f'cycle3-gpu-r{args.recycles}'
  candidate = build / args.label
  a, b = [json.loads((p / 'report.json').read_text()) for p in (reference, candidate)]
  gates = {f'same_{key}': a[key] == b[key] for key in
           ('sequence', 'seed', 'model', 'recycles', 'template_free', 'msa_sha256', 'settings')}
  gates.update(input_gates=all(b['gates'].values()),
               completed=b['status'] == 'OBSERVED_NOT_ACCEPTED',
               compact_executed=b.get('compaction_counts', {}).get('executed') == 96*(args.recycles+1),
               no_fallback=not b.get('fallback_counts'),
               no_compaction_failures=not b['coreml_compile_stats'].get('compaction_failures'))
  arrays = [np.load(p / name) for p, name in ((reference, 'prediction.npz'),
            (candidate, 'prediction.npz'), (candidate, 'cold-prediction.npz'))]
  errors = {}
  intermediate_path = build / (args.label+'-intermediates.json')
  if intermediate_path.exists():
    diagnostic = json.loads(intermediate_path.read_text())
    gates['complete_expected_intermediates'] = len(diagnostic['records']) == 96*(args.recycles+1)
    gates['all_intermediates_exact'] = bool(diagnostic['records']) and all(
        all(r['gates'].values()) for r in diagnostic['records'])
  for key in ('plddt', 'positions', 'atom_mask'):
    gates[key+'_exact'] = bool(np.array_equal(arrays[0][key], arrays[1][key]))
    gates[key+'_cold_warm_exact'] = bool(np.array_equal(arrays[1][key], arrays[2][key]))
    errors[key] = float(np.max(np.abs(arrays[0][key]-arrays[1][key])))
  report = dict(status='PASS' if all(gates.values()) else 'FAIL', gates=gates,
      timing_scope='paired diagnostic (double execution)' if (build / (args.label+'-intermediates.json')).exists() else 'isolated optimized inference',
      errors=errors, reference=str(reference), candidate=str(candidate),
      warm_predict_s=b['warm_predict_s'], reference_warm_s=a['warm_predict_s'],
      cold_predict_s=b['cold_predict_s'], jax_compile_s=b.get('jax_compile_s'),
      coreml_prepare_s=b['coreml_prepare_s'], peak_rss_bytes=b['peak_rss_bytes'],
      thermal_start=b['thermal_state_start'], thermal_end=b['thermal_state_end'],
      production_default_enabled=False, engineering_acceptance='NOT_ESTABLISHED')
  path = root / '.loop/runtime' / (args.label+'-gate.json')
  path.write_text(json.dumps(report, indent=2))
  print(json.dumps(report, indent=2))
  return 0 if all(gates.values()) else 1


if __name__ == '__main__':
  raise SystemExit(main())
