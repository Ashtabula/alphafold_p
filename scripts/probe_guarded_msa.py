"""Paired per-block validation of guarded dispatch; never use for timing claims."""
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from alphafold.model import macos_coreml as cm
from scripts import benchmark_real_gfp


def main():
  label = sys.argv[sys.argv.index('--label') + 1]
  output = Path(os.environ['LOOP_BUILD_ROOT']) / (label + '-intermediates.json')
  original = cm.CoreMLHybridRuntime.run_evoformer_block_fused
  records = []
  expected = 96 * (int(sys.argv[sys.argv.index('--recycles') + 1]) + 1)
  code = None
  def checkpoint(terminal=False):
    gates = dict(all_intermediates_exact=bool(records) and all(
        all(r['gates'].values()) for r in records), complete_expected_blocks=len(records)==expected)
    tmp = output.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(status=('PASS' if code == 0 and all(gates.values()) else 'FAIL')
        if terminal else 'RUNNING', gates=gates, records=records,
        diagnostic_double_execution=True), indent=2))
    tmp.replace(output)
  def paired(self, *args):
    self.compact_main_msa = False
    full = original(self, *args)
    self.compact_main_msa = True
    compact = original(self, *args)
    gates = {name + '_exact': bool(np.array_equal(a, b))
             for name, a, b in zip(('msa', 'pair'), full, compact)}
    records.append(dict(layer=int(args[1]), gates=gates,
        max_abs=[float(np.max(np.abs(a-b))) for a, b in zip(full, compact)]))
    checkpoint()
    # Numerical divergence is retained as FAIL and cannot propagate as success.
    if not all(gates.values()):
      raise ValueError('Guarded compaction intermediate mismatch')
    return compact
  cm.CoreMLHybridRuntime.run_evoformer_block_fused = paired
  try:
    code = benchmark_real_gfp.main()
    return code
  finally:
    cm.CoreMLHybridRuntime.run_evoformer_block_fused = original
    checkpoint(terminal=True)


if __name__ == '__main__':
  raise SystemExit(main())
