"""Paired authentic-tensor diagnostic; original path is the default.

This proves or rejects candidate equivalence before enabling any compact path.
No feature rows, input settings, callbacks or final representations are dropped.
Use benchmark_real_gfp arguments, including a fresh --label and r0/r3.
"""
import json
import hashlib
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from alphafold.model import macos_coreml
from scripts import benchmark_real_gfp


def main():
  return_verified = '--return-verified-clustered' in sys.argv
  if return_verified:
    sys.argv.remove('--return-verified-clustered')
  cls = macos_coreml.CoreMLHybridRuntime
  prepare = cls.prepare
  original_evo = cls.run_evoformer_block_fused
  original_extra = cls.run_extra_msa_block_fused
  report = dict(engineering_acceptance='NOT_VERIFIED',
                production_compaction_enabled=False, comparisons=[],
                return_verified_clustered=return_verified,
                reason='Experimental paired execution; only exact clustered candidates may be returned')
  candidates = {}
  output = Path(os.environ['LOOP_BUILD_ROOT']) / (
      ('adaptive-candidate-r' if return_verified else 'adaptive-probe-r') +
      sys.argv[sys.argv.index('--recycles') + 1] + '.json')

  def checkpoint():
    tmp = output.with_suffix('.tmp')
    tmp.write_text(json.dumps(report, indent=2))
    tmp.replace(output)

  def prepared(self, params, *args, **kwargs):
    self._probe_params = params
    return prepare(self, params, *args, **kwargs)

  def compare(self, prefix, layer, msa, mask, pair, pair_mask, extra=False):
    fn = original_extra if extra else original_evo
    reference = fn(self, prefix, layer, msa, mask, pair, pair_mask)
    active = np.any(mask != 0, axis=-1)
    inactive = np.flatnonzero(~active)
    item = dict(stack='extra' if extra else 'evo', layer=int(layer),
                full_rows=len(msa), active_rows=int(active.sum()))
    if return_verified and extra:
      # The clustered-only candidate run must not repeat the failed extra-MSA
      # simplification or make it a prerequisite. Execute the full extra stack.
      item.update(status='ORIGINAL_RETAINED', candidate_returned=False)
      report['comparisons'].append(item)
      checkpoint()
      return reference
    # Keep every genuine row in order, plus a representative masked row. All
    # removed activations must be identical so they can be reconstructed. For
    # ordinary column attention require an active key at every residue. For
    # GlobalAttention allow all-masked only when every row is identical: the
    # uniform mean of identical V is independent of its multiplicity. OPM still
    # executes, including its output bias and epsilon normalization.
    uniform_padding = bool(len(inactive) and np.all(msa[inactive] == msa[inactive[0]]))
    safe_columns = bool(np.all(np.any(mask != 0, axis=0)))
    all_masked_identical = bool(extra and not active.any() and uniform_padding)
    if not uniform_padding or not (safe_columns or all_masked_identical):
      item.update(status='ORIGINAL_REQUIRED', uniform_padding=uniform_padding,
                  every_column_has_active_key=safe_columns)
    else:
      kept = np.sort(np.r_[np.flatnonzero(active), inactive[0]])
      item.update(query_kept=bool(kept[0] == 0),
          active_rows_preserved_in_order=bool(np.array_equal(
              kept[active[kept]], np.flatnonzero(active))),
          kept_indices_sha256=hashlib.sha256(kept.tobytes()).hexdigest())
      inverse = np.full(len(msa), int(np.flatnonzero(kept == inactive[0])[0]))
      inverse[kept] = np.arange(len(kept))
      tag = (extra, len(kept), msa.shape[1], self.compute_units_name)
      if tag not in candidates:
        rt = cls(precision=self.precision_name, compute_units=self.compute_units_name,
                 enabled_subgraphs=('extra_msa_block_fused',) if extra else ('evoformer_block_fused',),
                 work_dir=self.work_dir / ('compact-' + str(len(kept))), inspect_first_layer_plan=False)
        prepare(rt, self._probe_params, num_res=pair.shape[0],
                num_seq=len(kept) if not extra else 0,
                num_extra_seq=len(kept) if extra else 0,
                num_evoformer_blocks=self.compile_stats['num_evoformer_blocks'])
        if rt.compile_stats['failed_subgraphs']:
          raise RuntimeError(repr(rt.compile_stats))
        candidates[tag] = rt
      rt = candidates[tag]
      start = time.perf_counter()
      candidate = fn(rt, prefix, layer, msa[kept], mask[kept], pair, pair_mask)
      reconstructed = candidate[0][inverse]
      item.update(compact_rows=len(kept), candidate_s=time.perf_counter() - start,
                  msa_max_abs=float(np.max(np.abs(reference[0] - reconstructed))),
                  pair_max_abs=float(np.max(np.abs(reference[1] - candidate[1]))),
                  msa_exact=bool(np.array_equal(reference[0], reconstructed)),
                  pair_exact=bool(np.array_equal(reference[1], candidate[1])))
      item['status'] = 'EXACT' if item['msa_exact'] and item['pair_exact'] else 'NOT_EXACT'
      item['candidate_returned'] = return_verified and not extra and item['status'] == 'EXACT'
    report['comparisons'].append(item)
    checkpoint()
    if item.get('candidate_returned'):
      return np.ascontiguousarray(reconstructed), np.ascontiguousarray(candidate[1])
    return reference

  cls.prepare = prepared
  cls.run_evoformer_block_fused = lambda self, *args: compare(self, *args)
  cls.run_extra_msa_block_fused = lambda self, *args: compare(self, *args, extra=True)
  try:
    code = benchmark_real_gfp.main()
    report['process_result'] = code
    report['status'] = 'OBSERVED_NOT_ACCEPTED'
    return code
  finally:
    cls.prepare = prepare
    cls.run_evoformer_block_fused = original_evo
    cls.run_extra_msa_block_fused = original_extra
    for rt in candidates.values():
      rt.close()
    checkpoint()


if __name__ == '__main__':
  raise SystemExit(main())
