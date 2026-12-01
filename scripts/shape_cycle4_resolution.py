"""Machine-check the assigned white-noise dynamic-range decision rule."""
import hashlib,json,os
from pathlib import Path
def main():
  build=Path(os.environ['LOOP_BUILD_ROOT']);p=build/'shape-c4-tri-isolation/report.json';r=json.loads(p.read_text())
  variants={v['variant']:v['internal'] for v in r['observations']}
  cpu,gpu,native=[variants[k] for k in ('cpu32_explicit','gpu16_explicit','gpu16_native')]
  gates=dict(raw_fp32_product_exceeds_fp16=cpu['tap_tmo_product']['max_abs']>65504,
      gpu_product_nonfinite=gpu['tap_tmo_product']['nonfinite']>0,
      native_norm_does_not_resolve=native['tap_tmo_product']['nonfinite']==gpu['tap_tmo_product']['nonfinite'] and native['out']['nonfinite']==gpu['out']['nonfinite'],
      finite_input_norm=gpu['tap_tmo_ln']['nonfinite']==native['tap_tmo_ln']['nonfinite']==0,
      compiler_clean=r['ANECCompile_FAILED_count']==0)
  report=dict(status='PASS' if all(gates.values()) else 'FAIL',gates=gates,
      decision='Retain verified opm_pair lowering; raw l@rr exceeds FP16 range on unphysical white-noise case. No production arithmetic patch.',
      evidence=dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()),
      retained_failure='Cycle 3 synthetic N238 nonfinite result remains FAIL; this decision does not relabel it',
      engineering_acceptance='NOT_VERIFIED')
  q=build/'shape-c4-resolution.json';q.write_text(json.dumps(report,indent=2));print(q)
  return int(report['status']!='PASS')
if __name__=='__main__':raise SystemExit(main())
