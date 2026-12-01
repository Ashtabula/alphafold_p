"""Retain measured Cycle 5 evidence without claiming overall acceptance."""
import hashlib,json,os,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def main():
  build=Path(os.environ['LOOP_BUILD_ROOT'])
  def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
  def evidence(name):
    p=build/name
    return dict(path=str(p),sha256=digest(p),report=json.loads(p.read_text())) if p.is_file() else dict(status='NOT_RUN',path=str(p))
  names=['shape-c5-stable-triangle/report.json','shape-c5-triangle-boundaries/report.json',
      'shape-c5-synthetic-n238/report.json','shape-c5-authentic-operator/report.json',
      'test-evidence/shape-c5-full-gate.json','test-evidence/shape-c5-final-gate.json',
      'shape-c5-finalsource-gfp-cli/report.json','shape-c5-finalsource-gfp-regression.json',
      'shape-c5-homologs/report.json']
  for target in ('P10599','P69905'):
    names.extend([f'shape-c5-{target}-{route}{"-final" if target=="P10599" else ""}/report.json' for route in ('gpu','cold','warm')])
    names.extend([f'shape-c5-{target}-{route}-comparison.json' for route in ('cold','warm')])
  names.extend(f'shape-c5-{t}-capacity/report.json' for t in ('P04406','T1079'))
  records={n:evidence(n) for n in names}
  out=dict(cycle=5,timestamp=int(time.time()),status='PARTIAL_OVERALL_ACCEPTANCE',
      authority_sha256='42bdfc29155ddb39fb87ed0bdc5588b19a0e4b76e580c457cb92b7a8312a4dbe',
      engineering_acceptance='NOT_ESTABLISHED; independent review required',evidence=records,
      strategic_guidance=dict(GOAL_ALIGNMENT='Mandatory Owner numerical repair; preserve generalized shapes and model semantics.',
          PROGRESS_TO_ACCEPTANCE='Finite retained case, FP64 stress validation, typed range errors, full local tests, GFP regression and real non-GFP CLI validation.',
          GOAL_DRIFT_CHECK='No clipping, discarded inputs, precision reduction, model changes or unrelated optimization; no revival of canceled benchmark.',
          CRITICAL_PATH='Independent scientific and performance review, two real non-GFP lengths and remote cleanroom remain required until evidenced.',
          COURSE_CORRECTION='Localized FP32 contraction/normalization; retain half projections/NE fast path; measured host resource errors instead of arbitrary length cap.'),
      repair='Only triangle product and center normalization form an FP32 island. Projection/attention/MLP precision and preserved bridge are unchanged. Full interactions retained.',
      root_cause='Retained synthetic N238 outgoing contraction reaches 74419.8046875, exceeding FP16 max65504. Input LayerNorm tap remained finite. Center variance squares also exceed half range. Native LayerNorm alone did not prevent raw contraction overflow.',
      diagnostic_limitations='Two-layer synthetic diagnostic is finite and native/staged bit-exact, but NE vs GPU MSA .000742540543 and Pair .001328428839 exceed its earlier .0005 reference tolerance; same-input MSA L0 .000611318126 also exceeds .0005. Its aggregate finite PASS does not establish that tolerance or biological acceptance.',
      prior_decision='Cycle4 decision to retain the overflowing lowering is historical and superseded by Owner STEER; historical PASS is not current numerical acceptance.',
      failure_history_retained=[evidence('test-evidence/shape-c5-full-gate.json'),evidence('shape-c3-synthetic-n238-finite/report.json'),evidence('shape-c4-tri-isolation/report.json')],
      remaining=dict(remote_cleanroom='NOT_RUN; no push this cycle per direction. Local tests are not remote cleanroom PASS.',
          private_checkpoint='NOT_RUN this cycle; preserve accepted branch/main.',
          larger_targets='Historical capacity ladder and authentic input provenance retained; no universal memory limit or larger-host performance claim.'),
      actual_ane_utilization='UNMEASURED',native_internal_fallback='UNMEASURED',energy='UNMEASURED',
      apple_managed_paths='Explicit products/logs/cache/temp inside task build root; Core ML Apple-managed internal caches not fully exposed or redirected.',
      process_lifecycle='All commands awaited process completion; synchronous native prediction, close/release evidence and retained native streams per report; no process signals or destructive cleanup.')
  tests=build/'test-evidence/shape-c5-final-execution.json'
  if tests.exists():
    tested=json.loads(tests.read_text())['source_sha256']
    out['source_sha256']={n:digest(ROOT/n) for n in tested}
    out['source_matches_tested_bytes']=out['source_sha256']==tested
  for name,path in [('bridge',build/'native-main/site/coremltools/libcoremlpython.so'),
                    ('weights',build/'gfp_inputs/params/params_model_3_ptm.npz')]:
    out[name+'_sha256']=digest(path)
  out['current_gate_results']={n:r['report'].get('status') if 'report' in r else 'NOT_RUN' for n,r in records.items()}
  path=build/'shape-c5-engineering-report.json'
  path.write_text(json.dumps(out,indent=2,allow_nan=False))
  lines=['# Shape generalization Cycle 5','',out['repair'],'',out['root_cause'],'',
      'Synthetic activation at GFP dimensions exposed the failure; authentic GFP biological failure was not established.',
      '',out['diagnostic_limitations'],'','Current artifacts:','']
  lines.extend(f'- `{n}`: {status}' for n,status in out['current_gate_results'].items())
  lines.extend(['','Numerical errors use `CoreMLNumericalRangeError`, structured `NUMERICAL_RANGE` diagnostic and CLI exit65. Recoverable resource errors use exit75. Neither error silently changes route.',
      '', 'The CLI harness accepts `--input-receipt <homolog-report> --target-name <accession>` and validates retained sequence/MSA hashes. `--cache-work-dir` selects task-local cold/warm specialization storage. Standard model_3_ptm, seed42, subbatch16, Main512/Extra5120, full r3 settings are retained.',
      '', 'Boundary component tests cover odd/even N17/64/105/238/335, awkward channels, zero products, variance-only overflow and raw contraction overflow, against FP64 on exact half inputs. Complete model accuracy remains a separate gate.',
      '', 'Prediction TM scores are explicitly Kabsch full-index lower bounds on globally optimized TM-score, not an exact maximum claim.',
      '', 'Remote cleanroom and private publication are NOT_RUN this cycle; overall acceptance remains partial. Runtime ANE utilization, native internal fallback and energy are UNMEASURED.',
      '',f'Engineering report SHA256: `{digest(path)}`',f'Bridge SHA256: `{out["bridge_sha256"]}`',f'Weights SHA256: `{out["weights_sha256"]}`'])
  (ROOT/'docs/ANE_SHAPE_GENERALIZATION_CYCLE5.md').write_text('\n'.join(lines)+'\n')
  print(json.dumps(dict(path=str(path),sha256=digest(path),gates=out['current_gate_results'],source_matches_tested_bytes=out.get('source_matches_tested_bytes')),indent=2))
if __name__=='__main__':main()
