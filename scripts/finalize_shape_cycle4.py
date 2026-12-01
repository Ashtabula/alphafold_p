"""Aggregate measured Cycle 4 outcomes, preserving failures and unrun scope."""
import hashlib,json,os,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
  build=Path(os.environ['LOOP_BUILD_ROOT'])
  def read(p):return json.loads(p.read_text())
  def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
  def evidence(p):return dict(path=str(p),sha256=digest(p))
  ladder=[]
  for n in (64,128,238,384,505,768,949):
    for k in (342,512):
      p=build/f'shape-c4-ladder-k{k}-n{n}/report.json'
      r=read(p) if p.exists() else dict(status='NOT_RUN',gates={})
      item=dict(N=n,K=k,status=r['status'],gates=r['gates'],evidence=evidence(p) if p.exists() else None)
      for key in ('admission','error','reason','peak_rss_bytes','ANECCompile_FAILED_count','native_vs_stage_ne','ne_vs_gpu16','native_timings','native_warm_timings','preparation_s','stages','before','after'):
        if key in r:item[key]=r[key]
      ladder.append(item)
  tests=read(build/'test-evidence/shape-c4-full-gate.json')
  tested=read(build/'test-evidence/shape-c4-full-execution.json')['source_sha256']
  hashes={name:digest(ROOT/name) for name in tested}
  gfp=build/'shape-c4-gfp-regression.json';cli=build/'shape-c4-gfp-cli/report.json';msa=build/'shape-c4-homologs/report.json'
  out=dict(status='CYCLE4_EVIDENCE_READY_PARTIAL_OVERALL_ACCEPTANCE',cycle=4,timestamp=int(time.time()),
      authority_sha256='bb02f088bae95459d70295736c334388f5961b93f5c8f841621b701c452e32c9',
      engineering_acceptance='NOT_ESTABLISHED; independent review required',
      strategic_guidance=dict(GOAL_ALIGNMENT='General admissible shapes; host is validation only, no design cap or mandatory tiling.',
          PROGRESS_TO_ACCEPTANCE='Primitive overflow decision, full serial stage ladder, GFP r3 CLI regression, full local tests and real homolog provider requests.',
          GOAL_DRIFT_CHECK='No repeated small-N factorial, no white-noise optimization campaign, no non-GFP full r3, push or merge.',
          CRITICAL_PATH='Real non-GFP full r3 hybrid evidence at multiple lengths and remote cleanroom remain for later authorized cycles.',
          COURSE_CORRECTION='Choose safely admitted authentic proteins with verified real homolog MSAs; do not squeeze larger targets into this host.'),
      overflow_isolation=dict(**evidence(build/'shape-c4-tri-isolation/report.json'),report=read(build/'shape-c4-tri-isolation/report.json')),
      overflow_decision=dict(**evidence(build/'shape-c4-resolution.json'),report=read(build/'shape-c4-resolution.json')),
      lowering_change='NONE; raw FP32 triangle product exceeds FP16 maximum and native layer norm does not resolve the synthetic failure.',
      hardware_ladder=ladder,full_local_regression=dict(**evidence(build/'test-evidence/shape-c4-full-gate.json'),report=tests),
      source_matches_tested_bytes=hashes==tested,source_sha256=hashes,
      gfp_regression=dict(**evidence(gfp),report=read(gfp)) if gfp.exists() else dict(status='NOT_RUN'),
      gfp_cli=dict(**evidence(cli),report=read(cli)) if cli.exists() else dict(status='NOT_RUN'),
      homolog_acquisition=dict(**evidence(msa),report=read(msa)) if msa.exists() else dict(status='NOT_RUN'),
      failed_history_retained=[evidence(p) for p in (build/'shape-c3-synthetic-n238-finite/report.json',build/'shape-c3-pair-localizer/report.json',build/'shape-c2-synthetic/report.json')],
      unrun=dict(non_GFP_full_r3='NOT_RUN per Cycle 4 instruction; no component probe is a biological result',
          remote_cleanroom='NOT_RUN per Cycle 4 no-push instruction; local regression does not establish remote cleanroom PASS',
          push_merge='NOT_RUN per Cycle 4 instruction; pinned HEAD and protected branches preserved',
          T1061_T1044='No full biological prediction attempted; larger-memory hardware performance unmeasured'),
      bridge_sha256=digest(build/'native-main/site/coremltools/libcoremlpython.so'),
      weights_sha256=digest(build/'gfp_inputs/params/params_model_3_ptm.npz'),
      actual_ane_utilization='UNMEASURED',native_internal_fallback='UNMEASURED',energy='UNMEASURED',
      apple_managed_paths='All explicit products, logs, scratch and caches task-local. Core ML internal managed writes not fully exposed; paths/errors retained per preparation record. Read-only sandbox git emitted confstr /tmp warning; no intentional generated output requested there.',
      process_completion='All diagnostic, ladder, CLI, test and provider operations awaited final process exits; native streams retained and closed. No signals, raw PID cleanup or device operations used.')
  out['cycle_gates']=dict(resolution=read(build/'shape-c4-resolution.json')['status']=='PASS',
      admitted_ladder_clean=all(r['status'] in ('PASS','NOT_RUN_CAPACITY') for r in ladder),
      full_local_regression=tests['status']=='PASS' and all(tests['gates'].values()),
      tested_bytes=out['source_matches_tested_bytes'],
      gfp_regression=gfp.exists() and read(gfp)['status']=='PASS',
      msa_acquisition=msa.exists() and all(t['status']=='AVAILABLE' for t in read(msa)['targets'].values()))
  if not all(out['cycle_gates'].values()):out['status']='PARTIAL_OR_FAILED_CYCLE4_ACCEPTANCE'
  target=build/'shape-c4-engineering-report.json'
  if target.exists():raise FileExistsError(target)
  target.write_text(json.dumps(out,indent=2,allow_nan=False))
  print(json.dumps(dict(**evidence(target),status=out['status'],cycle_gates=out['cycle_gates'],
      ladder=[{key:r.get(key) for key in ('N','K','status','peak_rss_bytes','ne_vs_gpu16')} for r in ladder]),indent=2))
if __name__=='__main__':main()
