"""Cycle 3 provenance, CLI comparisons, and source-only closeout evidence.

No inference or baseline generation occurs here. Earlier failed experiments are
retained separately and never promoted into prerequisites for the accepted route.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.parity_environment import configure, PRIOR_BUILD
from scripts.prepare_native_main import ARCHIVE,digest

RT=ROOT/'.loop/runtime'
BRANCH='experiment/ane-further-c3-cli-closeout-20261201'
LABEL='further-c3-cli-final'
def read(p): return json.loads(Path(p).read_text())
def passed(r): return r.get('status')=='PASS' and bool(r.get('gates')) and all(v is True for v in r['gates'].values())
def save(name,gates,**kw):
  p=RT/name
  if p.exists(): raise FileExistsError(p)
  r=dict(status='PASS' if all(gates.values()) else 'FAIL',gates=gates,
      engineering_acceptance='NOT_ESTABLISHED',**kw)
  p.write_text(json.dumps(r,indent=2));print(p)
  print(json.dumps(dict(status=r['status'],gates=gates),indent=2))
  return r
def storage(build): return {p:shutil.disk_usage(p)._asdict() for p in ('/',str(build))}

def repair(build):
  table=ROOT/'alphafold/common/stereo_chemical_props.txt'
  # Resolve the prior checkout directly from its authenticated retained build.
  old=next(p/'alphafold/common/stereo_chemical_props.txt' for p in ARCHIVE.parents
      if (p/'alphafold/common/stereo_chemical_props.txt').is_file())
  expected='24510899eeb49167cffedec8fa45363a4d08279c0c637a403b452f7d0ac09451'
  if digest(old)!=expected:raise ValueError('Retained chemical table identity mismatch')
  if not table.exists():shutil.copyfile(old,table)
  failed=build/'further-c3-cli/report.json';partial=read(failed)
  g=dict(chemical_table_exact=digest(table)==expected,rank1_native_prediction_completed=
      partial.get('surgical_main_stack',{}).get('executed_layers')==192 and
      partial.get('surgical_main_stack',{}).get('native_loop') is True,
      no_native_fallbacks=partial.get('surgical_main_stack',{}).get('fallbacks')==[],
      compiler_clean=partial['native_ane_compile_failed_occurrences']==0,
      fresh_repaired_label=not (build/LABEL).exists())
  return passed(save('further-c3-repair-gate.json',g,chemical_table_sha256=expected,
      chemical_table_provenance='Retained community fallback, same bytes as archived accepted CLI; original pinned upstream equivalence remains unverified',
      retained_failure=dict(path=str(failed),sha256=digest(failed),state='FAIL',error=partial['error']),
      retained_prediction_sha256=digest(build/'further-c3-cli/gfp/result_model_3_ptm_pred_0.pkl'),
      reason='Entry point has no resume implementation; clean repaired candidate end-to-end retry required. Completed failed-run prediction is reused as a determinism control, not overall acceptance. No archived baseline rerun.'))

def pathfix(build):
  failed=build/'further-c3-cli-repaired/report.json';r=read(failed)
  tests=read(RT/'further-c3-path-fix-stable-gate.json')
  return passed(save('further-c3-path-fix-admission.json',dict(
      fresh_source_regression=passed(tests),
      tested_model_source_unchanged=all(digest(ROOT/n)==h for n,h in
          read(RT/'further-c3-path-fix-stable-execution.json')['source_sha256'].items()
          if n.startswith('alphafold/') or n=='run_alphafold.py'),
      observed_failure_identified='not loaded or compiled' in r['runtime']['compile_stats']['experimental_main_stack_error'],
      failed_report_retained=r['status']=='FAIL',
      chemical_table_exact=digest(ROOT/'alphafold/common/stereo_chemical_props.txt')=='24510899eeb49167cffedec8fa45363a4d08279c0c637a403b452f7d0ac09451',
      fresh_candidate_label=not (build/LABEL).exists()),
      original_failure=dict(path=str(failed),sha256=digest(failed),state='FAIL'),
      source_sha256={n:digest(ROOT/n) for n in ('alphafold/model/macos_coreml_stack_builder.py',
          'alphafold/model/macos_coreml_native_stack_test.py')},
      reason='Optional diagnostic now handles skip_model_load graphs; regression reproduces exception without disabling native wiring'))

def prepare(build):
  from alphafold.model.macos_coreml_stack_builder import NATIVE_MAIN_BRIDGE_SHA256,FP16_BRIDGE_SHA256
  controls=ARCHIVE/'parity-c7-cli-gpu'
  gate=read(controls/'report.json')
  g=dict(archived_gpu_cli_completed=passed(gate),
      rank1_binary_exact=digest(build/'native-main/site/coremltools/libcoremlpython.so')==NATIVE_MAIN_BRIDGE_SHA256,
      cycle7_bridge_exact=digest(ARCHIVE/'parity-c5-fp16-bridge/site/coremltools/libcoremlpython.so')==FP16_BRIDGE_SHA256,
      msa_exact=digest(build/'gfp_inputs/uniref.a3m')=='880127b1a72e0b1752a0f5b89da7e3106301870e9bdde397eca3a8c57af8de94',
      weights_exact=digest(build/'gfp_inputs/params/params_model_3_ptm.npz')=='b53a724294cdd46a45d530b306bced8e429ffee74a4f9a2a897551b30966c415',
      targeted_regression=passed(read(RT/'further-c3-targeted-gate.json')),
      retained_r3_candidate_gates=passed(read(RT/'further-c2-r3-observations.json')),
      fresh_candidate_output=not (build/LABEL).exists())
  expected={'unrelaxed':'0bd149e2f8a53cd1cb194a04afa3227e2fc5df1a35f14daa8648acaeab653a88',
            'relaxed':'1c2b0dca5c92aa88cc044c327f1f34933da176e363640a9bcba08ce7a07fed7c'}
  evidence={str(controls/'report.json'):digest(controls/'report.json')}
  for state,h in expected.items():
    p=controls/'gfp'/f'{state}_model_3_ptm_pred_0.pdb'
    evidence[str(p)]=digest(p);g[state+'_control_exact']=digest(p)==h
  refs=PRIOR_BUILD/'structure-analysis'
  reference_gate=read(refs/'input-gate.json')
  g['authenticated_crystal_input_gate']=passed(reference_gate)
  work=build/'structure-analysis';work.mkdir(exist_ok=True)
  for pdb in ('1EMA','1GFL','1W7S'):
    p=refs/(pdb+'.pdb')
    record=next(v for v in reference_gate['sources'] if Path(v['path']).name==p.name)
    g[pdb+'_authenticated']=digest(p)==record['sha256']
    if g[pdb+'_authenticated']:
      if not (work/p.name).exists():shutil.copyfile(p,work/p.name)
      g[pdb+'_local_exact']=digest(work/p.name)==record['sha256']
    evidence[str(p)]=digest(p)
  evidence.update({str(p):digest(p) for p in (build/'native-main/site/coremltools/libcoremlpython.so',
      build/'gfp_inputs/uniref.a3m',build/'gfp_inputs/params/params_model_3_ptm.npz')})
  r=save('further-c3-cli-admission.json',g,evidence_sha256=evidence,storage=storage(build),
      scope='New on-demand Rank 1 CLI only; archived GPU controls read-only, no baseline rerun',
      retained_extra_promotion_failure_path=str(RT/'further-c2-extra-decision-gate.json'),
      retained_extra_promotion_failure_sha256=digest(RT/'further-c2-extra-decision-gate.json'))
  return passed(r)

def compare(build):
  import numpy as np
  from alphafold.common import protein
  from scripts.prepare_gfp_inputs import GFP
  sys.path.insert(0,str(PRIOR_BUILD/'structure-analysis/python'))
  from tmtools import tm_align
  candidate=build/LABEL;controls=ARCHIVE/'parity-c7-cli-gpu'
  cr,gr=read(candidate/'report.json'),read(controls/'report.json')
  admission=read(RT/'further-c3-cli-admission.json')
  g=dict(candidate_cli_gates=passed(cr),archived_control_gates=passed(gr),
      retained_evidence_unchanged=all(digest(p)==h for p,h in admission['evidence_sha256'].items()))
  original=build/'further-c3-cli/gfp/unrelaxed_model_3_ptm_pred_0.pdb'
  g['partial_prediction_reused_as_exact_control']=digest(original)==digest(candidate/'gfp/unrelaxed_model_3_ptm_pred_0.pdb')
  comparisons={}
  for state in ('unrelaxed','relaxed'):
    paths=[p/'gfp'/f'{state}_model_3_ptm_pred_0.pdb' for p in (candidate,controls)]
    proteins=[protein.from_pdb_string(p.read_text()) for p in paths]
    if any(p.atom_mask.shape[0]!=238 for p in proteins):raise ValueError('Incomplete structure')
    mask=proteins[0].atom_mask[:,1]*proteins[1].atom_mask[:,1]>0
    seq=''.join(c for c,k in zip(GFP,mask) if k)
    al=tm_align(*[np.asarray(p.atom_positions[mask,1],np.float64) for p in proteins],seq,seq)
    comparisons[state]=dict(ca_rmsd_angstrom=float(al.rmsd),ca_coverage=int(mask.sum()),
        tm_score=float(al.tm_norm_chain1),sha256={str(p):digest(p) for p in paths})
    g[state+'_accuracy']=int(mask.sum())==238 and float(al.rmsd)<=.03511813
    # Confidence uses the exact per-residue pLDDT carried by each structure;
    # unrounded model confidence and pTM are checked separately below.
    delta=abs(float(np.mean(proteins[0].b_factors[:,1]))-float(np.mean(proteins[1].b_factors[:,1])))
    comparisons[state]['pdb_mean_plddt_delta']=delta
    g[state+'_plddt']=delta<=.1
  delta=abs(cr['mean_plddt']-gr['mean_plddt']);ptm=abs(cr['ptm']-gr['ptm'])
  g.update(mean_plddt_delta=delta<=.1,ptm_delta=ptm<=.001)
  crystals=read(build/'structure-analysis/further-c3-crystals.json')
  g['both_structures_all_crystals']=len(crystals['predictions'])==2 and all(
      set(p['comparisons'])=={'1EMA','1GFL','1W7S'} and all(
          np.isfinite(v['ca_rmsd_angstrom']) and v['aligned_residues']>0 and v['reference_alignment_coverage']>0
          for v in p['comparisons'].values()) for p in crystals['predictions'].values())
  g['crystal_hashes_exact']=all(digest(build/'structure-analysis'/(p+'.pdb'))==v['sha256']
      for p,v in crystals['references'].items())
  return passed(save('further-c3-cli-comparison.json',g,comparisons=comparisons,
      mean_plddt_delta=delta,ptm_delta=ptm,crystals=crystals,
      candidate_report_sha256=digest(candidate/'report.json'),archived_report_sha256=digest(controls/'report.json')))

def document(build):
  comparison=read(RT/'further-c3-cli-comparison.json');cli=read(build/LABEL/'report.json')
  c2=read(RT/'cycle-2-engineering-report.json');c1=read(RT/'cycle-1-engineering-report.json')
  text='''# GFP Rank 1 native Main closeout

The Rank 1 two-slot IOSurface candidate completes Main with folded MSA LayerNorm,
shared runtime weights, public Core ML optimization hints and GPU low precision
accumulation disabled. Extra MSA offload is NO-GO and is not integrated; no
GPU/host-only Extra rewrite is pursued. All flags remain default OFF, the stock
FP32 path remains available, and native errors replay from untouched full inputs.

## Performance and attribution

Retained Cycle 2 ABBA r3 warm pooled untrimmed medians: 43.050965 s NE versus
archived accepted ANE 46.467757 s, a reduction of 3.416792 s (7.353%). This
comparison is NONCONTEMPORANEOUS. No archived baseline was rerun in Cycle 3.
Matched contemporaneous GPU ablation: 46.759577 s, giving 3.708612 s observed
advantage. Native Main medians: 27.779138 s NE / 30.748290 s GPU, reduction
2.969152 s. MSA stage: 2.575720 s / 5.423687 s, reduction 2.847968 s.
Non-Main residual medians: 15.575448 s / 16.133576 s, so the entire full-model
difference cannot be attributed to ANE. Ten warm observations per route are
nested in two blocks, with NE block drift 1.059957 s and GPU drift 1.431320 s;
all samples, cold runs and block variability remain in Cycle 2 artifacts.
Runtime ANE utilization, internal native fallback and energy remain UNMEASURED.
Static MLComputePlan assignment is not measured hardware utilization.

## Retained failures and Extra NO-GO

Cycle 1's first per-layer output-backing implementation was numerically valid
but regressed badly at r0 (18.600204 s NE median). The verified two-slot repair
reduced the allocation footprint; cache/traffic causality remains unmeasured.
Cycle 2's first Extra attempt failed on locked IOSurface byte access; the error
and repaired component observations remain. Serial Extra NE lost to serial GPU;
overlap did not offer a sufficiently useful gain. The failed Extra promotion
gate remains FAIL and never authorizes integration. Serial Extra NE lost to
serial GPU; NE overlap was faster but projected only 0.267 s versus split GPU
or 0.498 s versus fused GPU over 16 blocks, below observed r3 block variability.
Historical failures were
not overwritten and are not reclassified as success by this closeout.
The Cycle 1 folded-weight shape failures and rejected folded-2D route also
remain in the Cycle 1 rejected_candidates records, with exact hashes.

Cycle 3's initial native prediction completed, but AMBER stopped because the
checkout lacked stereo_chemical_props.txt. The original report remains FAIL.
The exact retained accepted-CLI table was restored (SHA256
24510899eeb49167cffedec8fa45363a4d08279c0c637a403b452f7d0ac09451).
This is the retained community fallback; equivalence to original pinned upstream
bytes remains unverified. The entry point has no resume support, so a clean
candidate end-to-end retry follows this prerequisite repair. The completed
initial prediction is reused as an exact structure determinism control.
The second attempt completed CPU AMBER but failed native integration gates:
an optional logging query requested an implicit compiled path on a graph created
with skip_model_load=True, causing preparation fallback. Its FAIL report is
retained separately. The query is now nonblocking and a targeted regression
reproduces this exception. Only the final fresh candidate with every native
gate satisfied is acceptance evidence.

## Actual CLI, CPU AMBER and crystals

'''
  text+=f"Candidate CLI status: {cli['status']}; elapsed {cli['full_cli_s']:.6f} s (includes preparation and CPU relaxation; not a warm benchmark). Peak RSS {cli['peak_rss_bytes']/1024**3:.3f} GiB. Thermal states {cli['thermal_state_start']} / {cli['thermal_state_end']}.\n\n"
  text+='Actual entrypoint argv (the harness selects and verifies the bridge before Core ML imports):\n\n```json\n'+json.dumps(cli['argv'],indent=2)+'\n```\n\nDirect CLI selection additionally uses `--coreml_experimental_fp16_bridge=true` before imports; `--coreml_experimental_native_main=true` selects the Rank 1 bridge rather than Cycle 7.\n\n'
  text+='AMBER: '+json.dumps(cli['amber_debug'])+'; CPU: '+str(cli['amber_use_gpu'] is False)+'; violations '+json.dumps(cli['relax_metrics'])+'.\n\n'
  text+='Fixed Cycle 6 contract: 238/238 CA, aligned CA RMSD <=0.03511813 Angstrom, mean pLDDT delta <=0.1, pTM delta <=0.001 for unrelaxed and relaxed outputs against hash-verified archived production GPU CLI controls.\n\n'
  text+='```json\n'+json.dumps(comparison,indent=2)+'\n```\n\n'
  text+='## On-demand preparation, storage and identity\n\n'
  text+='No prebuilt probe report is a CLI input. All three models are converted and compiled from current runtime weights under runtime.work_dir. Model paths below are actual Core ML compiler return paths; any additional Apple-managed cache writes are not exhaustively observable or redirected by task scratch variables.\n\n'
  text+='```json\n'+json.dumps(cli['runtime']['compile_stats']['experimental_main_stack'],indent=2)+'\n```\n\n'
  text+='For the native route, the per-stage Python model_loading_s fields are no-op Python overhead; actual loading of all three models plus native weight prewrapping is measured once in native_load_and_weight_prewrap_s. No claim of per-stage native load timing is made.\n\nActual Apple-managed compiled paths observed for base-runtime models (internal Core ML writes are not redirected by the task scratch variables):\n\n```json\n'+json.dumps({n:p.get('compiled_path') for n,p in cli['runtime']['compute_plans'].items()},indent=2)+'\n```\n\n'
  text+='Storage and authenticated input/binary provenance:\n\n```json\n'+json.dumps(dict(storage_before=cli['storage_before'],storage_after=cli['storage_after'],
      provenance=read(RT/'further-c3-cli-admission.json')['evidence_sha256']),indent=2)+'\n```\n\n'
  text+='Accepted checkpoint f0a6be9a9362662746baf87bbe614241fb17f90c remains untouched. Cycle 1 source '+c1['source_commit']+'; Cycle 2 source '+c2['source_commit']+'. New source identity, exact remote SHA readback and fresh clone regression are recorded in the final Cycle 3 engineering report and scoped Git receipts. Publication is source-only to a new private experiment branch, with no main merge or accepted branch overwrite. Independent engineering acceptance remains pending.\n'
  local=read(RT/'further-c3-local-gate.json')
  text+='\nFull local regression: '+json.dumps(local)+'. Full remote-source regression follows the exact private publication; see final report for actual outcome.\n'
  (ROOT/'docs/ANE_FURTHER_FINAL.md').write_text(text)

def source(build):
  gates={n:passed(read(RT/n)) for n in ('further-c3-cli-comparison.json','further-c3-local-gate.json')}
  r=save('further-c3-publication-gate.json',gates,scope='Source-only publication prerequisites; remote regression remains not run')
  if not passed(r):return False
  prior=read(RT/'further-c2-source-request.json')
  files=set(prior['files'])|{'alphafold/model/macos_coreml_stack_builder.py','alphafold/model/macos_coreml_stack_builder_test.py',
      'alphafold/model/macos_coreml.py','alphafold/model/model.py','run_alphafold.py','scripts/validate_gfp_cli.py',
      'scripts/closeout_native_main.py','docs/ANE_FURTHER_FINAL.md'}
  (RT/'further-c3-source-request.json').write_text(json.dumps(dict(version=1,branch=BRANCH,
      message='Integrate opt-in on-demand Rank 1 native Main and validate GFP CLI CPU relaxation',
      files={n:digest(ROOT/n) for n in sorted(files)}),indent=2))
  return True

def receipt(kind):return next(read(p) for p in (RT/kind).glob('*/result.json') if read(p).get('branch')==BRANCH)
def push(build):
  r=receipt('git-source')
  if not all(digest(ROOT/n)==h for n,h in r['selected_files'].items()):raise ValueError('Source changed')
  (RT/'further-c3-push-request.json').write_text(json.dumps(dict(version=1,branch=BRANCH,
      expected_commit_sha=r['commit_sha'],verify_fresh_clone=True),indent=2));print(r['commit_sha']);return True

def remote(build):
  r=receipt('git-push');s=receipt('git-source');fresh=r.get('remote_fresh_clone',{})
  if r['state']!='PUSHED_VERIFIED' or fresh.get('state')!='REMOTE_FRESH_CLONE_VERIFIED':
    raise RuntimeError('Remote fresh-source regression BLOCKED/NOT_RUN')
  clone=Path(fresh['clone_path'])
  g=dict(private_repository=r['repository']=='Ashtabula/alphafold_p',
      exact_sha=r['remote_readback_sha']==fresh['head_sha']==s['commit_sha'],
      based_on_accepted=s['parent_sha']=='f0a6be9a9362662746baf87bbe614241fb17f90c',
      source_exact=all(digest(clone/n)==h for n,h in s['selected_files'].items()))
  table='alphafold/common/stereo_chemical_props.txt'
  known=digest(ROOT/table)
  if all(g.values()) and not (clone/table).exists():shutil.copyfile(ROOT/table,clone/table)
  g['chemical_table_exact']=digest(clone/table)==known
  return passed(save('further-c3-remote-admission.json',g,clone_path=str(clone),
      chemical_table_sha256=known,receipt=r))

def report(build):
  s=receipt('git-source');p=receipt('git-push');clone=Path(p['remote_fresh_clone']['clone_path'])
  reports={n:read(RT/n) for n in ('further-c3-cli-admission.json','further-c3-targeted-gate.json',
      'further-c3-cli-comparison.json','further-c3-local-gate.json','further-c3-publication-gate.json','further-c3-remote-admission.json',
      'further-c3-path-fix-admission.json')}
  remote_gate=read(clone/'.loop/runtime/further-c3-remote-gate.json')
  g={n:passed(r) for n,r in reports.items()};g['remote_full_regression']=passed(remote_gate)
  g['source_unchanged']=all(digest(ROOT/n)==h for n,h in s['selected_files'].items())
  g['bridge_unchanged']=digest(build/'native-main/site/coremltools/libcoremlpython.so')=='e52538f002edef53ac70515d3634065de848c73fe2991cb2d3a001cb6f73701b'
  cli=read(build/LABEL/'report.json')
  result=save('cycle-3-engineering-report.json',g,role='ENGINEERING_RUNNER',cycle=3,
      state='CYCLE_COMPLETED_REVIEW_REQUIRED',recommendation='Final Rank 1 closeout; stop optimization subject to independent review',
      goal_id='chatgpt-alphafold-ane-further-20261201-0630',
      run_id='run-6394307f260f94a71daae28dddcb1884f8abc875bd1163f894e329f79b0eb55d',
      strategic_guidance=dict(GOAL_ALIGNMENT='Final GFP Rank 1 closeout; Extra closed NO-GO; no baseline reruns',
          PROGRESS_TO_ACCEPTANCE='Actual on-demand CLI, CPU AMBER, fixed accuracy, crystals, full local and remote regression',
          GOAL_DRIFT_CHECK='No new optimization route, larger target or unchanged baseline',
          CRITICAL_PATH='Independent Technical and Strategic acceptance',COURSE_CORRECTION='Stop after supported final candidate validation'),
      source_commit=s['commit_sha'],branch=BRANCH,parent_sha=s['parent_sha'],source_snapshot=s,
      private_remote=p,remote_regression=remote_gate,cli=cli,report_gates=reports,
      retained_failure_history=dict(cycle1=read(RT/'cycle-1-engineering-report.json')['rejected_candidates'],
          extra_decision=read(RT/'further-c2-extra-decision-gate.json')),
      blocked_not_run=[],remaining_acceptance='INDEPENDENT_TECHNICAL_AND_STRATEGIC_REVIEW',extra='CLOSED_NO_GO_NOT_INTEGRATED',
      performance=dict(candidate_s=43.0509653959889,archived_ane_s=46.467757,incremental_s=3.4167916040111024,
          percent=7.353037513756265,comparison='NONCONTEMPORANEOUS',matched_gpu_s=46.75957706247573),
      source_sha256=s['selected_files'],storage=storage(build),timestamp=time.time(),
      cli_artifact_sha256={str(f):digest(f) for f in sorted((build/LABEL).rglob('*')) if f.is_file()},
      compiled_artifact_sha256={str(f):digest(f) for f in sorted(Path(cli['runtime']['compile_stats']['experimental_main_stack']['work_dir']).rglob('*')) if f.is_file()},
      cycle3_failed_cli=dict(path=str(build/'further-c3-cli/report.json'),
          sha256=digest(build/'further-c3-cli/report.json'),state='FAIL',
          repair_gate=read(RT/'further-c3-repair-gate.json')),
      cycle3_failed_native_retry=dict(path=str(build/'further-c3-cli-repaired/report.json'),
          sha256=digest(build/'further-c3-cli-repaired/report.json'),state='FAIL'),
      cycle3_failed_source_stability_check=read(RT/'further-c3-path-fix-gate.json'),
      machine_receipts={str(f):read(f) for f in sorted((RT/'gate-evidence/917b612e7d61758f/3').glob('check-*.json'))})
  return passed(result)

if __name__=='__main__':
  p=argparse.ArgumentParser();p.add_argument('phase',choices=('prepare','repair','pathfix','compare','document','source','push','remote','report'))
  a=p.parse_args();build,_=configure()
  result=globals()[a.phase](build)
  raise SystemExit(0 if result is None or result else 1)
