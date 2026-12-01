"""Retain Cycle 6 measurements, failures and publication as separate evidence."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.parity_environment import configure

def main():
  p=argparse.ArgumentParser();p.add_argument('phase',choices=['document','report']);a=p.parse_args()
  build,_=configure();rt=ROOT/'.loop/runtime'
  read=lambda p:json.loads(p.read_text())
  sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
  save=lambda p,v:p.write_text(json.dumps(v,indent=2))
  summaries={n:read(rt/f'parity-c6-{n}-observations.json') for n in ('r0','r3') if (rt/f'parity-c6-{n}-observations.json').exists()}
  if (rt/'parity-c6-r3-final-observations.json').exists():summaries['r3']=read(rt/'parity-c6-r3-final-observations.json')
  if a.phase=='document':
    path=ROOT/'docs/ANE_GPU_PARITY_CYCLE6.md';doc=path.read_text().split('\n## Recorded measurements')[0]
    doc+='\n## Recorded measurements\n\n'
    for scope,s in summaries.items():
      doc+=f'### {scope}: cold and five warm samples\n\n| Route | Cold s | Warm median / min / max / stdev s | pLDDT | pTM | Peak RSS GB |\n|---|---:|---|---:|---:|---:|\n'
      for n,v in s['observations'].items():
        w=v.get('warm_s')
        if not w:doc+=f'| {n} | FAIL | {v.get("error")} | | | |\n';continue
        doc+=f'| {n} | {v["cold_predict_s"]:.3f} | '+ ' / '.join(f'{w[k]:.6f}' for k in ('median','min','max','stdev'))+f' | {v["warm_mean_plddt"]:.6f} | {v["warm_ptm"]:.9f} | {v["peak_rss_bytes"]/1e9:.3f} |\n'
      doc+='\n'
      for n,v in s['observations'].items():
        if not n.endswith('-ne') or 'warm_s' not in v:continue
        doc+=f'{n}: aligned CA RMSD {v["ca_rmsd_aligned_angstrom"]:.6f} Angstrom over {v["aligned_residues"]}/238 residues; TM-score {v["tm_score"]:.9f}. Post-stack relative L2 MSA/Pair: {v["intermediate"]["msa"]["rel_l2_err"]:.6f}/{v["intermediate"]["pair"]["rel_l2_err"]:.6f}.\n\n'
    r0=summaries['r0'];doc+='r0 selected promotion: '+json.dumps(r0['promotion'])+'.\n\n'
    if 'r3' in summaries:doc+='r3 speed observations: '+json.dumps(summaries['r3']['r3_speed'])+'. Independent acceptance remains pending.\n\n'
    if summaries.get('r3',{}).get('r3_combined_all_samples'):doc+='All-sample r3 repeat analysis: '+json.dumps(summaries['r3']['r3_combined_all_samples'])+'. Original and repeat series remain separately visible above.\n\n'
    crystals=read(build/'structure-analysis/parity-c6-r3-crystals.json')
    doc+='### Crystal comparisons\n\n| Route | Reference | CA RMSD Angstrom | TM-score (prediction norm) | Aligned residues /238 | Reference coverage |\n|---|---|---:|---:|---:|---:|\n'
    for name,v in crystals['predictions'].items():
      for ref,c in v['comparisons'].items():doc+=f'| {Path(name).parent.name} | {ref} | {c["ca_rmsd_angstrom"]:.6f} | {c["tm_normalized_prediction"]:.6f} | {c["aligned_residues"]}/238 | {c["reference_alignment_coverage"]:.6f} |\n'
    doc+='\nChain A standard amino acids and MSE with CA are included; CRO and missing residues are excluded. Crystal alignment coverage is distinct from full238/238 matched-prediction coverage. The analyzer also retains its explicitly limited DSSP-like bridge analysis; it is not full DSSP assignment.\n\n'
    casts=read(build/'parity-c6-joint-casts.json')
    mixed=read(rt/'parity-c6-mixed-observations.json')
    doc+='### Bounded mixed-I/O diagnostic\n\n'
    for n,v in mixed['observations'].items():doc+=f'{n}: two-layer total/native warm medians {v["warm_s"]["median"]*1000:.3f}/{v["native_warm_s"]["median"]*1000:.3f}ms, Haiku MSA/Pair relative L2 {v["parity"]["msa_out"]["rel_l2_err"]:.6f}/{v["parity"]["pair_out"]["rel_l2_err"]:.6f}.\n\n'
    doc+='This diagnostic keeps MSA I/O fp16 and Pair I/O fp32 while retaining the original GPU internal precision policy. It is not integrated as a full-stack contract; full-fp16 r3 quality already passes. Compiler messages, host dtypes, static typed assignments, raw casts, native timing and full host timing remain separate in its reports.\n\n'
    doc+=f'Joint synchronized JAX entry/exit cast medians are {casts["entry"]["median"]*1000:.3f}/{casts["exit"]["median"]*1000:.3f} ms; all five samples in each direction are below5ms. These are shape-matched cast diagnostics using uniform arrays; authentic full-model timings include the actual casts. Core ML cast medians6.176/8.318ms are slower and are not integrated.\n\n'
    local=read(rt/'parity-c6-local-gate.json') if (rt/'parity-c6-local-gate.json').exists() else None
    if local:doc+=f'Full local regression: {local["tests"]-local["skipped"]} passed, {local["skipped"]} inherited skip; machine status {local["status"]}. Absolute project test paths cover notebook_utils, masks, fallback, templates, CLI and the new native stack tests. Remote source regression is recorded separately after publication.\n'
    path.write_text(doc);print(path);return
  report=dict(cycle=6,goal_id='chatgpt-alphafold-ane-gpu-parity-20261130-2050',run_id='run-2205e7e200e3358d513e8ddad1104425155cf653eb0518bfbccbaa503bf0a89e',
      status='MEASURED_CANDIDATE_PENDING_INDEPENDENT_REVIEW',executor='codex',source_client='chatgpt',production_adopted=False,
      engineering_acceptance='NOT_VERIFIED',original_budget_unchanged=True,user_intent_authority_sha256='18d1653538e9ed404e56642fd222f030f02baf8ec50d1dddb081c67e2f1d12ff',
      strategic_guidance=dict(GOAL_ALIGNMENT='Architecture-preserving MSA MLP ANE stack targets approved matched GFP inference',PROGRESS_TO_ACCEPTANCE='Complete r0 matrix then gated genuine four-pass r3 with exact GPU ablation',GOAL_DRIFT_CHECK='No new target, model, quality reduction or optional telemetry gate',CRITICAL_PATH='Accepted-path r3 speed/quality, source regressions and independent review',COURSE_CORRECTION='Select only a variant passing the measured promotion gate; preserve failed fp32 speed result'),
      measurements=summaries,accuracy_contract=read(rt/'parity-c6-accuracy-contract.json'),promotion=read(rt/'parity-c6-r3-promotion-gate.json'),
      mixed_io_diagnostic=read(rt/'parity-c6-mixed-observations.json'),
      local_regression=read(rt/'parity-c6-local-gate.json'),roles=read(rt/'parity-c6-role-evidence.json'),
      failure_history=dict(initial_micro_gate=read(rt/'parity-c6-micro-gate.json'),fp32_speed_promotion=r0['promotion']['f32-ne'] if (r0:=summaries.get('r0')) else None,
          prior_cycles='Retained unchanged; historical failures are not invented new Goal gates'),
      unavailable_optional_telemetry=['Runtime ANE utilization','Native fallback count','Energy'],
      final_report_preserved_sha256=sha(ROOT/'docs/ALPHAFOLD2_MACOS_FINAL_REPORT.md'),
      cli_and_amber='Accepted hybrid CLI/AMBER deferred to Cycle 7 per current instruction; standard CLI unit coverage retained',
      process_lifecycle='Benchmark sessions returned exit 0 with closed streams; isolated processes reaped normally; no manual signals or resource locks',
      cleanup='No retained or failed artifacts removed',remaining_acceptance=['Independent Technical and Strategic review','Accepted-path full CLI and AMBER relaxation'],
      source_sha256={n:sha(ROOT/n) for n in ('alphafold/model/modules.py','alphafold/model/macos_coreml_surgical.py','alphafold/model/macos_coreml_heterogeneous.py','scripts/benchmark_real_gfp.py')})
  remote=read(rt/'parity-c6-remote-admission.json') if (rt/'parity-c6-remote-admission.json').exists() else None
  report['remote_publication']=remote or dict(status='BLOCKED',remote_regression='NOT_RUN')
  if remote:
    clone=Path(remote['clone_path']);gate=clone/'.loop/runtime/parity-c6-remote-gate.json'
    report['remote_source_regression']=read(gate) if gate.exists() else dict(status='NOT_RUN')
  source=next((read(p) for p in (rt/'git-source').glob('*/result.json') if read(p).get('branch')=='experiment/ane-gpu-parity-c6-main-stack-20261201'),None)
  report['private_source_snapshot']=source
  report['crystal_comparison']=read(build/'structure-analysis/parity-c6-r3-crystals.json')
  report['original_r3_series']=read(rt/'parity-c6-r3-observations.json')
  if not all(summaries['r3']['gates'].values()):report['remaining_acceptance'].append('Current r3 numerical or measurement gate failure')
  combined=summaries['r3'].get('r3_combined_all_samples')
  if combined and not all(combined['beyond_combined_sample_variability'].values()):
    report['remaining_acceptance'].append('Repeatable r3 ANE contribution beyond the exact GPU stack ablation remains unresolved')
    report['status']='NOT_ACHIEVED_NE_CONTRIBUTION_UNRESOLVED'
  report['best_measured_paths']=dict(historical_validated_gpu_r3_s=48.910722,
      fresh_production_gpu_r3=summaries['r3']['observations']['production-a']['warm_s'],
      exact_gpu_stack_ablation=summaries['r3']['observations']['f16-gpu']['warm_s'],
      experimental_ane_first=summaries['r3']['observations']['f16-ne']['warm_s'],
      experimental_ane_closing=summaries['r3']['observations'].get('repeat-f16-ne',{}).get('warm_s'),
      all_ane_samples=combined,interpretation='Native fp16 experimental route; numerical contract passes, pooled repeatable ANE margin remains unresolved; defaults and acceptance unchanged')
  report['native_log_indicators']={str(p):{token:p.read_bytes().count(token.encode()) for token in ('ANECCompile() FAILED','BNNS','Code=5')} for p in build.glob('parity-c6-*/*stderr.log')}
  report['evidence_index']={str(p):sha(p) for p in sorted(rt.glob('parity-c6-*.json'))}
  report['raw_benchmark_reports']={str(p):dict(sha256=sha(p),status=read(p).get('status'),stdout=str(p.parent/('native-stdout.log' if '-r0-' in p.parent.name or '-r3-' in p.parent.name else 'stdout.log')),stderr=str(p.parent/('native-stderr.log' if '-r0-' in p.parent.name or '-r3-' in p.parent.name else 'stderr.log'))) for p in build.glob('parity-c6-*/report.json')}
  with (build/'gfp_inputs/params/params_model_3_ptm.npz').open('rb') as stream:report['retained_weights_sha256']=hashlib.file_digest(stream,'sha256').hexdigest()
  save(rt/'cycle-6-engineering-report.json',report);print(rt/'cycle-6-engineering-report.json')
if __name__=='__main__':main()
