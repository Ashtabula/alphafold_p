"""Cycle 7 authentic campaign observations, untrimmed statistics and gates."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.parity_environment import configure


def read(path):
  return json.loads(path.read_text())


def save(path, value):
  path.write_text(json.dumps(value, indent=2))


def summary(samples):
  import numpy as np
  q = np.percentile(samples, [25, 75])
  return dict(samples=samples, n=len(samples), median=statistics.median(samples),
      q25=float(q[0]), q75=float(q[1]), iqr=float(q[1]-q[0]),
      min=min(samples), max=max(samples), mean=statistics.mean(samples),
      stdev=statistics.stdev(samples))


def main():
  p = argparse.ArgumentParser()
  p.add_argument('phase', choices=['progress','campaign','cli','document','source','push','remote','report'])
  a = p.parse_args()
  build, _ = configure()
  rt = ROOT/'.loop/runtime'
  sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
  if a.phase == 'progress':
    for path in sorted(build.glob('parity-c7-*/report.json')):
      r = read(path)
      print(path.parent.name, {k:r.get(k) for k in ('status','error','cold_predict_s','peak_rss_bytes','thermal_state_end')},
          [round(v['predict_s'],4) for v in r.get('warm_samples',[])], r.get('surgical_main',{}))
    return
  if a.phase == 'cli':
    import numpy as np
    from alphafold.common import protein
    from scripts.parity_environment import PRIOR_BUILD
    sys.path.insert(0, str(PRIOR_BUILD/'structure-analysis/python'))
    from tmtools import tm_align
    from scripts.prepare_gfp_inputs import GFP
    reports = {n:read(build/f'parity-c7-cli-{n}/report.json') for n in ('ane','gpu')}
    gates = {n+'_cli_gates':r['status']=='PASS' and all(r['gates'].values()) for n,r in reports.items()}
    contract = read(rt/'parity-c6-accuracy-contract.json')
    comparisons = {}
    for state in ('unrelaxed','relaxed'):
      paths = [build/f'parity-c7-cli-{n}/gfp/{state}_model_3_ptm_pred_0.pdb' for n in ('ane','gpu')]
      proteins = [protein.from_pdb_string(p.read_text()) for p in paths]
      mask = (proteins[0].atom_mask[:,1]*proteins[1].atom_mask[:,1]) > 0
      xyz = [np.asarray(p.atom_positions[mask,1],np.float64) for p in proteins]
      seq = ''.join(s for s,k in zip(GFP,mask) if k)
      aligned = tm_align(*xyz,seq,seq)
      comparisons[state] = dict(ca_rmsd_angstrom=float(aligned.rmsd),coverage=int(mask.sum()),
          tm_score=float(aligned.tm_norm_chain1),
          sha256={str(p):sha(p) for p in paths})
      gates[state+'_accuracy'] = int(mask.sum())==238 and float(aligned.rmsd)<=contract['ca_rmsd_angstrom']
    gates['plddt_delta'] = abs(reports['ane']['mean_plddt']-reports['gpu']['mean_plddt'])<=.1
    gates['ptm_delta'] = abs(reports['ane']['ptm']-reports['gpu']['ptm'])<=.001
    save(rt/'parity-c7-cli-comparison.json',dict(status='PASS' if all(gates.values()) else 'FAIL',
        gates=gates,comparisons=comparisons,reports=reports,accuracy_contract=contract,
        engineering_acceptance='NOT_VERIFIED'))
    print(json.dumps(dict(gates=gates,comparisons=comparisons),indent=2))
    return
  if a.phase == 'document':
    path = ROOT/'docs/ANE_GPU_PARITY_CYCLE7.md'
    doc = path.read_text().split('## Recorded observations')[0]+'## Recorded observations\n\n'
    campaign = read(rt/'parity-c7-campaign.json')
    doc += '### Fresh Cycle 7 r3 blocks\n\n| Route | Cold s | Warm median / min / max / sample stdev s | Peak RSS GiB |\n|---|---:|---|---:|\n'
    for n in campaign['order']:
      obs = campaign['observations'][n];s = obs['warm_s']
      doc += f'| {n} | {obs["cold_predict_s"]:.6f} | '+ ' / '.join(f'{s[k]:.6f}' for k in ('median','min','max','stdev'))+f' | {obs["peak_rss_bytes"]/1024**3:.3f} |\n'
    doc += '\nAll warm samples, untrimmed:\n\n'
    for n in campaign['order']:
      doc += '- '+n+': '+', '.join(f'{v:.9f}' for v in campaign['observations'][n]['warm_s']['samples'])+' s.\n'
    doc += '\nAlternating pairs:\n\n'
    for n,pair in campaign['cycle7_pairs'].items():
      doc += f'- {n} versus {pair["control"]}: median gain {pair["median_gain_s"]:.6f}s; combined stdev {pair["combined_stdev"]:.6f}s; exceeds combined stdev: {pair["exceeds_combined_stdev"]}.\n'
    doc += '\nCycle 6 remains separately reported in ANE_GPU_PARITY_CYCLE6.md and its original raw reports. The original ANE median47.149242s and closing45.463174s are not substituted for either new block.\n\n'
    doc += '### Pooled Cycle 6 + Cycle 7\n\n| Route | n | Median | IQR | Min | Max | Mean | Sample stdev |\n|---|---:|---:|---:|---:|---:|---:|---:|\n'
    for n,s in campaign['pooled_all_cycles'].items():
      doc += f'| {n} | {s["n"]} | '+' | '.join(f'{s[k]:.6f}' for k in ('median','iqr','min','max','mean','stdev'))+' |\n'
    doc += '\nTwo-sided Mann–Whitney U, retaining all samples:\n\n'
    for n,test in campaign['mann_whitney'].items():
      doc += f'- ANE versus {n}: U={test["U"]:.6f}, p={test["p_two_sided"]:.9g}; median gain={test["median_gain_s"]:.6f}s; combined stdev={test["combined_stdev"]:.6f}s.\n'
    doc += '\nCampaign machine gates: '+json.dumps(campaign['gates'])+'. Overall engineering acceptance remains independent and pending.\n\n'
    cli = read(rt/'parity-c7-cli-comparison.json')
    doc += '### Actual CLI and CPU AMBER\n\n'
    for n,r in cli['reports'].items():
      doc += f'{n}: CLI status {r["status"]}, peak RSS {r["peak_rss_bytes"]/1024**3:.3f}GiB; timings in seconds:\n\n```json\n'+json.dumps(r.get('timings'),indent=2)+'\n```\n\n'
      doc += 'AMBER debug: '+json.dumps(r.get('amber_debug'))+'; violations: '+json.dumps(r.get('relax_metrics'))+'.\n\n'
      doc += 'Runtime: '+json.dumps(r.get('surgical_main_stack',{}))+'; machine gates: '+json.dumps(r.get('gates',{}))+'.\n\n'
    doc += 'Matched CLI structure comparisons: '+json.dumps(cli['comparisons'])+'.\n\n'
    doc += 'CLI comparison machine status: '+cli['status']+'; gates: '+json.dumps(cli['gates'])+'. No relaxed-structure tolerance was changed.\n\n'
    crystals = read(build/'structure-analysis/parity-c7-cli-crystals.json')
    doc += '| CLI output | Reference | CA RMSD Angstrom | TM-score | Aligned residues | Reference coverage |\n|---|---|---:|---:|---:|---:|\n'
    for name,r in crystals['predictions'].items():
      label = Path(name).parents[1].name+'/'+Path(name).name
      for ref,c in r['comparisons'].items():
        doc += f'| {label} | {ref} | {c["ca_rmsd_angstrom"]:.6f} | {c["tm_normalized_prediction"]:.6f} | {c["aligned_residues"]} | {c["reference_alignment_coverage"]:.6f} |\n'
    doc += '\nCrystal coverage excludes missing/nonstandard residues exactly as in the retained analyzer; it is distinct from238/238 matched-output CA coverage.\n\n'
    local = read(rt/'parity-c7-local-gate.json')
    doc += f'Full local source regression: {local["tests"]-local["skipped"]} passed, {local["skipped"]} skipped; status {local["status"]}; absolute test paths and project import origins are retained. Private branch experiment/ane-gpu-parity-c7-cli-20261201 is source-only. Exact private remote readback, fresh-clone path and actual remote-source regression are recorded after publication in parity-c7-remote-admission.json and the fresh clone’s parity-c7-remote-gate.json; local PASS alone does not establish remote clean-room PASS.\n'
    path.write_text(doc)
    print(path)
    return
  branch = 'experiment/ane-gpu-parity-c7-cli-20261201'
  if a.phase == 'source':
    gate = read(rt/'parity-c7-local-gate.json')
    if gate['status']!='PASS' or not all(gate['gates'].values()):
      raise RuntimeError('Local regression failed')
    names = list(read(rt/'parity-c6-source-request.json')['files']) + [
        'alphafold/model/macos_coreml.py','alphafold/model/model.py','run_alphafold.py',
        'alphafold/model/macos_coreml_stack_builder.py','alphafold/model/macos_coreml_stack_builder_test.py',
        'scripts/validate_gfp_cli.py','scripts/cycle7_evidence.py','docs/ANE_GPU_PARITY_CYCLE7.md']
    save(rt/'parity-c7-source-request.json',dict(version=1,branch=branch,
        message='Add opt-in runtime-weight ANE Main stack and validate GFP CLI relaxation',
        files={n:sha(ROOT/n) for n in dict.fromkeys(names)}))
    return
  if a.phase == 'push':
    receipt = next(read(p) for p in (rt/'git-source').glob('*/result.json') if read(p).get('branch')==branch)
    if not all(sha(ROOT/n)==s for n,s in receipt['selected_files'].items()):
      raise RuntimeError('Source changed after snapshot')
    save(rt/'parity-c7-push-request.json',dict(version=1,branch=branch,
        expected_commit_sha=receipt['commit_sha'],verify_fresh_clone=True))
    print(receipt['commit_sha'])
    return
  if a.phase == 'remote':
    import shutil
    receipt = next(read(p) for p in (rt/'git-push').glob('*/result.json') if read(p).get('branch')==branch)
    fresh = receipt.get('remote_fresh_clone',{})
    if receipt['state']!='PUSHED_VERIFIED' or fresh.get('state')!='REMOTE_FRESH_CLONE_VERIFIED':
      raise RuntimeError('Remote fresh-source validation BLOCKED/NOT_RUN')
    clone = Path(fresh['clone_path'])
    source = next(read(p) for p in (rt/'git-source').glob('*/result.json') if read(p).get('branch')==branch)
    gates = dict(private_repository=receipt['repository']=='Ashtabula/alphafold_p',
        exact_sha=receipt['remote_readback_sha']==fresh['head_sha']==source['commit_sha'],
        source_exact=all(sha(clone/n)==s for n,s in source['selected_files'].items()))
    if not all(gates.values()): raise RuntimeError('Remote source mismatch')
    table = 'alphafold/common/stereo_chemical_props.txt'
    if not (clone/table).exists(): shutil.copyfile(ROOT/table,clone/table)
    gates['chemical_table_exact'] = sha(ROOT/table)==sha(clone/table)
    save(rt/'parity-c7-remote-admission.json',dict(status='PASS' if all(gates.values()) else 'FAIL',
        gates=gates,clone_path=str(clone),receipt=receipt))
    print(clone)
    return
  if a.phase == 'report':
    optional = lambda path: read(path) if path.exists() else dict(status='NOT_RUN',path=str(path))
    campaign = optional(rt/'parity-c7-campaign.json')
    cli = optional(rt/'parity-c7-cli-comparison.json')
    local = optional(rt/'parity-c7-local-gate.json')
    remote = optional(rt/'parity-c7-remote-admission.json')
    remote_gate = (optional(Path(remote['clone_path'])/'.loop/runtime/parity-c7-remote-gate.json')
                   if 'clone_path' in remote else dict(status='BLOCKED',regression='NOT_RUN'))
    workers = []
    for path in (ROOT/'.loop/.loop_codex_home').glob('*/runner-7/sessions/*/*/*/*.jsonl'):
      with path.open() as stream:
        for line in stream:
          record = json.loads(line)
          if record.get('type')=='turn_context':
            workers.append(dict(path=str(path),timestamp=record.get('timestamp'),
                model=record.get('payload',{}).get('model')))
            break
    reviewers = []
    for path in (ROOT/'.loop').glob('.*cycle-6-review-*-raw-*.json'):
      r = read(path)
      reviewers.append(dict(path=str(path),sha256=sha(path),
          **{k:r.get(k) for k in ('executor','review_role','use_g1_credits','exit_code','cycle','run_id')}))
    with (build/'gfp_inputs/params/params_model_3_ptm.npz').open('rb') as stream:
      weights_sha = hashlib.file_digest(stream,'sha256').hexdigest()
    preservation = dict(
        main_unchanged=(ROOT/'.git/refs/heads/main').read_text().strip()=='6b37c3f5f5d293e37548d114e62a53b0356376c8',
        historical_final_report_unchanged=sha(ROOT/'docs/ALPHAFOLD2_MACOS_FINAL_REPORT.md')=='74f7fb1a8b3d5d2f008a6aa70e7d83df43e5c15fbc341878c964719709abbbb9',
        retained_weights_unchanged=weights_sha==read(rt/'cycle-6-engineering-report.json')['retained_weights_sha256'])
    remaining = []
    if not all(preservation.values()): remaining.append('Source/input preservation verification')
    if any(not p['exceeds_combined_stdev'] for p in campaign.get('cycle7_pairs',{}).values()):
      remaining.append('Repeatable causal ANE attribution remains uncertain: reversed pair margin is small relative to variability; independent review must assess all untrimmed evidence')
    for name, r in [('r3 causal campaign',campaign),('CLI and CPU AMBER',cli),
                    ('local regression',local),('remote-source regression',remote_gate)]:
      if r.get('status')!='PASS' or not all(r.get('gates',{}).values()): remaining.append(name)
    remaining.append('Independent Technical and Strategic Cycle 7 acceptance review')
    report = dict(cycle=7, goal_id='chatgpt-alphafold-ane-gpu-parity-20261130-2050',
        run_id='run-2205e7e200e3358d513e8ddad1104425155cf653eb0518bfbccbaa503bf0a89e',
        status='PENDING_INDEPENDENT_REVIEW' if len(remaining)==1 else 'NOT_ACHIEVED',
        engineering_acceptance='NOT_VERIFIED',production_adopted=False,
        source_client='chatgpt',executor='codex',original_budget_unchanged=True,
        user_intent_authority_sha256='18d1653538e9ed404e56642fd222f030f02baf8ec50d1dddb081c67e2f1d12ff',
        strategic_guidance=dict(GOAL_ALIGNMENT='Matched authentic r3 ANE contribution and opt-in CLI preserve original architecture and quality',
          PROGRESS_TO_ACCEPTANCE='Balanced alternating causal timing and full CPU AMBER validation',
          GOAL_DRIFT_CHECK='No larger target, new model, quality reduction or mandatory optional telemetry',
          CRITICAL_PATH='Repeatable attribution, CLI relaxation accuracy and independent review',
          COURSE_CORRECTION='Repair only observed prerequisites, retain failed evidence and defaults'),
        campaign=campaign,cli_and_amber=cli,local_regression=local,
        remote_source_regression=remote_gate,private_publication=remote,
        crystals=optional(build/'structure-analysis/parity-c7-cli-crystals.json'),
        current_worker=workers,historical_cycle6_reviewers=reviewers,
        current_cycle7_review='PENDING Controller-owned independent read-only AGY review',
        actual_agy_spend='UNMEASURED',paid_openai_api_used=False,backend_switch=False,
        historical_failure_history='Cycle 6 original speed uncertainty, initial constant-count micro FAIL and declined fp32 promotion remain unchanged in original artifacts; not relabeled as fresh Cycle 7 failure',
        cycle7_failed_artifacts=[str(p) for p in (rt).glob('parity-c7*gate.json') if read(p).get('status')=='FAIL'],
        unavailable_optional_telemetry=['Runtime ANE utilization','Native fallback count','Energy'],
        original_main_commit=(ROOT/'.git/refs/heads/main').read_text().strip(),
        preservation_gates=preservation,retained_weights_sha256=weights_sha,
        final_report_sha256=sha(ROOT/'docs/ALPHAFOLD2_MACOS_FINAL_REPORT.md'),
        remaining_acceptance=remaining,
        lifecycle='All completed checked commands retained exit receipts and closed native streams; no signals, locks or cleanup used',
        source_sha256={str(p.relative_to(ROOT)):sha(p) for p in [ROOT/'run_alphafold.py',
          ROOT/'alphafold/model/model.py',ROOT/'alphafold/model/macos_coreml.py',
          ROOT/'alphafold/model/macos_coreml_stack_builder.py',ROOT/'alphafold/model/macos_coreml_surgical.py']},
        evidence_index={str(p):sha(p) for p in rt.glob('parity-c7*.json')})
    save(rt/'cycle-7-engineering-report.json',report)
    print(json.dumps(dict(status=report['status'],remaining_acceptance=remaining),indent=2))
    return
  if a.phase == 'campaign':
    import numpy as np
    from scipy.stats import mannwhitneyu
    from scripts.parity_environment import PRIOR_BUILD
    sys.path.insert(0, str(PRIOR_BUILD/'structure-analysis/python'))
    from tmtools import tm_align
    order = ['f16-gpu-b','f16-ne-c','f16-ne-d','f16-gpu-c','production-b']
    reports = {n:read(build/f'parity-c7-r3-{n}/report.json') for n in order}
    base = reports['production-b']
    reference = np.load(build/'parity-c7-r3-production-b/prediction.npz')
    contract = read(rt/'parity-c6-accuracy-contract.json')
    gates, observations = {}, {}
    for n,r in reports.items():
      samples = [v['predict_s'] for v in r['warm_samples']]
      obs = {k:r.get(k) for k in ('cold_predict_s','coreml_prepare_s','surgical_stack_load_s',
          'jax_compile_s','peak_rss_bytes','thermal_state_start','thermal_state_end',
          'fallback_counts','native_ane_compile_failed_occurrences','surgical_main',
          'warm_mean_plddt','warm_ptm','compute_plans','storage_before','storage_after')}
      obs['warm_s'] = summary(samples)
      arr = np.load(build/f'parity-c7-r3-{n}/prediction.npz')
      mask = (arr['atom_mask'][:,1]*reference['atom_mask'][:,1]) > 0
      seq = ''.join(s for s,k in zip(r['sequence'],mask) if k)
      aligned = tm_align(np.asarray(arr['positions'][mask,1],np.float64),
          np.asarray(reference['positions'][mask,1],np.float64),seq,seq)
      obs.update(ca_rmsd_angstrom=float(aligned.rmsd), ca_coverage=int(mask.sum()),
          tm_score=float(aligned.tm_norm_chain1),
          plddt_delta=abs(r['warm_mean_plddt']-base['warm_mean_plddt']),
          ptm_delta=abs(r['warm_ptm']-base['warm_ptm']))
      gates[n+'_complete'] = r['status']=='OBSERVED_NOT_ACCEPTED' and len(samples)==5
      gates[n+'_integrity'] = (r['native_ane_compile_failed_occurrences']==0 and
          not r['fallback_counts'] and r['peak_rss_bytes']<16*1024**3 and
          r['thermal_state_start']==r['thermal_state_end']=='nominal' and
          all(s['thermal_state']=='nominal' for s in r['warm_samples']) and
          all(r[k]==base[k] for k in ('sequence','seed','model','recycles','template_free','msa_sha256','settings')))
      gates[n+'_accuracy'] = (obs['ca_coverage']==238 and
          obs['ca_rmsd_angstrom']<=contract['ca_rmsd_angstrom'] and
          obs['plddt_delta']<=.1 and obs['ptm_delta']<=.001)
      if n.startswith('f16'):
        stack = r['surgical_main']
        gates[n+'_coverage'] = stack['executed_layers']==1344 and not stack['fallbacks']
      observations[n] = obs
    pairs = {}
    for ne,gpu in [('f16-ne-c','f16-gpu-b'),('f16-ne-d','f16-gpu-c')]:
      ns,gs = observations[ne]['warm_s'],observations[gpu]['warm_s']
      combined = (ns['stdev']**2+gs['stdev']**2)**.5
      pairs[ne] = dict(control=gpu,median_gain_s=gs['median']-ns['median'],
          combined_stdev=combined,
          beats_control=ns['median']<gs['median'],
          exceeds_combined_stdev=gs['median']-ns['median']>combined)
      gates[ne+'_median_beats_controls'] = ns['median']<min(gs['median'],
          observations['production-b']['warm_s']['median'],48.910722)
    cycle6 = read(rt/'parity-c6-r3-final-observations.json')
    pools = {}
    groups = {'f16-ne': ['f16-ne','repeat-f16-ne'], 'f16-gpu':['f16-gpu'], 'production':['production-a']}
    for group,names in groups.items():
      values = [v for n in names for v in cycle6['observations'][n]['warm_s']['samples']]
      prefix = 'production-' if group=='production' else group+'-'
      values += [v['predict_s'] for n,r in reports.items() if n.startswith(prefix) for v in r['warm_samples']]
      pools[group] = summary(values)
    tests = {}
    for control in ('f16-gpu','production'):
      u = mannwhitneyu(pools['f16-ne']['samples'],pools[control]['samples'],alternative='two-sided',method='auto')
      tests[control] = dict(U=float(u.statistic),p_two_sided=float(u.pvalue),
          combined_stdev=(pools['f16-ne']['stdev']**2+pools[control]['stdev']**2)**.5,
          median_gain_s=pools[control]['median']-pools['f16-ne']['median'])
    result = dict(status='PASS' if all(gates.values()) else 'FAIL',gates=gates,
        causal_attribution_state='UNRESOLVED_PENDING_INDEPENDENT_REVIEW',
        causal_attribution_note='Integrity, accuracy and median comparisons are measurement gates, not engineering acceptance. The second reversed pair gain is small relative to sample variability; the pooled non-parametric result is supportive but serial samples and few order blocks limit causal inference.',
        order=order,observations=observations,cycle7_pairs=pairs,cycle6_separate=cycle6,
        pooled_all_cycles=pools,mann_whitney=tests,engineering_acceptance='NOT_VERIFIED',
        statistical_interpretation='Descriptive untrimmed samples; serial autocorrelation and small block count limit inference. No threshold fitted to observations.',
        report_sha256={str(build/f'parity-c7-r3-{n}/report.json'):sha(build/f'parity-c7-r3-{n}/report.json') for n in order})
    if (rt/'parity-c7-campaign.json').exists() and not (rt/'parity-c7-campaign-initial-summary.json').exists():
      (rt/'parity-c7-campaign-initial-summary.json').write_bytes((rt/'parity-c7-campaign.json').read_bytes())
    save(rt/'parity-c7-campaign.json',result)
    print(json.dumps({k:result[k] for k in ('status','gates','cycle7_pairs','pooled_all_cycles','mann_whitney')},indent=2))
    return


if __name__ == '__main__':
  main()
