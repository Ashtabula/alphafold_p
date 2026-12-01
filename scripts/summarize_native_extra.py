"""Retain all component results and make a bounded Cycle 3 recommendation."""
import json
from pathlib import Path
import re
import shutil
import statistics
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.parity_environment import configure
from scripts.prepare_native_main import digest
from scripts.validate_native_r3 import stats

def main():
  build,_=configure();base=build/'native-extra';rt=ROOT/'.loop/runtime'
  stage1=json.loads((rt/'further-c2-r3-observations.json').read_text());source=json.loads((base/'source-gate-v2.json').read_text());models=json.loads((base/'models/model-gate.json').read_text())
  routes={};gates={};comparisons={}
  for case in ('active','gfp'):
    for route in ('ne-serial','ne-overlap','gpu-serial','gpu-overlap','gpu-fused'):
      p=base/(case+'-'+route+'-v2')/'report.json';r=json.loads(p.read_text());gates[case+'-'+route+'_integrity']=r['status']=='OBSERVED_NOT_ACCEPTED' and all(r['gates'].values())
      routes[case+'-'+route]=dict(report=str(p),report_sha256=digest(p),**{k:r[k] for k in ('gates','cold_s','warm_s','parity','peak_rss_bytes','ANECCompile_FAILED_count','thermal_start','thermal_end','bridge_sha256')},
        warm_api_overlap_s=[s['api_overlap_s'] for s in r['samples'][1:]],
        native_warm_s=stats([s['native_wall_s'] for s in r['samples'][1:]]),
        warm_stage_prediction_sum_s={str(stage):stats([sum(t['end']-t['start'] for t in s['trace'] if t['stage']==stage) for s in r['samples'][1:]]) for stage in (0,1,2)})
    get=lambda name:routes[case+'-'+name]['warm_s']['median']
    comparisons[case]=dict(serial_ane_gain_s=get('gpu-serial')-get('ne-serial'),
      overlapped_ane_gain_s=get('gpu-overlap')-get('ne-overlap'),overlapped_gain_vs_fused_gpu_s=get('gpu-fused')-get('ne-overlap'),
      ane_overlap_vs_serial_gain_s=get('ne-serial')-get('ne-overlap'),
      projected_16_block_causal_ane_gain_s=16*(get('gpu-overlap')-get('ne-overlap')),
      projected_16_block_gain_vs_fused_gpu_s=16*(get('gpu-fused')-get('ne-overlap')),
      scope='Descriptive one-block projection, not measured full-model r3 gain; host/loop changes cannot be credited to ANE')
    import numpy as np
    for device in ('ne','gpu'):
      serial=np.load(base/(case+'-'+device+'-serial-v2/candidate-final.npz'))
      overlap=np.load(base/(case+'-'+device+'-overlap-v2/candidate-final.npz'))
      gates[case+'-'+device+'_serial_overlap_arrays_exact']=all(np.array_equal(serial[k],overlap[k]) for k in serial.files)
  counts=models['models'][0]['compute_plans']['ComputeUnit.CPU_AND_NE']['typed_device_op_counts']
  gates['all_transition_compute_ops_NE_preferred']=set(counts)=={'MLNeuralEngineComputeDevice'}
  active_ne=routes['active-ne-overlap']['parity'];active_gpu=routes['active-gpu-fused']['parity']
  parity_ratios={k:active_ne[k]['rel_l2_err']/active_gpu[k]['rel_l2_err'] for k in active_ne}
  projection=comparisons['gfp']['projected_16_block_causal_ane_gain_s']
  extra=dict(status='NO_GO',integrity_gates=gates,routes=routes,comparisons=comparisons,
    active_ne_to_fused_gpu_relative_l2_error_ratio=parity_ratios,
    promotion_requirements=dict(compiler_integrity_and_placement='PASS',
      causal_overlap_speedup_over_split_and_fused_gpu='OBSERVED in one block per route only',
      active_row_parity='Finite and deterministic; NE relative L2 error is worse than both GPU controls; no new numerical accuracy threshold asserted',
      meaningful_projected_gain='NOT_ESTABLISHED: subsecond projection is small relative to measured r3 block variability; engineering heuristic, not a new numerical gate'),
    recommendation='CLOSE_EXTRA_ANE_OFFLOAD_AND_PROCEED_TO_RANK1_CLI_CLOSEOUT',
    recommendation_reason='Native overlap has a small causal ANE advantage, while serial NE loses to serial GPU. Projected 16-block gain is not persuasive relative to r3 variability, with higher active-row numerical error and another native model boundary. Do not integrate Extra or pursue a GPU/host-only rewrite.',
    stage1_variability=stage1['comparison'],
    failed_history=dict(report=str(base/'active-ne-serial/report.json'),sha256=digest(base/'active-ne-serial/report.json'),
      original_bridge_sha256=source['repair']['retained_original_binary_sha256'],root_cause='IOSurface dataPointer access locked output backings; scoped public byte-handler repair verified; failed artifacts retained'),
    actual_ane_utilization='UNMEASURED',native_fallback_count='UNMEASURED',energy='UNMEASURED',engineering_acceptance='NOT_ESTABLISHED')
  (rt/'further-c2-extra-observations.json').write_text(json.dumps(extra,indent=2))
  # Explicit failed promotion decision; this never authorizes integration.
  decision=dict(status='FAIL',gates=dict(integrity_and_static_placement=all(gates.values()),
    projected_gain_persuasive_relative_to_r3_variability=False),scope='Extra integration recommendation only; subsecond projection evaluated as a descriptive heuristic, no fixed improvement threshold added',
    outcome='NO_GO_EXTRA_INTEGRATION',observations_sha256=digest(rt/'further-c2-extra-observations.json'))
  (rt/'further-c2-extra-decision-gate.json').write_text(json.dumps(decision,indent=2))
  # Summarize native attribution while retaining every pass in the Stage 1 report.
  attribution={}
  for device in ('ne','gpu'):
    samples=[s for label,b in stage1['blocks'].items() if '-'+device+'-' in label for s in b['samples'] if s['temperature']=='warm']
    attribution[device]=dict(native_main_s=stats([s['native_wall_sum_s'] for s in samples]),non_main_s=stats([s['non_main_residual_s'] for s in samples]),
      stages_s={stage:stats([sum(p['stage_sums_s'][stage] for p in s['native_passes']) for s in samples]) for stage in ('row_col','msa','opm_pair')})
  paths=set()
  def scan(value):
    if isinstance(value,dict):
      for v in value.values():scan(v)
    elif isinstance(value,list):
      for v in value:scan(v)
    elif isinstance(value,str):
      paths.update(re.findall(r'/var/folders/[^\s\"\']+?\.mlmodelc',value))
  for label in stage1['blocks']:scan(json.loads((build/label/'report.json').read_text()))
  for label in stage1['blocks']:
    for name in ('native-stdout.log','native-stderr.log'):scan((build/label/name).read_text(errors='replace'))
  summary=dict(stage1_attribution=attribution,apple_managed_compiled_paths=sorted(paths),
    explicit_extra_compiled_paths=[m['compiled_path'] for m in models['models']],
    storage_final={p:shutil.disk_usage(p)._asdict() for p in ('/',str(build))},
    apple_service_cache_release='UNMEASURED; no cleanup or internal fallback selected',
    new_extra_binary_sha256=json.loads((base/'build-gate-v2.json').read_text())['binary_sha256'])
  (rt/'further-c2-summary.json').write_text(json.dumps(summary,indent=2))
  lines=['# Further ANE optimization — Cycle 2','',
    'Stage 1 machine gates PASS. Overall engineering acceptance remains pending independent review and CLI/CPU AMBER/full regression. Stage 2 recommendation: close Extra ANE offload; do not integrate it.','',
    'Rank 1 source is private commit a3c15c457865518c1d9f25f64ea995a045b9192d; verified bridge e52538f002edef53ac70515d3634065de848c73fe2991cb2d3a001cb6f73701b was not rebuilt or modified. Accepted Cycle 7 commit f0a6be9a9362662746baf87bbe614241fb17f90c and main are preserved.','',
    'GFP 238 aa, model_3_ptm, seed42, official weights, retained UniRef MSA 353 raw/341 unique, template-free, guarded Main 512→342, full 5120 Extra rows, subbatch16, three recycles/four passes. Four isolated serial processes in ABBA order, each one cold + five untrimmed warm samples. No archived performance baseline or larger target was run.','',
    '| Block | Cold s | Warm median s | IQR s | Sample SD s | Peak GiB |','|---|---:|---:|---:|---:|---:|']
  for name,b in stage1['blocks'].items():lines.append(f"| {name} | {b['cold_predict_s']:.6f} | {b['warm']['median']:.6f} | {b['warm']['iqr']:.6f} | {b['warm']['stdev']:.6f} | {b['peak_rss_bytes']/1024**3:.3f} |")
  lines+=['',f"Pooled NE median {stage1['pooled']['ne']['median']:.6f} s versus matched GPU {stage1['pooled']['gpu']['median']:.6f} s: {stage1['comparison']['ne_gain_vs_matched_gpu_s']:.6f} s advantage. Versus archived accepted ANE 46.467757 s: {stage1['comparison']['ne_gain_vs_archived_ane_s']:.6f} s ({stage1['comparison']['ne_gain_vs_archived_ane_percent']:.3f}%) faster, explicitly NONCONTEMPORANEOUS.",
    '','All 24 predictions pass the fixed Cycle 6 CA RMSD / pLDDT / pTM contract at 238/238 CA coverage. Cold/warm arrays are identical within each block. Every sample has four passes with 144/144 backing matches per pass; 576/sample. Zero compiler failures and Python fallbacks; all recorded thermals nominal. A 54.075155 s GPU sample is retained untrimmed.','',
    'The matched GPU comparison supports an ANE integration contribution under these ABBA conditions; historical improvement cannot all be attributed causally to ANE. Individual pass/stage timing, residual non-Main time, raw samples, min/max/mean/SD, preparation/JAX/load timing and descriptive two-sided Mann–Whitney U are in `.loop/runtime/further-c2-r3-observations.json`. Samples are clustered within two blocks per route; the U test is descriptive.','',
    'Stage 2 uses an isolated bridge and three new models. The actual GFP all-masked case reuses the archived Haiku oracle. The active component case derives 341 rows from real retained UniRef homologs and official Extra embedding weights, including gaps; all 5120 rows and masks are evaluated without compaction. Its Haiku oracle is newly generated for this new representative input, not a rerun of an old baseline.','',
    '| Input | Route | Warm median s | MSA rel L2 | Pair rel L2 |','|---|---|---:|---:|---:|']
  for key,r in routes.items():lines.append(f"| {key.split('-',1)[0]} | {key.split('-',1)[1]} | {r['warm_s']['median']:.6f} | {r['parity']['msa_out']['rel_l2_err']:.8f} | {r['parity']['pair_out']['rel_l2_err']:.8f} |")
  lines+=['',f"For actual GFP, overlap projects {comparisons['gfp']['projected_16_block_causal_ane_gain_s']:.3f} s versus matched split GPU and {comparisons['gfp']['projected_16_block_gain_vs_fused_gpu_s']:.3f} s versus fused GPU over 16 blocks. These are descriptive projections, not full-model gains. Compare with NE/GPU r3 block drifts of 1.060/1.431 s and pooled NE SD 0.922 s. Active-row NE MSA relative L2 error is {parity_ratios['msa_out']:.3f}× the fused GPU control. No new accuracy threshold is imposed; the small projected benefit and numerical risk do not justify integration.",
    '',extra['recommendation_reason'],'',
    'Original Extra failure is retained: direct IOSurface dataPointer access caused a locked-output-backing Core ML error before any sample. Repair uses public getBytesWithHandler/getMutableBytesWithHandler; original binary/source/logs are preserved in native-extra/locked-buffer-history and active-ne-serial. Ten revised route processes complete six predictions plus bounded error/recovery checks, with all integrity gates true. Transition static placement is 7/7 NE-preferred typed ops; runtime ANE utilization, native fallback counts and energy remain UNMEASURED. API interval overlap is not hardware telemetry.','',
    'All explicit outputs/caches/builds are task-local under LOOP_BUILD_ROOT. Apple-managed paths and system/external free space are retained in reports and further-c2-summary.json. Internal Apple writes/service-cache release remain unmeasured. No existing data or failures were deleted.','',
    'Recommended Cycle 3, subject to independent review: Rank 1 on-demand CLI integration, actual CLI + CPU AMBER, 1EMA/1GFL/1W7S controls and full local/fresh remote-source regression. Those are NOT_RUN in Cycle 2. No Extra full-model integration or GPU/host-only rewrite. Default-OFF and stock FP32 fallback remain unchanged.','']
  (ROOT/'docs/ANE_FURTHER_CYCLE2.md').write_text('\n'.join(lines))
  print(json.dumps(dict(integrity_gates=gates,comparisons=comparisons,parity_ratios=parity_ratios,recommendation=extra['recommendation'],attribution=attribution),indent=2))
  return 0 if all(gates.values()) else 1
if __name__=='__main__':raise SystemExit(main())
