"""Summarize completed resident observations without promoting them to acceptance."""
import hashlib
import json
import math
import zipfile
from pathlib import Path
from collections import Counter

ROOT=Path(__file__).resolve().parents[1]
RT=ROOT/'.loop/runtime'
BUILD=RT/'runner/d3b0750b69640650cab32a4ce644fa32/build'
def read(path):return json.loads(path.read_text())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def array_shas(path):
  result={}
  with zipfile.ZipFile(path) as archive:
    for name in ('msa_out.npy','pair_out.npy'):
      h=hashlib.sha256()
      with archive.open(name) as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):h.update(chunk)
      result[name]=h.hexdigest()
  return result

def main():
  paths=sorted(BUILD.glob('parity-c2-*/report.json'))
  observations=[]
  for path in paths:
    r=read(path)
    item=dict(path=str(path),sha256=sha(path),label=path.parent.name,
              **{k:r[k] for k in ('status','arguments','input_gates','error','conversion_s',
                 'compilation_s','model_loading_s','compute_plan_load_s','prepare_compile_load_s','cold_s','warm_s',
                 'native_warm_s','layout_pack_s','layout_unpack_s','parity','stages',
                 'peak_rss_bytes','thermal_start','thermal_end','ANECCompile_FAILED_count',
                 'max_mil_rank','compiled_path','captured_gpu_vs_haiku','storage_before','storage_after') if k in r})
    if 'compute_plan' in r:
      item['static_assignment_counts']=dict(Counter(x['preferred'] for x in r['compute_plan']))
    observations.append(item)
  lookup={r['label']:r for r in observations}
  required=['parity-c2-reference-1','parity-c2-reference-2',
      'parity-c2-resident-ne-2-explicit','parity-c2-resident-all-2-explicit',
      'parity-c2-resident-gpu-2-explicit','parity-c2-diagnostic-ne-native-2',
      'parity-c2-diagnostic-ne-legacy-1','parity-c2-diagnostic-gpu-fp32-1',
      'parity-c2-precision-range']
  measured=[r for r in observations if 'warm_s' in r]
  integrity=dict(required_reports_complete=all(n in lookup and lookup[n]['status']=='OBSERVED_NOT_ACCEPTED' for n in required),
      all_attempts_terminal=all(r['status']!='RUNNING' for r in observations),
      authentic_capture_invariants=all('input_gates' in r and all(r['input_gates'].values()) for r in measured),
      five_completed_warm_samples=all(len(r['warm_s']['samples'])==5 for r in measured),
      finite_reported_final_errors=all(math.isfinite(r['parity'][v]['rel_l2_err']) for r in measured for v in ('msa','pair')),
      process_rss_within_16gib=all('peak_rss_bytes' in r and r['peak_rss_bytes']<16*1024**3
          for r in observations if r['label']!='parity-c2-precision-range'),
      retained_final_report_unchanged=sha(ROOT/'docs/ALPHAFOLD2_MACOS_FINAL_REPORT.md')=='74f7fb1a8b3d5d2f008a6aa70e7d83df43e5c15fbc341878c964719709abbbb9')
  reference=lookup['parity-c2-reference-2']['warm_s']['median']
  candidates={u:lookup[f'parity-c2-resident-{u}-2-explicit']['warm_s']['median'] for u in ('ne','all','gpu')}
  roles=[]
  for path in sorted((ROOT/'.loop').glob('.*cycle-1-review-*-raw-*.json')):
    r=read(path)
    roles.append(dict(path=str(path),sha256=sha(path),historical_cycle=1,
        executor=r['executor'],role=r['review_role'],use_g1_credits=r['use_g1_credits'],
        timestamp=r['timestamp'],exit_code=r['exit_code']))
  worker=[]
  for path in (ROOT/'.loop/.loop_codex_home').glob('*/runner-2/sessions/*/*/*/*.jsonl'):
    with path.open() as f:
      for line in f:
        r=json.loads(line)
        if r.get('type')=='turn_context':
          worker.append(dict(path=str(path),model=r['payload'].get('model'),timestamp=r.get('timestamp')))
          break
  history=[]
  for name in ('initial','localize','repaired'):
    path=RT/f'parity-c2-resident-{name}-gate.json'
    history.append(dict(path=str(path),sha256=sha(path),report=read(path)))
  path=RT/'parity-c2-local-gate.json'
  history.append(dict(path=str(path),sha256=sha(path),report=read(path)))
  ranges=read(BUILD/'parity-c2-precision-range/report.json')['records']
  native_arrays=array_shas(BUILD/'parity-c2-resident-ne-1-explicit/candidate-final.npz')
  legacy_arrays=array_shas(BUILD/'parity-c2-diagnostic-ne-legacy-1/candidate-final.npz')
  summary=dict(status='OBSERVED_NOT_ACCEPTED',cycle=2,production_adopted=False,
      observation_integrity=integrity,observations=observations,
      candidate_adoption_gate=dict(status='FAIL',gates=dict(
        two_layer_ne_matches_gpu=candidates['ne']<=reference,
        two_layer_all_matches_gpu=candidates['all']<=reference,
        full_r3_quality_and_structure_accepted=False,
        meaningful_ane_runtime_contribution_on_accepted_path=False),
        reason='Resident group is slower; final quality and runtime contribution acceptance remain NOT_RUN/UNVERIFIED'),
      two_layer_warm_ratio_to_reference={k:v/reference for k,v in candidates.items()},
      failure_history=history,
      fp16_range_records=ranges,
      native_vs_legacy_layer0_final_arrays_identical=native_arrays==legacy_arrays,
      cpu_fp32_repair=dict(failure_gate=str(RT/'parity-c2-local-gate.json'),
          localization=str(RT/'parity-c2-guard-localization-v4.json'),
          repaired_test=read(RT/'parity-c2-resident-final-repair-gate.json'),
          ane_export_binding=read(RT/'parity-c2-export-binding.json')),
      historical_baseline=dict(warm_s=48.910722,scope='Historical full r3 GPU; not a fresh resident observation'),
      fresh_cycle1_baseline=dict(median_s=51.202227040950675,minimum_s=50.767313458025455,
          scope='Fresh full r3 GPU, previous cycle in this run; reproduced historical output arrays exactly'),
      runtime_ane_utilization='UNMEASURED; no Instruments/xctrace family supplied',
      native_fallback_count='UNMEASURED; absence of ANECCompile strings is not absence of fallback',energy='UNMEASURED',
      apple_managed_internal_writes='UNMEASURED; recorded compiled paths and task-local TMPDIR do not redirect every Apple internal cache write',
      resource_contract='Peak RSS is the benchmark Python process high-water mark; compiler/service aggregate peak is UNMEASURED',
      role_evidence=dict(current_worker=worker,historical_independent_reviews=roles,
          current_cycle_reviews='NOT_YET_AVAILABLE',authorized_agy_credits=True,actual_spend='UNMEASURED'),
      strategic_guidance=dict(
          GOAL_ALIGNMENT='Targets measured dominant Main Evoformer critical path and preserves original settings; no user STEER changes.',
          PROGRESS_TO_ACCEPTANCE='Authentic 1/2-layer references, 4D exact OPM, resident group selector measurements, and numerical localization provide candidate evidence.',
          GOAL_DRIFT_CHECK='No full-model adoption or unrelated optimization; SDPA variant bounded by measured load/latency; no general infeasibility claim.',
          CRITICAL_PATH='Resident warm latency exceeds matched GPU and ANE numerical drift needs localization; full r3 acceptance remains unavailable.',
          COURSE_CORRECTION='Preserve failed design and regression evidence for independent review; keep verified GPU path active.'),
      blocked_or_not_run=['Default adoption of resident route: blocked by candidate performance gate',
          'Full-model candidate r3/structure/crystal/relaxation acceptance: NOT_RUN',
          'Runtime utilization, energy, native fallback telemetry: UNMEASURED'])
  (RT/'parity-c2-observations.json').write_text(json.dumps(summary,indent=2))
  rows=[]
  for r in measured:
    w=r['warm_s'];par=r['parity']
    scope='pack + predict + unpack' if 'native_warm_s' in r else ('host reference call' if 'reference' in r['label'] else 'native predict only')
    if r.get('arguments',{}).get('mode')=='diagnostic':scope='stage diagnostic; not a speed comparison'
    rows.append(f"| {r['label'].replace('parity-c2-','')} | {scope} | {w['median']:.6f} | {w['min']:.6f}–{w['max']:.6f} | {w['stdev']:.6f} | {par['msa']['rel_l2_err']:.6g} | {par['pair']['rel_l2_err']:.6g} |")
  text='''# ANE/GPU parity Cycle 2: resident Evoformer lowering

The complete two-layer resident design does not meet GPU performance parity.
It stays opt-in in an experimental module; the production GPU and full-shape
fallback paths are unchanged. No model or scientific quality setting changed.
This is a bounded experiment, not full-model ANE acceptance or general ANE infeasibility.

Authentic model_3_ptm seed42, retained UniRef SHA256
`880127b1a72e0b1752a0f5b89da7e3106301870e9bdde397eca3a8c57af8de94`,
353 raw / 341 unique rows, template-free r0 pipeline produced first-pass Main
layer 0/1 entries and exits. Compact inputs are 342x238x256 MSA and 238x238x128
Pair. Captured layer chaining and full masked-row restoration are exact.
The capture is diagnostic; the historical 48.910722 s and fresh Cycle 1 median
51.202227 s measurements are full r3 observations and are kept separate.

The new OPM contracts one left projection channel at a time into [1,32,238,238]
and applies the matching output-weight slice before summation. The largest OPM
product is about 3.63 MB fp16, instead of the prior 116 MB product. There is no
rank-5 reshape/transpose. Bias is added once before division by mask.T@mask+1e-3.
All projections, masks, gates, residuals and the five intervening Pair updates
remain in order. Native layer_norm replaces the manual variance in the default
experimental graph. Explicit and SDPA attention retain uniform empty-key behavior.
The batched-head SDPA layout uses rank-4 reshape/transpose operations throughout.

Each benchmark ran in an isolated serial process. Five warm samples follow one
cold call. Reference calls export final MSA/Pair only. Initial one-layer probes
timed prepacked native predict only, with packing measured separately. Later
probes time packing, prediction and unpacking on every repetition and also retain
native timing separately. Diagnostic graphs export stages and are not speed evidence.

| Probe | Timing scope | Warm median s | Min–max s | Stdev s | MSA relative L2 | Pair relative L2 |
|---|---|---:|---:|---:|---:|---:|
'''+ '\n'.join(rows)+'''

The full machine observations, source/input hashes, conversion/compilation/load
times, per-operation static MLComputePlan assignments, native logs, thermal state,
storage before/after, process RSS and compiled paths are retained under
`.loop/runtime/runner/d3b0750b69640650cab32a4ce644fa32/build/parity-c2-*`.
The manifest is `.loop/runtime/parity-c2-observations.json`. Compute plans show
static assignment, not actual utilization. Native fallback counts, energy,
utilization and aggregate compiler/service RSS remain UNMEASURED. Task-local
temporary paths cannot guarantee that every Apple-managed internal write is external.

Float32 small-shape tests use actual Haiku modules, asymmetric and empty masks,
nonzero projection/output biases, complete one/two-layer interleaving, compact
restoration and full fallback. Test tolerances remain rtol=atol=1e-3 for those
float32 translation checks. They are not a biological acceptance tolerance.
Authentic native/legacy fp16 and fp32 diagnostic graphs, plus explicit fp16 range
checks of Haiku intermediates and triangle products, are retained separately.
No full-model quality threshold was invented or loosened to accept this route.

Initial failed tests and their logs are retained: output SSA name collisions and
an SDPA mask shape error were repaired. One localization run also detected source
changes during testing and was superseded by a fresh unchanged-source run. Native
CPU_ONLY stage-export unit runs emit native BNNS graph compilation errors while
predictions still produce correct outputs. Internal fallback count is UNMEASURED;
the logs remain evidence and a pytest pass is not a claim of error-free device execution.

Source-only publication and local/fresh remote-source regression results are
recorded in `.loop/runtime/cycle-2-engineering-report.json` after publication.
The canonical private target is Ashtabula/alphafold_p, branch
`experiment/ane-gpu-parity-c2-resident-20261201`; no public push or main merge occurs.
Runtime arrays, packages, weights and native logs are excluded from the source commit.

Remaining original acceptance includes a faster valid ANE path, matched full r3
quality, aligned structures/crystal coverage, CLI relaxation, runtime contribution
evidence and independent Technical/Strategic acceptance. Current experiment
failure is not a failure imported from the cancelled prior Goal.
'''
  text+='\nPreparation and process-memory measurements (seconds and GiB):\n\n'
  text+='| Probe | Convert | Compile | Model load | Plan load | Cold | Peak process RSS GiB |\n|---|---:|---:|---:|---:|---:|---:|\n'
  for r in measured:
    if 'conversion_s' not in r:continue
    fmt=lambda k:f"{r[k]:.6f}" if k in r else 'not separately timed'
    text+='| '+r['label'].replace('parity-c2-','')+' | '+' | '.join(fmt(k) for k in
        ('conversion_s','compilation_s','model_loading_s','compute_plan_load_s','cold_s'))+f" | {r['peak_rss_bytes']/1024**3:.3f} |\n"
  text+='\nStage errors from separate diagnostic graphs; these graphs are excluded from speed comparisons:\n\n'
  text+='| Probe | Layer | Stage | Max absolute | Relative L2 |\n|---|---:|---|---:|---:|\n'
  for r in measured:
    for stage in r.get('stages',[]):
      e=stage['parity']
      text+=f"| {r['label'].replace('parity-c2-','')} | {stage['layer']} | {stage['stage']} | {e['max_abs_diff']:.6g} | {e['rel_l2_err']:.6g} |\n"
  text+='\nThe literal NumPy fp16-square emulation overflows at real Pair intermediates, including 96,399 squared elements in layer-0 outgoing triangle center normalization. MSA normalization squares do not overflow in these captured layers. This is a range hazard, not a measurement of native ANE accumulator precision. Rounded-operand/float32-accumulator triangle comparisons are retained separately.\n'
  text+=f"\nNative and legacy layer-0 final array bytes are identical: {native_arrays==legacy_arrays}. Thus replacing the source variance formula did not reduce native drift in this experiment; compiler transformation/fusion has not been isolated. Drift is already visible at MSA row/column attention, before Pair triangle products.\n"
  text+='\nA later full regression found a CPU_ONLY fp32 final-output-only normalization error (max MSA/Pair 0.418/0.879), although the stage-export graph matched Haiku. A bounded CPU_ONLY fp32 repair uses explicit variance instead of native layer_norm and preserves the final-only contract and original tolerances (repaired max errors 4.8e-7/2.1e-6). Both stage and final-only variants now have oracle tests. The original 198-pass/1-fail/1-skip regression is retained at `.loop/runtime/parity-c2-local-gate.json`; the fresh full regression uses the distinct `parity-c2-local-v2` label.\n'
  text+='\nANE/GPU lowering is unchanged by the CPU repair. A fresh export from the final source has byte-identical two-layer ANE MLProgram and constant weights to the measured package, verified in `.loop/runtime/parity-c2-export-binding.json`. This binds source to executable bytes; it is not a newly measured runtime sample. Earlier timings retain their actual source hashes.\n'
  (ROOT/'docs/ANE_GPU_PARITY_CYCLE2.md').write_text(text)
  print(json.dumps(dict(observation_integrity=integrity,candidate_adoption_gate=summary['candidate_adoption_gate'],
      ratios=summary['two_layer_warm_ratio_to_reference']),indent=2))

if __name__=='__main__':main()
