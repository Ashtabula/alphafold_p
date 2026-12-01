"""Hash-bound admission for the new candidate r0 pair, never r3 acceptance."""
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.parity_environment import configure
from scripts.prepare_native_main import digest
build,_=configure();rt=ROOT/'.loop/runtime'
reports={name:json.loads((build/f'native-main-folded-v2-{name}/report.json').read_text()) for name in ('ne','gpu')}
tests=json.loads((rt/'further-c1-native-targeted-gate.json').read_text());gates={};observations={}
for name,r in reports.items():
  gates.update({name+'_complete':r['status']=='OBSERVED_NOT_ACCEPTED' and len(r['samples'])==6,
    name+'_cold_plus_five':len(r['warm_s']['samples'])>=5,
    name+'_compiler_clean':r['ANECCompile_FAILED_count']==0,
    name+'_python_fallbacks_zero':r['python_fallbacks']==0,
    name+'_haiku_parity':r['parity']['msa_out']['rel_l2_err']<=.000416 and r['parity']['pair_out']['rel_l2_err']<=.000537,
    name+'_rss':r['rss_within_16gib'],name+'_nominal':r['thermal_start']==r['thermal_end']=='nominal' and set(r['thermals'])=={'nominal'},
    name+'_lifetime':r['lifetime_nonaliasing'],name+'_entry_unchanged':r['input_unchanged'] and r['injection_preserves_entry'],
    name+'_injected_error':r['injected_error_raised'] and r['post_error_recovery'],
    name+'_backings':all(v['backing_matches']==6 for v in r['samples'])})
  observations[name]=dict(stage_median_sum_s=sum(v['median'] for v in r['warm_stage_s'].values()),
    stage_medians={s:v['median'] for s,v in r['warm_stage_s'].items()},native_wall_per_layer_s=r['native_warm_s']['median']/2,
    float32_host_warm=r['warm_s'],parity=r['parity'])
ne,gpu=reports['ne'],reports['gpu']
gates['typed_msa_all_ne']=all(op['preferred']=='MLNeuralEngineComputeDevice' for m in ne['models'] if m['stage']=='msa' for op in m['compute_plan'] if op['op'] not in ('const','identity'))
gates['exact_gpu_ablation']=all(ne['arguments'][k]==gpu['arguments'][k] for k in ('hints','low_precision','backings','lowering')) and all(a['compiled_path']==b['compiled_path'] for a,b in zip(ne['models'],gpu['models']))
gain=.147382-observations['ne']['stage_median_sum_s'];advantage=gpu['warm_stage_s']['msa']['median']-ne['warm_stage_s']['msa']['median']
gates['clear_10ms_layer_reduction']=gain>=.010
gates['msa_ne_advantage_preserved']=advantage>=.010056
gates['transactional_fallback_and_default_contract_tests']=tests['status']=='PASS' and all(tests['gates'].values())
artifacts={}
for r in reports.values():
  for m in r['models']:
    path=Path(m['compiled_path']);artifacts[str(path)]={str(p.relative_to(path)):digest(p) for p in path.rglob('*') if p.is_file()}
report=dict(status='PASS' if all(gates.values()) else 'FAIL',gates=gates,observations=observations,
  incremental_stage_reduction_s=gain,projected_r3_reduction_s=gain*192,msa_ne_advantage_s=advantage,
  comparison='Archived stage-median sum reference is noncontemporaneous; full r3 gain/attribution unverified',
  scope='Only new native folded/hints/IOSurface candidate and identical GPU ablation serial r0, 1 cold+5 warm each; no archived baseline execution; no r3 promotion',
  source_reports={str(build/f'native-main-folded-v2-{name}/report.json'):digest(build/f'native-main-folded-v2-{name}/report.json') for name in reports},
  compiled_artifact_hashes=artifacts,tests_sha256=digest(rt/'further-c1-native-targeted-gate.json'),engineering_acceptance='NOT_VERIFIED')
out=rt/'further-c1-r0-admission.json';out.write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='compiled_artifact_hashes'},indent=2))
