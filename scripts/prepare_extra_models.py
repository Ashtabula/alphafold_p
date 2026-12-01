"""Compile only the three new Extra candidate/control graphs."""
from collections import Counter
import json
import os
from pathlib import Path
import shutil
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.parity_environment import configure
from scripts.prepare_native_main import digest

def main():
  build,_=configure();work=build/'native-extra/models';work.mkdir(exist_ok=False)
  import numpy as np
  import coremltools as ct
  from alphafold.model import data,macos_coreml as cm,macos_coreml_msa as mm
  from scripts.extra_native_models import build as make
  from scripts.benchmark_macos_gfp_scale import HeartbeatTicker
  from scripts.native_thermal import thermal_state
  report=dict(status='FAIL',gates={},models=[],thermal_start=thermal_state(),storage_before={v:shutil.disk_usage(v)._asdict() for v in ('/',str(build))})
  ticker=HeartbeatTicker('conversion');ticker.start();saved=[os.dup(1),os.dup(2)];streams=[open(work/n,'w+b') for n in ('stdout.log','stderr.log')]
  for fd,s in zip((1,2),streams):os.dup2(s.fileno(),fd)
  try:
    params=data.get_model_haiku_params('model_3_ptm',str(build/'gfp_inputs'));prefix='alphafold/alphafold_iteration/evoformer/extra_msa_stack'
    lp=cm._slice_layer_params(params,prefix,0);original=mm.flat_weights(lp,prefix,extra=True)
    original['op_ow']=original.pop('op_o_w');original['op_ob']=original.pop('op_o_b');folded=dict(original)
    w=np.asarray(original['mt_t1_w'],np.float32)
    folded['mt_t1_b']=np.asarray(original['mt_t1_b'],np.float32)+np.asarray(original['mt_ln_b'],np.float32).reshape(-1)@w
    folded['mt_t1_w']=np.asarray(original['mt_ln_s'],np.float32).reshape(-1,1)*w
    for stage in ('transition','partial_opm','extra_msa_trans_opm'):
      weights={k:np.ascontiguousarray(v,dtype=np.float16) for k,v in (folded if stage=='transition' else original).items()}
      start=time.perf_counter();ticker.stage='conversion';model=make(weights,stage)
      item=dict(stage=stage,conversion_s=time.perf_counter()-start,input_names=[v.name for v in model.get_spec().description.input])
      package=work/(stage+'.mlpackage');model.save(str(package));ticker.stage='compilation';start=time.perf_counter()
      compiled=ct.models.utils.compile_model(str(package),destination_path=str(work/(stage+'.mlmodelc')))
      item.update(compiled_path=compiled,compilation_s=time.perf_counter()-start)
      names=set(item['input_names']);np.savez(work/(stage+'-weights.npz'),**{k:v for k,v in weights.items() if k in names})
      item['weights_sha256']=digest(work/(stage+'-weights.npz'))
      from coremltools.models.compute_plan import MLComputePlan
      ticker.stage='model_loading';start=time.perf_counter();plans={}
      units=[ct.ComputeUnit.CPU_AND_NE,ct.ComputeUnit.CPU_AND_GPU] if stage=='transition' else [ct.ComputeUnit.CPU_AND_GPU]
      for unit in units:
        plan=MLComputePlan.load_from_path(compiled,compute_units=unit);ops=[]
        for op in plan.model_structure.program.functions['main'].block.operations:
          usage=plan.get_compute_device_usage_for_mlprogram_operation(op)
          ops.append(dict(op=op.operator_name,preferred=type(usage.preferred_compute_device).__name__ if usage else 'Unknown'))
        plans[str(unit)]=dict(operations=ops,typed_device_op_counts=dict(Counter(v['preferred'] for v in ops if v['op'] not in ('const','identity'))))
      item.update(compute_plans=plans,compute_plan_load_s=time.perf_counter()-start,
        compiled_hashes={str(p.relative_to(compiled)):digest(p) for p in Path(compiled).rglob('*') if p.is_file()})
      report['models'].append(item)
    np.save(work/'output-bias.npy',np.asarray(original['op_ob'],np.float32))
    counts=report['models'][0]['compute_plans']['ComputeUnit.CPU_AND_NE']['typed_device_op_counts']
    report['gates']=dict(three_graphs_complete=len(report['models'])==3,transition_all_typed_ops_NE_preferred=bool(counts) and set(counts)=={'MLNeuralEngineComputeDevice'})
  except BaseException as exc:
    import traceback
    report.update(error=repr(exc),traceback=traceback.format_exc());traceback.print_exc()
  finally:
    ticker.stop()
    for fd,saved_fd in zip((1,2),saved):os.dup2(saved_fd,fd);os.close(saved_fd)
    for s in streams:s.close()
    report['ANECCompile_FAILED_count']=sum((work/n).read_bytes().count(b'ANECCompile() FAILED') for n in ('stdout.log','stderr.log'))
    report['gates']['compiler_clean']=report['ANECCompile_FAILED_count']==0
    report.update(thermal_end=thermal_state(),storage_after={v:shutil.disk_usage(v)._asdict() for v in ('/',str(build))})
    report['status']='PASS' if len(report['models'])==3 and all(report['gates'].values()) and 'error' not in report else 'FAIL'
    (work/'model-gate.json').write_text(json.dumps(report,indent=2));print(work/'model-gate.json')
  return 0 if report['status']=='PASS' else 1
if __name__=='__main__':raise SystemExit(main())
