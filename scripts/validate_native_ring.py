"""Candidate-specific ring-wrap correctness control, not a performance baseline.

Use authentic layers 0,1,0 solely to exercise the first output-buffer wrap.
The third layer is intentionally repeated; no three-layer Haiku claim is made.
"""
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.parity_environment import configure
from scripts.prepare_native_main import ARCHIVE,digest

def main():
  build,_=configure()
  from scripts.fp16_bridge import enable
  bridge=enable(build,native_main=True)
  import numpy as np
  import coremltools as ct
  from coremltools.libcoremlpython import _NativeMainStack
  from alphafold.model import data,macos_coreml as cm,macos_coreml_msa as mm
  from scripts.probe_resident_evoformer import PREFIX
  from scripts.native_thermal import thermal_state
  report=dict(status='FAIL',gates={},bridge=bridge,scope='Three-layer 0,1,0 ring-wrap correctness only; no performance or three-layer Haiku acceptance',thermal_start=thermal_state())
  try:
    source=build/'native-main-folded-v2-ne/report.json';r=json.loads(source.read_text())
    items=r['models'];stages=('row_col','msa','opm_pair');paths=[m['compiled_path'] for m in items]
    params=data.get_model_haiku_params('model_3_ptm',str(ARCHIVE/'gfp_inputs'));staged=[]
    for index in (0,1,0):
      lp=cm._slice_layer_params(params,PREFIX,index);mw=mm.flat_weights(lp,PREFIX)
      mw['op_ow']=mw.pop('op_o_w');mw['op_ob']=mw.pop('op_o_b');raw={**mw,**cm.extract_pair_stack_weights(lp,PREFIX)}
      w=np.asarray(raw['mt_t1_w'],np.float32)
      raw['mt_t1_b']=np.asarray(raw['mt_t1_b'],np.float32)+np.asarray(raw['mt_ln_b'],np.float32).reshape(-1)@w
      raw['mt_t1_w']=np.asarray(raw['mt_ln_s'],np.float32).reshape(-1,1)*w
      staged.append([{k:np.ascontiguousarray(raw[k],dtype=np.float16) for k in m['input_names'] if k in raw} for m in items])
    entry=np.load(ARCHIVE/'parity-c3-oracle/entry.npz')
    feed={k:np.ascontiguousarray(entry[v],dtype=np.float16 if k.endswith('_act') else np.float32) for k,v in [('msa_act','msa'),('pair_act','pair'),('msa_mask','mask'),('pair_mask','pmask')]}
    before={k:v.copy() for k,v in feed.items()}
    runner=_NativeMainStack(paths,staged,False,True,False,True)
    actual=runner.predict(feed)
    held={k:actual[k] for k in ('msa_out','pair_out')};saved={k:v.copy() for k,v in held.items()}
    models=[ct.models.CompiledMLModel(path,compute_units=ct.ComputeUnit.CPU_AND_NE if i==1 else ct.ComputeUnit.CPU_AND_GPU,
      optimization_hints=dict(specializationStrategy=ct.SpecializationStrategy.FastPrediction,reshapeFrequency=ct.ReshapeFrequency.Infrequent)) for i,path in enumerate(paths)]
    current=dict(feed)
    for layer in staged:
      for i,model in enumerate(models):
        names=set(items[i]['input_names']);values=dict(layer[i]);values.update({k:v for k,v in current.items() if k in names})
        current['pair_act' if i==2 else 'msa_act']=model.predict(values)['out']
    report['max_abs_delta']={k:float(np.max(np.abs(actual[k].astype(np.float32)-current[v].astype(np.float32)))) for k,v in [('msa_out','msa_act'),('pair_out','pair_act')]}
    again=runner.predict(feed)
    try:runner.predict(feed,7);error=False
    except RuntimeError:error=True
    recovered=runner.predict(feed)
    report['gates']=dict(native_matches_copying_stage_control=all(v==0 for v in report['max_abs_delta'].values()),
      nine_backings_used=actual['backing_matches']==9,
      owned_outputs_survive_reuse=all(np.array_equal(held[k],saved[k]) and not np.shares_memory(held[k],again[k]) for k in held),
      original_entry_unchanged=all(np.array_equal(before[k],feed[k]) for k in feed),
      injected_error_after_wrap=error,
      subsequent_transaction_recovers=all(np.array_equal(again[k],recovered[k]) for k in held))
    report['status']='PASS' if all(report['gates'].values()) else 'FAIL'
  except Exception as exc:report['error']=repr(exc)
  finally:
    report['thermal_end']=thermal_state();out=ROOT/'.loop/runtime/further-c1-ring-wrap-gate.json';out.write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
  return 0 if report['status']=='PASS' else 1
if __name__=='__main__':raise SystemExit(main())
