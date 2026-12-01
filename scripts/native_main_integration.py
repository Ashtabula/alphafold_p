"""Explicit benchmark-only native Main loop; stock paths remain available."""
import hashlib
import json
from pathlib import Path
import numpy as np
from alphafold.model.macos_coreml_surgical import SurgicalMainStack

def load(runtime,report,*,gpu=False):
  from coremltools.libcoremlpython import _NativeMainStack
  import coremltools as ct
  binary=Path(ct.__file__).parent/'libcoremlpython.so'
  if hashlib.sha256(binary.read_bytes()).hexdigest()!=report['binary_sha256']:
    raise ValueError('Candidate native bridge identity mismatch')
  if report['status'] not in ('OBSERVED_NOT_ACCEPTED','REUSED_MICRO_EVIDENCE') or report['ANECCompile_FAILED_count']:
    raise ValueError('Native loop requires completed compiler-clean micro evidence')
  if report['status']=='REUSED_MICRO_EVIDENCE' and not all(report['reuse_validation_gates'].values()):
    raise ValueError('Prior micro evidence reuse was not validated')
  stages=SurgicalMainStack.stages;items={v['stage']:v for v in report['models']}
  names={s:set(items[s]['input_names']) for s in stages}
  keys=sorted(runtime._msa_opm_weights)
  paths={p for p,i in keys}
  if len(paths)!=1:raise ValueError('Native Main loop requires one explicit Main parameter path')
  path=next(iter(paths))
  layers=len(keys)
  if {i for p,i in keys}!=set(range(layers)):raise ValueError('All contiguous layer weight slices required')
  stack=SurgicalMainStack(runtime,{},names,dtype=np.float16,weight_dtype=np.float16,layers=layers)
  package=items['row_col']['compiled_path'].replace('.mlmodelc','.mlpackage')
  spec=ct.models.utils.load_spec(package+'/Data/com.apple.CoreML/model.mlmodel')
  constraints={v.name:tuple(v.type.multiArrayType.shape) for v in spec.description.input}
  stack.compact_shape=constraints['msa_act']
  stack.compiled_pair_shape=constraints['pair_act']
  args=report['arguments'];staged=[]
  for i in range(layers):
    raw={**runtime._msa_opm_weights[(path,i)],**runtime._pair_weights[(path,i)]}
    if args['lowering'].startswith('folded'):
      w=np.asarray(raw['mt_t1_w'],np.float32)
      raw['mt_t1_b']=np.asarray(raw['mt_t1_b'],np.float32)+np.asarray(raw['mt_ln_b'],np.float32).reshape(-1)@w
      raw['mt_t1_w']=np.asarray(raw['mt_ln_s'],np.float32).reshape(-1,1)*w
    staged.append([{k:np.ascontiguousarray(v,dtype=np.float16) for k,v in raw.items() if k in names[s]} for s in stages])
  stack.native_runner=_NativeMainStack([items[s]['compiled_path'] for s in stages],staged,gpu,args['hints'],args['low_precision'],args['backings'])
  stack.native_parameter_path=path
  return stack
