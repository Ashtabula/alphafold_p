"""Bind current source to the previously measured ANE two-layer program bytes.

The bounded repair changes CPU_ONLY fp32 lowering and metadata only. Compare
both the protobuf MLProgram and constant-weight bytes; metadata is deliberately
outside this executable-equivalence check. No model load or prediction occurs.
"""
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.parity_environment import configure

def main():
  build,_=configure()
  import coremltools as ct
  from alphafold.model import data,macos_coreml as cm,macos_coreml_msa as mm
  from alphafold.model.macos_coreml_resident import build_resident
  prefix='alphafold/alphafold_iteration/evoformer/evoformer_iteration'
  params=data.get_model_haiku_params('model_3_ptm',str(build/'gfp_inputs'))
  layers=[]
  for i in range(2):
    lp=cm._slice_layer_params(params,prefix,i)
    layers.append((mm.flat_weights(lp,prefix),cm.extract_pair_stack_weights(lp,prefix)))
  model=build_resident(342,238,layers,compute_units=ct.ComputeUnit.CPU_AND_NE)
  work=build/'parity-c2-export-binding';work.mkdir(exist_ok=False)
  current=work/'current.mlpackage';model.save(str(current))
  prior=build/'parity-c2-resident-ne-2-explicit/resident.mlpackage'
  old=ct.utils.load_spec(str(prior))
  digest=lambda b:hashlib.sha256(b).hexdigest()
  old_graph=digest(old.mlProgram.SerializeToString(deterministic=True))
  new_graph=digest(model.get_spec().mlProgram.SerializeToString(deterministic=True))
  weights=lambda package:{str(p.relative_to(package)):digest(p.read_bytes()) for p in package.rglob('*.bin')}
  previous_weights=weights(prior);current_weights=weights(current)
  gates=dict(mlprogram_bytes_identical=old_graph==new_graph,
             constant_weight_bytes_identical=bool(previous_weights) and previous_weights==current_weights)
  report=dict(status='PASS' if all(gates.values()) else 'FAIL',gates=gates,
      current_source_sha256=digest((ROOT/'alphafold/model/macos_coreml_resident.py').read_bytes()),
      prior_package=str(prior),current_package=str(current),prior_graph_sha256=old_graph,
      current_graph_sha256=new_graph,prior_weights=previous_weights,current_weights=current_weights,
      scope='Executable-byte equivalence only; not a new runtime measurement or engineering acceptance')
  target=ROOT/'.loop/runtime/parity-c2-export-binding.json';target.write_text(json.dumps(report,indent=2))
  print(json.dumps(report,indent=2))
  return 0 if all(gates.values()) else 1
if __name__=='__main__':raise SystemExit(main())
