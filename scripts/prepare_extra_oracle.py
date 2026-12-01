"""Authentic Extra Layer 0 Haiku oracle; no compaction of any of 5120 rows."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.parity_environment import configure

def main():
  p=argparse.ArgumentParser();p.add_argument('--capture',required=True);p.add_argument('--label',required=True);a=p.parse_args()
  build,_=configure()
  import numpy as np
  from alphafold.model import data,macos_coreml as cm
  from scripts.probe_complete_msa import jax_msa_function
  from scripts.benchmark_macos_gfp_scale import HeartbeatTicker,parity_metrics
  capture=Path(a.capture);work=build/a.label;work.mkdir(exist_ok=False)
  ticker=HeartbeatTicker('preparing');ticker.start()
  try:
    x=np.load(capture/'first-extra-msa-tensors.npz');src=json.loads((capture/'report.json').read_text())
    m,mask,z,pmask=[np.array(x[k],copy=True) for k in ('msa_act','msa_mask','pair_act','pair_mask')]
    prefix='alphafold/alphafold_iteration/evoformer/extra_msa_stack'
    gates=dict(authentic_shape=m.shape==(5120,238,64),
        authentic_msa=src['msa_sha256']=='880127b1a72e0b1752a0f5b89da7e3106301870e9bdde397eca3a8c57af8de94',
        seed=src['seed']==42,model=src['model']=='model_3_ptm')
    if not all(gates.values()):raise ValueError(gates)
    params=data.get_model_haiku_params('model_3_ptm',str(build/'gfp_inputs'));lp=cm._slice_layer_params(params,prefix,0)
    pa={k[len(prefix)+1:]:v for k,v in lp.items() if k.startswith(prefix+'/')}
    ticker.stage='parity';start=time.perf_counter()
    row,col,mt,op=map(np.asarray,jax_msa_function(extra=True)(pa,m,mask,z))
    np.savez(work/'entry.npz',msa=m,pair=z,mask=mask,pmask=pmask)
    for stage,mi,out in [('row',m,row),('col',row,col),('msa_opm',col,op)]:
      np.savez(work/f'layer-0-{stage}.npz',msa=mi,pair=z,out=out)
    np.savez(work/'final-msa_opm.npz',msa_out=mt,pair_out=op)
    sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
    manifest={f.name:sha(f) for f in work.glob('*.npz')};(work/'manifest.json').write_text(json.dumps(manifest,indent=2))
    result=dict(status='PASS',gates=gates,scope='Authentic Extra Layer 0 input and Haiku oracle admission only',
        preparation_s=time.perf_counter()-start,capture=str(capture),capture_sha256=sha(capture/'first-extra-msa-tensors.npz'),
        capture_report_sha256=sha(capture/'report.json'),oracle_manifest_sha256=sha(work/'manifest.json'),
        rows=5120,masked_rows=int(np.sum(np.all(mask==0,axis=1))),compaction=False)
    (work/'report.json').write_text(json.dumps(result,indent=2));print(work/'report.json')
  finally:ticker.stop()

if __name__=='__main__':main()
