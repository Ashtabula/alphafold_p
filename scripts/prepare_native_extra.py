"""Prepare isolated Stage 2 source and authentic/derived-active component inputs."""
import json
from pathlib import Path
import shutil
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.parity_environment import configure
from scripts.prepare_native_main import ARCHIVE,digest

def main():
  build,_=configure();work=build/'native-extra';work.mkdir(exist_ok=False)
  r=dict(status='FAIL',gates={},scope='One-block Extra component only; no full-model integration',
    storage_before={v:shutil.disk_usage(v)._asdict() for v in ('/',str(build))})
  from scripts.benchmark_macos_gfp_scale import HeartbeatTicker
  ticker=HeartbeatTicker('preparing');ticker.start()
  try:
    import numpy as np
    oracle=ARCHIVE/'parity-c4-extra-oracle';manifest=json.loads((oracle/'manifest.json').read_text());old=json.loads((oracle/'report.json').read_text())
    r['gates']['retained_oracle_hashes']=digest(oracle/'manifest.json')==old['oracle_manifest_sha256'] and all(digest(oracle/n)==h for n,h in manifest.items())
    r['gates']['stage1_pass']=json.loads((ROOT/'.loop/runtime/further-c2-r3-observations.json').read_text())['status']=='PASS'
    binary=build/'native-main/site/coremltools/libcoremlpython.so'
    r['gates']['rank1_identity']=digest(binary)=='e52538f002edef53ac70515d3634065de848c73fe2991cb2d3a001cb6f73701b'
    if not all(r['gates'].values()):raise ValueError('Stage 2 preparation admission failed')
    entry=np.load(oracle/'entry.npz');src=np.load(oracle/'layer-0-msa_opm.npz');target=np.load(oracle/'final-msa_opm.npz')
    np.savez(work/'gfp.npz',msa_act=src['msa'],msa_mask=entry['mask'],pair_act=src['pair'],pair_mask=entry['pmask'],msa_out=target['msa_out'],pair_out=target['pair_out'])
    r['gfp']=dict(rows=5120,active_rows=int(np.any(entry['mask']!=0,axis=1).sum()),origin=str(oracle),manifest_sha256=digest(oracle/'manifest.json'),input_sha256=digest(work/'gfp.npz'))
    # Derive a representative active Extra batch from real retained homologs.
    # The production GFP batch remains untouched; no model benchmark is rerun.
    from alphafold.data import parsers,pipeline
    from alphafold.model import data,macos_coreml as cm
    raw=pipeline.make_msa_features([parsers.parse_a3m((build/'gfp_inputs/uniref.a3m').read_text())])
    tokens=np.asarray(raw['msa']);deletion=np.asarray(raw['deletion_matrix_int'],np.float32);count=len(tokens)
    features=np.concatenate((np.eye(23,dtype=np.float32)[tokens],np.clip(deletion,0,1)[...,None],(np.arctan(deletion/3)*2/np.pi)[...,None]),axis=-1)
    params=data.get_model_haiku_params('model_3_ptm',str(build/'gfp_inputs'))
    emb=params['alphafold/alphafold_iteration/evoformer/extra_msa_activations']
    active=np.array(entry['msa'],dtype=np.float32,copy=True);mask=np.array(entry['mask'],dtype=np.float32,copy=True)
    active[:count]=features@np.asarray(emb['weights'])+np.asarray(emb['bias']);mask[:count]=1
    prefix='alphafold/alphafold_iteration/evoformer/extra_msa_stack';lp=cm._slice_layer_params(params,prefix,0)
    pa={k[len(prefix)+1:]:v for k,v in lp.items() if k.startswith(prefix+'/')}
    from scripts.probe_complete_msa import jax_msa_function
    ticker.stage='parity';start=time.perf_counter()
    row,col,mt,op=map(np.asarray,jax_msa_function(extra=True)(pa,active,mask,np.array(entry['pair'],copy=True)))
    np.savez(work/'active.npz',msa_act=col,msa_mask=mask,pair_act=entry['pair'],pair_mask=entry['pmask'],msa_out=mt,pair_out=op)
    r['active']=dict(rows=5120,active_rows=count,masked_rows=5120-count,oracle_s=time.perf_counter()-start,
      input_sha256=digest(work/'active.npz'),msa_sha256=digest(build/'gfp_inputs/uniref.a3m'),
      derivation='341 unique authentic UniRef homologs embedded with official Extra linear weights; original padded activations and pair input retained; Haiku row/global-column/transition/OPM Layer 0 oracle; derived representative component batch, not the actual all-masked production GFP batch',
      input_tokens_with_gaps=int(np.sum(tokens==21)),all_rows_evaluated=True,compaction=False)
    r['gates']['both_5120_rows']=active.shape==(5120,238,64) and src['msa'].shape==(5120,238,64)
    r['gates']['active_real_rows']=count==341 and int(np.any(mask!=0,axis=1).sum())==341
    r['gates']['all_masked_actual_gfp']=r['gfp']['active_rows']==0
    # Reuse the archived profile, never regenerate a full-model profile.
    profpath=ARCHIVE/'parity-c1-gpu-compact-r3-v2/report.json';pr=json.loads(profpath.read_text());prof=pr.get('separate_runtime_profile',{})
    r['archived_profile']=dict(path=str(profpath),sha256=digest(profpath),blocks=prof.get('blocks'),
      extra_stages={k:v for k,v in prof.get('api_by_model',{}).items() if 'extra' in k},comparison='Historical instrumented profile; noncontemporaneous')
    stage1=json.loads((ROOT/'.loop/runtime/further-c2-r3-observations.json').read_text())
    r['stage1_non_main_residual_s']={k:[s['non_main_residual_s'] for s in b['samples'] if s['temperature']=='warm'] for k,b in stage1['blocks'].items()}
    ticker.stage='preparing'
    shutil.copytree(build/'native-main/source',work/'source');shutil.copytree(build/'native-main/site',work/'site')
    mm=work/'source/coremlpython/CoreMLPython.mm';text=mm.read_text().replace('#include "NativeMainStack.inc"','#include "NativeMainStack.inc"\n#include "NativeExtraChunks.inc"').replace('bindNativeMainStack(m);','bindNativeMainStack(m);\n    bindNativeExtraChunks(m);');mm.write_text(text)
    shutil.copy2(ROOT/'scripts/native_extra_chunks.inc',work/'source/coremlpython/NativeExtraChunks.inc')
    r['modified_hashes']={str(p.relative_to(work/'source')):digest(p) for p in (mm,work/'source/coremlpython/NativeExtraChunks.inc')}
    r['status']='PASS' if all(r['gates'].values()) else 'FAIL'
  except BaseException as exc:
    r['error']=repr(exc)
    import traceback
    r['traceback']=traceback.format_exc()
  finally:
    ticker.stop();r['storage_after']={v:shutil.disk_usage(v)._asdict() for v in ('/',str(build))}
    (work/'source-gate.json').write_text(json.dumps(r,indent=2));print(work/'source-gate.json')
  return 0 if r['status']=='PASS' else 1
if __name__=='__main__':raise SystemExit(main())
