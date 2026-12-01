"""Read-only progress and accuracy observations; never runs inference."""
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.parity_environment import configure,PRIOR_BUILD
from scripts.prepare_native_main import ARCHIVE,digest
build,_=configure()
import numpy as np
sys.path.insert(0,str(PRIOR_BUILD/'structure-analysis/python'))
from tmtools import tm_align
ref=ARCHIVE/'parity-c6-r3-production-a';a=np.load(ref/'prediction.npz');rr=json.loads((ref/'report.json').read_text())
for label in sys.argv[1:]:
  p=build/label/'report.json'
  if not p.exists():print(json.dumps(dict(label=label,state='PREPARING')));continue
  r=json.loads(p.read_text());obs=r.get('sample_observations',[]);accuracy=None
  if obs:
    b=np.load(obs[-1]['arrays_path']);mask=(a['atom_mask'][:,1]*b['atom_mask'][:,1])>0
    seq=''.join(c for c,keep in zip(rr['sequence'],mask) if keep)
    al=tm_align(np.asarray(a['positions'][mask,1],np.float64),np.asarray(b['positions'][mask,1],np.float64),seq,seq)
    accuracy=dict(ca_rmsd_angstrom=float(al.rmsd),ca_coverage=int(mask.sum()),mean_plddt_delta=abs(float(np.mean(a['plddt']))-float(np.mean(b['plddt']))),ptm_delta=abs(float(b['ptm'])-rr['warm_ptm']))
  print(json.dumps(dict(label=label,status=r.get('status','RUNNING'),cold_s=r.get('cold_predict_s'),
    warm_s=[v['predict_s'] for v in r.get('warm_samples',[])],latest_accuracy=accuracy,
    thermals=[(v['thermal_start'],v['thermal_end']) for v in obs],peak_rss_bytes=r.get('peak_rss_bytes'),
    compile_failed=r.get('native_ane_compile_failed_occurrences'),error=r.get('error'))))
