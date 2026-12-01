"""Matched full-sequence structural comparisons with fixed tolerances.

TM scores use the full identical residue mapping and RMSD-optimal rigid fit;
they are explicitly lower bounds on the globally optimized TM-score.
"""
import argparse,json,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.parity_environment import configure
from scripts.prepare_native_main import digest

def main():
  parser=argparse.ArgumentParser();parser.add_argument('--reference',required=True)
  parser.add_argument('--candidate',required=True);parser.add_argument('--label',required=True);a=parser.parse_args()
  build,_=configure()
  import numpy as np
  from Bio.PDB import PDBParser
  ref=build/a.reference;candidate=build/a.candidate
  rr=json.loads((ref/'report.json').read_text());cr=json.loads((candidate/'report.json').read_text())
  target=rr['target_name'];n=rr['sequence_length']
  report=dict(status='FAIL',gates={},comparisons={},reference_sha256=digest(ref/'report.json'),
      candidate_sha256=digest(candidate/'report.json'),
      predeclared_tolerances=dict(unrelaxed_rmsd=.10,relaxed_rmsd=.20,tm_score_lower_bound=.995,mean_plddt=.15,ptm=.002),
      tm_score_method='All identical residue indices, Kabsch fit. Lower bound on globally optimized TM-score; no exact maximum claim.')
  report['gates'].update(complete_cli_reports=all(r['status']=='PASS' and all(r['gates'].values()) for r in (rr,cr)),
      matched_features=rr['processed_features']==cr['processed_features'] and rr['msa_sha256']==cr['msa_sha256'],
      matched_model_weights=rr['weights_sha256']==cr['weights_sha256'],target=cr['target_name']==target and cr['sequence_length']==n)
  for kind,tolerance in [('unrelaxed',.1),('relaxed',.2)]:
    arrays=[];sequences=[]
    for path in (ref,candidate):
      p=path/target/(kind+'_model_3_ptm_pred_0.pdb')
      chain=next(PDBParser(QUIET=True).get_structure('s',str(p)).get_models())['A']
      residues=[x for x in chain if 'CA' in x]
      arrays.append(np.array([x['CA'].coord for x in residues],dtype=np.float64))
      sequences.append([x.resname for x in residues])
    x,y=arrays;coverage=len(x)==len(y)==n and sequences[0]==sequences[1]
    if not coverage:raise ValueError('Incomplete matched residue coverage')
    x=x-x.mean(axis=0);y=y-y.mean(axis=0);u,_,vt=np.linalg.svd(x.T@y)
    rotation=u@np.diag([1,1,np.linalg.det(u@vt)])@vt
    d2=np.sum((x@rotation-y)**2,axis=-1);rmsd=float(np.sqrt(np.mean(d2)))
    d0=max(.5,1.24*np.cbrt(n-15)-1.8);tm=float(np.mean(1/(1+d2/d0**2)))
    report['comparisons'][kind]=dict(coverage=n,ca_rmsd_angstrom=rmsd,tm_score_lower_bound=tm)
    report['gates'][kind+'_rmsd']=rmsd<=tolerance
    report['gates'][kind+'_tm_lower_bound']=tm>=.995
  report['mean_plddt_delta']=abs(rr['mean_plddt']-cr['mean_plddt']);report['ptm_delta']=abs(rr['ptm']-cr['ptm'])
  report['gates'].update(mean_plddt_delta=report['mean_plddt_delta']<=.15,ptm_delta=report['ptm_delta']<=.002)
  report['status']='PASS' if all(report['gates'].values()) else 'FAIL'
  path=build/(a.label+'.json');path.write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
  return int(report['status']!='PASS')
if __name__=='__main__':raise SystemExit(main())
