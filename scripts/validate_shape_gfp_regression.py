"""Compare fresh CLI prediction to hash-verified archived GPU controls."""
import argparse,hashlib,json,os,pickle,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.cleanroom_environment import configure, ARCHIVE, digest
def main():
  parser=argparse.ArgumentParser();parser.add_argument('--label',default='shape-c4')
  parser.add_argument('--tests-label')
  args=parser.parse_args()
  build,_=configure()
  import numpy as np
  from Bio.PDB import PDBParser
  if ARCHIVE is None:
    raise ValueError('Archived-control comparison requires control in direct_run.json')
  fresh=build/(args.label+'-gfp-cli');baseline=ARCHIVE/'parity-c7-cli-gpu'
  report=dict(status='FAIL',gates={},comparisons={},reference_hashes={},engineering_acceptance='NOT_VERIFIED')
  r=json.loads((fresh/'report.json').read_text());b=json.loads((baseline/'report.json').read_text())
  baseline_report_hash=digest(baseline/'report.json')
  report['reference_hashes'][str(baseline/'report.json')]=baseline_report_hash
  report['gates']['baseline_report_hash']=baseline_report_hash=='05e1a582a35d0b4b9baae9ee3afe287eba71294025cad404c925248aa907097a'
  if not report['gates']['baseline_report_hash']:raise ValueError('Archived GPU metadata hash mismatch')
  report['gates']['matched_features']=r['processed_features']==b['processed_features'] and r['msa_sha256']==b['msa_sha256']
  report['cli_report_sha256']=digest(fresh/'report.json')
  def read(path):
    chain=next(PDBParser(QUIET=True).get_structure('s',str(path)).get_models())['A']
    residues=[x for x in chain if 'CA' in x]
    return np.array([x['CA'].coord for x in residues],dtype=np.float64),[x.resname for x in residues]
  for kind,expected in [('unrelaxed','0bd149e2f8a53cd1cb194a04afa3227e2fc5df1a35f14daa8648acaeab653a88'),('relaxed','1c2b0dca5c92aa88cc044c327f1f34933da176e363640a9bcba08ce7a07fed7c')]:
    name=kind+'_model_3_ptm_pred_0.pdb';ref=baseline/'gfp'/name;candidate=fresh/'gfp'/name
    h=digest(ref);report['reference_hashes'][str(ref)]=h;report['gates'][kind+'_reference_hash']=h==expected
    if h!=expected:raise ValueError('Archived control hash mismatch')
    x,sx=read(ref);y,sy=read(candidate)
    coverage=len(x)==len(y)==238 and sx==sy
    if not coverage:raise ValueError('Incomplete CA/sequence coverage')
    x-=x.mean(axis=0);y-=y.mean(axis=0);u,_,vt=np.linalg.svd(x.T@y)
    rotation=u@np.diag([1,1,np.linalg.det(u@vt)])@vt
    rmsd=float(np.sqrt(np.mean(np.sum((x@rotation-y)**2,axis=-1))))
    report['comparisons'][kind]=dict(ca_rmsd_angstrom=rmsd,coverage=238,candidate_sha256=digest(candidate))
    report['gates'][kind+'_rmsd']=rmsd<=.03511813
    report['gates'][kind+'_coverage']=coverage
  report['mean_plddt_delta']=abs(r['mean_plddt']-b['mean_plddt']);report['ptm_delta']=abs(r['ptm']-b['ptm'])
  report['gates'].update(mean_plddt_delta=report['mean_plddt_delta']<=.1,ptm_delta=report['ptm_delta']<=.001,
      cli_gates=r['status']=='PASS' and all(r['gates'].values()),
      source_unchanged_during_tests=json.loads((build/'targeted-gate.json').read_text())['gates']['source_unchanged_during_tests'])
  report['status']='PASS' if all(report['gates'].values()) else 'FAIL'
  path=build/(args.label+'-gfp-regression.json');path.write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
  return int(report['status']!='PASS')
if __name__=='__main__':raise SystemExit(main())
