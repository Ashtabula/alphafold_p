"""Set a candidate-independent biological comparison contract from crystals."""
import hashlib
import json
from pathlib import Path
import shutil
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.parity_environment import configure,PRIOR_BUILD

def main():
  build,_=configure();original=PRIOR_BUILD/'structure-analysis';work=build/'structure-analysis';work.mkdir(exist_ok=True)
  sys.path.insert(0,str(original/'python'))
  import numpy as np
  from Bio.PDB import PDBParser
  from Bio.Data.PDBData import protein_letters_3to1
  from tmtools import tm_align
  gate=json.loads((original/'input-gate.json').read_text())
  if gate['status']!='PASS' or not all(gate['gates'].values()):raise ValueError('Reference admission failed')
  arrays={};hashes={}
  for name in ('1EMA','1GFL','1W7S'):
    path=original/(name+'.pdb');sha=hashlib.sha256(path.read_bytes()).hexdigest()
    if not any(s['sha256']==sha and s['url']==f'https://files.rcsb.org/download/{name}.pdb' for s in gate['sources']):raise ValueError('Reference hash mismatch')
    target=work/path.name
    if not target.exists():shutil.copyfile(path,target)
    if hashlib.sha256(target.read_bytes()).hexdigest()!=sha:raise ValueError('Retained reference copy mismatch')
    hashes[name]=sha
    residues=[r for r in PDBParser(QUIET=True).get_structure(name,target)[0]['A'] if r.resname in protein_letters_3to1 and 'CA' in r]
    arrays[name]=(np.asarray([r['CA'].coord for r in residues],float),''.join(protein_letters_3to1[r.resname] for r in residues))
  comparisons={}
  for a,b in [('1EMA','1GFL'),('1EMA','1W7S'),('1GFL','1W7S')]:
    x,s=arrays[a];y,t=arrays[b];v=tm_align(x,y,s,t)
    comparisons[a+'_'+b]=dict(rmsd=v.rmsd,tm_score=v.tm_norm_chain1,aligned=sum(i!='-' and j!='-' for i,j in zip(v.seqxA,v.seqyA)))
  threshold=min(.1,min(v['rmsd'] for v in comparisons.values())/10)
  report=dict(status='PASS',gates=dict(authentic_reference_hashes=True),references_sha256=hashes,crystal_reproducibility=comparisons,
      ca_rmsd_angstrom=threshold,mean_plddt_abs_delta=.1,ptm_abs_delta=.001,
      rationale='CA drift at most 0.1 Angstrom and one tenth the smallest observed inter-crystal aligned RMSD; sub-coordinate biological scale. Mean confidence 0.1/100 and pTM 0.001/1 are conservative confidence-reporting bounds. Fixed before inspecting any stack candidate prediction. Full CA coverage required; intermediate drift reported without fitting an acceptance tolerance.',
      historical_gpu_cold_warm_reproducibility='Cycle 5 observed exact repeatability; zero numerical difference does not set a biologically meaningful tolerance',
      engineering_acceptance='NOT_VERIFIED')
  (ROOT/'.loop/runtime/parity-c6-accuracy-contract.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':main()
