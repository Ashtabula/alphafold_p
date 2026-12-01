"""TM-align crystal comparison and explicitly limited DSSP-like bridge analysis.

Bridge donor/acceptor orientation follows PDB-REDO/dssp TestBridge; this is
not the complete DSSP ladder/bulge/secondary-structure assignment program.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys


def bridge_kind(hb, i, j):
  # hb[donor, acceptor]. Parallel conditions use opposite neighbors, rather
  # than the erroneous same-direction/symmetric index pairing.
  if ((hb[i + 1, j] and hb[j, i - 1]) or
      (hb[j + 1, i] and hb[i, j - 1])):
    return 'parallel'
  if ((hb[i + 1, j - 1] and hb[j + 1, i - 1]) or
      (hb[j, i] and hb[i, j])):
    return 'antiparallel'
  return None


def backbone_bridges(residues):
  import numpy as np
  n = len(residues)
  atom = lambda name: np.array([r[name].coord for r in residues], dtype=float)
  N, C, O, CA = [atom(k) for k in ('N', 'C', 'O', 'CA')]
  H = N.copy()
  connected = np.linalg.norm(C[:-1] - N[1:], axis=1) < 2.5
  for i in range(1, n):
    if connected[i - 1] and residues[i].resname != 'PRO':
      v = C[i - 1] - O[i - 1]
      H[i] += v / np.linalg.norm(v)
  dist = lambda a, b: np.linalg.norm(a[:, None] - b[None], axis=-1)
  ho, hc, nc, no = dist(H, O), dist(H, C), dist(N, C), dist(N, O)
  with np.errstate(divide='ignore', invalid='ignore'):
    energy = -27.888 * (1 / ho - 1 / hc + 1 / nc - 1 / no)
  energy = np.maximum(-9.9, np.round(energy, 3))
  energy[np.minimum.reduce([ho, hc, nc, no]) < 0.5] = -9.9
  for i in range(n):
    energy[i, i] = 0
    if i > 0:
      energy[i, i - 1] = 0
    if residues[i].resname == 'PRO':
      energy[i] = 0
  energy[dist(CA, CA) >= 9.0] = 0
  # Match DSSP's two best acceptors per donor, not every energy under cutoff.
  hb = np.zeros((n, n), bool)
  for i in range(n):
    for j in np.argsort(energy[i])[:2]:
      hb[i, j] = energy[i, j] < -0.5
  bridges = []
  for i in range(1, n - 1):
    for j in range(i + 3, n - 1):
      if all(connected[k] for k in (i - 1, i, j - 1, j)):
        kind = bridge_kind(hb, i, j)
        if kind:
          bridges.append((i, j, kind))
  members = sorted({i for a, b, _ in bridges for i in (a, b)})
  groups = []
  for i in members:
    if not groups or i - groups[-1][-1] > 2:
      groups.append([i])
    else:
      groups[-1].append(i)
  groups = [g for g in groups if len(g) >= 2]
  membership = {i: k for k, g in enumerate(groups) for i in g}
  edges = sorted({tuple(sorted((membership[i], membership[j]))) for i, j, _ in bridges
                  if i in membership and j in membership and membership[i] != membership[j]})
  adjacency = {i: set() for i in range(len(groups))}
  for a, b in edges:
    adjacency[a].add(b)
    adjacency[b].add(a)
  visited, todo = set(), [0] if groups else []
  while todo:
    i = todo.pop()
    if i not in visited:
      visited.add(i)
      todo.extend(adjacency[i] - visited)
  return dict(method='DSSP-like energy and TestBridge; bridge-contiguous grouping with gaps <=2',
      full_dssp_assignment=False, bridge_count=len(bridges),
      parallel_bridges=sum(k == 'parallel' for _, _, k in bridges),
      antiparallel_bridges=sum(k == 'antiparallel' for _, _, k in bridges),
      strand_residue_ranges=[[int(residues[g[0]].id[1]), int(residues[g[-1]].id[1])] for g in groups],
      strand_count=len(groups), strand_graph_edges=edges,
      strand_graph_degrees={k: len(v) for k, v in adjacency.items()},
      closed_11_cycle=len(groups) == 11 and len(visited) == 11 and
          all(len(v) == 2 for v in adjacency.values()))


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument('--label', default='structure-report')
  parser.add_argument('predictions', nargs='+')
  args = parser.parse_args()
  work = Path(os.environ['LOOP_BUILD_ROOT']) / 'structure-analysis'
  sys.path.insert(0, str(work / 'python'))
  import numpy as np
  from Bio.PDB import PDBParser
  from Bio.Data.PDBData import protein_letters_3to1
  from tmtools import tm_align
  residue_codes = {**protein_letters_3to1, 'MSE': 'M'}
  def read(path):
    chain = next(PDBParser(QUIET=True).get_structure('s', path).get_models())['A']
    residues = [r for r in chain if 'CA' in r and r.resname in residue_codes]
    sequence = ''.join(residue_codes[r.resname] for r in residues)
    return residues, np.asarray([r['CA'].coord for r in residues], dtype=float), sequence
  report = dict(engineering_acceptance='NOT_VERIFIED', references={}, predictions={})
  for pdb in ('1GFL', '1W7S', '1EMA'):
    path = work / (pdb + '.pdb')
    report['references'][pdb] = dict(url=f'https://files.rcsb.org/download/{pdb}.pdb',
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        residue_policy='chain A standard amino acids and MSE mapped to M with CA; CRO and missing residues excluded')
  for name in args.predictions:
    path = Path(name)
    residues, xyz, sequence = read(path)
    comparisons = {}
    for pdb in report['references']:
      ref_res, ref_xyz, ref_seq = read(work / (pdb + '.pdb'))
      aligned = tm_align(xyz, ref_xyz, sequence, ref_seq)
      pairs = sum(a != '-' and b != '-' for a, b in zip(aligned.seqxA, aligned.seqyA))
      identical = sum(a == b and a != '-' for a, b in zip(aligned.seqxA, aligned.seqyA))
      comparisons[pdb] = dict(ca_rmsd_angstrom=float(aligned.rmsd),
          tm_normalized_prediction=float(aligned.tm_norm_chain1),
          tm_normalized_reference=float(aligned.tm_norm_chain2),
          prediction_residues=len(xyz), reference_residues=len(ref_xyz), aligned_residues=pairs,
          prediction_alignment_coverage=pairs / len(xyz), reference_alignment_coverage=pairs / len(ref_xyz),
          aligned_sequence_identity=identical / pairs,
          alignment_prediction=aligned.seqxA, alignment_reference=aligned.seqyA)
    backbone = [r for r in residues if all(k in r for k in ('N', 'C', 'O', 'CA'))]
    report['predictions'][str(path)] = dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        comparisons=comparisons, beta_analysis=backbone_bridges(backbone))
  (work / (args.label + '.json')).write_text(json.dumps(report, indent=2))
  print(json.dumps(report, indent=2))


if __name__ == '__main__':
  main()
