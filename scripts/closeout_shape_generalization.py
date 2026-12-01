"""Source-only closeout evidence; never runs prediction or changes model code."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
BUILD = Path(os.environ['LOOP_BUILD_ROOT'])
PARENT = 'e7716dc712134d82d564d51eab92d75315a41e13'
BRANCH = 'experiment/ane-shape-generalization-20261201'


def sha(path):
  return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
  return json.loads(path.read_text())


def write(path, value):
  path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def git(*args, root=ROOT):
  return subprocess.check_output(['/usr/bin/git', '-C', str(root), *args], text=True).strip()


def frozen():
  baseline = read(BUILD/'test-evidence/shape-c5-final-execution.json')['source_sha256']
  paths = sorted(ROOT.joinpath('alphafold').rglob('*.py')) + [ROOT/'run_alphafold.py']
  current = {str(p.relative_to(ROOT)): sha(p) for p in paths}
  assert current and all(baseline.get(p) == v for p, v in current.items())
  assert set(current) == {p for p in baseline if p.startswith('alphafold/') and p.endswith('.py') or p == 'run_alphafold.py'}
  return current


def prepare():
  source = frozen()
  prior = read(BUILD/'shape-c5-engineering-report.json')
  # Inspect each actual report, preserving failed historical results verbatim.
  evidence = {}
  for name, old in prior['evidence'].items():
    path = BUILD/name
    assert sha(path) == old['sha256'], name
    actual = read(path)
    evidence[name] = dict(path=str(path), sha256=sha(path), report=actual)
  write(BUILD/'shape-c6-prior-evidence.json', evidence)
  guide = (ROOT/'docs/ANE_SHAPE_GENERALIZATION.md').read_text()
  cycle5 = (ROOT/'docs/ANE_SHAPE_GENERALIZATION_CYCLE5.md').read_text()
  anchors = {
    'alphafold/model/macos_coreml.py': ['expected_main_seq', 'main_stack_prepare', 'experimental_ane_main_stack'],
    'alphafold/model/macos_coreml_stack_builder.py': ['def build_stack', 'def _build_specialization', 'graph = build_stage', 'stack.compact_shape', 'stack.compiled_pair_shape'],
    'alphafold/model/macos_coreml_surgical.py': ['def execution_plan', 'def gpu_stack_fallback', 'Compiled stack shape mismatch', 'Invalid native loop output contract', 'def close'],
    'alphafold/model/macos_coreml_shapes.py': ['def allocation_estimate', 'def admit', 'def cache_identity', 'class ShapeStackCache'],
    'alphafold/model/macos_coreml_resources.py': ['class CoreMLResourceError', 'def live_memory', 'def resource_failure'],
    'alphafold/model/macos_coreml_numerics.py': ['class CoreMLNumericalRangeError', 'def require_finite'],
    'alphafold/model/macos_coreml_heterogeneous.py': ['def _triangle_center_norm', 'def build_stage', '_triangle_center_norm('],
    'alphafold/model/model.py': ['expected_main_seq', 'main_stack_heads', 'main_stack_architecture_unsupported'],
    'run_alphafold.py': ["flags.DEFINE_boolean('coreml", 'def run_cli'],
    'scripts/validate_gfp_cli.py': ['input-receipt', 'target-name', 'cache-work-dir'],
    'scripts/run_macos_validation.py': ['source_paths =', 'project_imports_from_current_checkout'],
  }
  inventory = []
  for name, patterns in anchors.items():
    for i, line in enumerate((ROOT/name).read_text().splitlines(), 1):
      if any(p in line for p in patterns):
        inventory.append(f'| `{name}:{i}` | `{line.strip().replace("|", "/")}` |')
  hashes = []
  def hash_fields(value, key=''):
    if isinstance(value, dict):
      for k,v in value.items():
        if k not in ('source_sha256', 'compiled_sha256'):
          hash_fields(v, key+'/'+k)
    elif isinstance(value, list):
      for i,v in enumerate(value): hash_fields(v, key+'/'+str(i))
    elif isinstance(value, str) and len(value)==64 and all(c in '0123456789abcdef' for c in value):
      hashes.append((key,value))
  for name, item in evidence.items():
    hash_fields(item, name)
  # Include the authenticated CASP and second real homolog input provenance.
  for pattern in ('shape-c4-homologs/report.json', 'shape-c*-target*/report.json'):
    for path in BUILD.glob(pattern):
      hash_fields(read(path), str(path.relative_to(BUILD)))
      hashes.append((str(path.relative_to(BUILD)), sha(path)))
  introduction = '''# Main Evoformer shape generalization final engineering record

Gate 4 closeout documentation; overall engineering acceptance is pending independent review.
Cycle 5 model Python bytes are frozen. Local and remote closeout results are recorded in
`shape-c6-engineering-report.json` under the task-local LOOP_BUILD_ROOT. This document
is published before those operations; it does not assert that publication or remote tests passed.

The source starts directly from accepted private parent
`e7716dc712134d82d564d51eab92d75315a41e13`. Publication uses a new private
`experiment/ane-shape-generalization-20261201` branch. Main and the accepted branch
are preserved. The public source repository is provenance only.

## Removed fixed-shape dependencies and current source anchors

The old preparation `(N,M,layers)==(238,512,48)` eligibility is replaced by actual
feature/configuration dimensions and architecture checks. The old builder
`build_stage(342,238,...)` now takes the actual K/N and architecture weights.
The old default compact `(342,238,256)`, fixed plan length 342, fixed MSA
`(238,256)` and Pair `(238,238,128)` checks now validate specialization metadata.
Main depth is never forced to 512 by the implementation. Layer count, channels,
outer channels and heads derive from supported configuration and weights.
The preserved native bridge reads model dimensions/strides rather than protein
identifiers; two-slot nonaliasing, backing handoff and error drain are validated
by the retained native tests. Shape changes dispatch through separate cache entries.
Fallback for compatible non-resource/non-numerical errors replays the full original
input transaction, never partial native output. Requested missing/wrong native
bridge is explicit failure, never accepted ANE execution.

| Source location | Current implementation anchor |
| --- | --- |
'''
  protocol = '''
## Final API and reproducibility

`RunModel(..., use_coreml=True, coreml_experimental_ane_main_stack=True,
coreml_experimental_native_main=True, coreml_compact_main_msa=True)` selects
the experimental route; the compaction option can be omitted. CLI counterparts
are `--use_coreml`, `--coreml_experimental_ane_main_stack`,
`--coreml_experimental_native_main`, optional `--coreml_compact_main_msa`,
`--coreml_precision`, `--coreml_compute_units`, and `--coreml_work_dir`.
The separate `--coreml_experimental_fp16_bridge` flag also defaults OFF.
The native route uses the preserved Rank 1 bridge; default stock FP32/GPU behavior
is preserved. Model_3_ptm is biologically validated; compatible monomer architecture
dimensions are derived, but other variants are not advertised as biologically validated.
Templates, multimer and `outer_product_mean.first` are excluded from this experimental
stack; ordinary supported AlphaFold routes remain available. Extra MSA NO-GO is retained.

Use `scripts/validate_gfp_cli.py --input-receipt <homolog-report>
--target-name <accession> --cache-work-dir <task-local-cache>` for retained real-MSA
validation. Full regression is `scripts/run_macos_validation.py --retained-environment
--label <unique-label>`, using the authorized project Python and checked host helper.
The environment reuses retained scientific dependencies, not project imports.
Fresh remote tests verify import origins, source immutability, all published hashes,
remote commit equality and clean Git state before a runtime-only chemical data link.
That data is SHA256 `24510899eeb49167cffedec8fa45363a4d08279c0c637a403b452f7d0ac09451`;
it is not committed. Weights, bridge, biological data and compiled products are not published.

Tests cover non-GFP/odd N, varying M/K, no compaction, all-masked and nonuniform
padding, cache collision/shape switching, bridge errors, resource admission and full
transactional fallback. Synthetic tests establish component properties, not biological
benchmarks. No mandatory tiling or hardware-fit optimization was added.

All explicit outputs/cache/temp use LOOP_BUILD_ROOT inside this checkout. Core ML
may create Apple-managed internal compilation/loading paths outside that root;
actual paths where exposed are in model records (`apple_managed_compiled_path`).
They cannot all be redirected or observed. Storage before/after is in each execution
receipt; no automatic cleanup or preserved-artifact deletion occurs.

## Exact artifact identities

Preserved bridge SHA256: `e52538f002edef53ac70515d3634065de848c73fe2991cb2d3a001cb6f73701b`.
Official model_3_ptm weights SHA256: `b53a724294cdd46a45d530b306bced8e429ffee74a4f9a2a897551b30966c415`.
The following inventory is extracted from retained report bytes, including sequence,
MSA and prediction provenance fields. Full path-bearing reports remain task-local.

| Artifact / report field | SHA256 |
| --- | --- |
'''
  text = introduction+'\n'.join(inventory)+'\n\n## Shape, cache and error contracts\n\n'+guide.split('\n',1)[1]
  text += '\n\n## Verified numerical, biological, performance and capacity evidence\n\n'+cycle5.split('\n',1)[1]
  text += protocol+'\n'.join(f'| `{k}` | `{v}` |' for k,v in sorted(set(hashes)))+'\n'
  (ROOT/'docs/ANE_SHAPE_GENERALIZATION_FINAL.md').write_text(text)
  guide = guide.replace('This is an in-progress source generalization, **not accepted general ANE support**.',
      'The implementation and biological evidence are documented in [the final engineering record](ANE_SHAPE_GENERALIZATION_FINAL.md). **Overall acceptance requires independent review**.')
  (ROOT/'docs/ANE_SHAPE_GENERALIZATION.md').write_text(guide)
  write(BUILD/'shape-c6-frozen-source.json', dict(status='PASS', gates=dict(production_identical_to_cycle5=True), source_sha256=source))
  print(json.dumps(dict(frozen_files=len(source), prior_reports=len(evidence), hash_fields=len(hashes))))


def request():
  frozen()
  gate = read(BUILD/'test-evidence/shape-c6-local-gate.json')
  assert gate['status']=='PASS' and all(gate['gates'].values())
  assert git('rev-parse','HEAD')==PARENT
  paths = set(git('diff','--name-only',PARENT).splitlines())
  paths.update(git('ls-files','--others','--exclude-standard').splitlines())
  selected = {}
  for name in sorted(paths):
    p = Path(name)
    allowed = (p.parent == Path('alphafold/model') and p.suffix=='.py' or
        name=='run_alphafold.py' or p.parent==Path('scripts') and p.suffix=='.py' or
        p.parent==Path('docs') and p.name.startswith('ANE_SHAPE_GENERALIZATION') and p.suffix=='.md')
    if allowed:
      assert not (ROOT/p).is_symlink()
      selected[name]=sha(ROOT/p)
  assert selected
  write(BUILD/'shape-c6-source-request.json', dict(version=1,branch=BRANCH,
      message='Generalize experimental Main Evoformer shapes and stabilize triangle numerics',files=selected))
  write(BUILD/'shape-c6-publication-manifest.json', dict(status='PASS',gates=dict(
      source_only=True,production_identical_to_cycle5=True,local_regression=True),
      parent_sha=PARENT,branch=BRANCH,files=selected,excluded=sorted(paths-set(selected))))
  print(json.dumps(dict(selected_files=len(selected),excluded=sorted(paths-set(selected)))))


def verify_clone(path):
  manifest=read(BUILD/'shape-c6-publication-manifest.json')
  commit=git('rev-parse',BRANCH)
  assert git('rev-parse',BRANCH+'^')==PARENT
  assert git('rev-parse','HEAD',root=path)==commit
  assert git('status','--porcelain',root=path)==''
  assert all(sha(path/n)==v for n,v in manifest['files'].items())
  chemical=ROOT/'alphafold/common/stereo_chemical_props.txt'
  assert sha(chemical)=='24510899eeb49167cffedec8fa45363a4d08279c0c637a403b452f7d0ac09451'
  dest=path/'alphafold/common/stereo_chemical_props.txt'
  assert not dest.exists()
  dest.symlink_to(chemical.resolve())
  write(BUILD/'shape-c6-clone-source-gate.json',dict(status='PASS',gates=dict(
      clean_before_testdata=True,published_files_identical=True,head_matches_commit=True,
      parent_matches_accepted=True,runtime_only_testdata_hash=True),
      fresh_clone_head_sha=commit,clone=str(path),files=manifest['files']))
  print(json.dumps(dict(clone=str(path),commit_sha=commit)))


def report(push_receipt):
  source=frozen()
  publication=read(push_receipt)
  manifest=read(BUILD/'shape-c6-publication-manifest.json')
  clone=read(BUILD/'shape-c6-clone-source-gate.json')
  local=read(BUILD/'test-evidence/shape-c6-local-gate.json')
  remote=read(BUILD/'test-evidence/shape-c6-remote-cleanroom-gate.json')
  tested=read(BUILD/'test-evidence/shape-c6-remote-cleanroom-execution.json')['source_sha256']
  local_tested=read(BUILD/'test-evidence/shape-c6-local-execution.json')['source_sha256']
  commit=git('rev-parse',BRANCH)
  gates=dict(local_regression=local['status']=='PASS' and all(local['gates'].values()),
      remote_regression=remote['status']=='PASS' and all(remote['gates'].values()),
      matching_test_counts=(local['tests'],local['skipped'])==(remote['tests'],remote['skipped']),
      source_matches_tested_bytes=all(tested.get(n)==v==local_tested.get(n) for n,v in source.items()),
      published_files_identical=all(tested.get(n)==v for n,v in manifest['files'].items() if n.endswith('.py')),
      remote_commit_identity=publication['remote_readback_sha']==clone['fresh_clone_head_sha']==commit,
      accepted_parent_preserved=git('rev-parse',BRANCH+'^')==PARENT,
      original_head_preserved=git('rev-parse','HEAD')==PARENT,
      source_hygiene=all(not n.startswith('.loop/') and n!='alphafold/common/stereo_chemical_props.txt' for n in manifest['files']))
  records={}
  for pattern in ('shape-c*-engineering-report.json','test-evidence/shape-c6-*.json','shape-c6-*-gate.json','shape-c6-prior-evidence.json','shape-c6-publication-manifest.json'):
    for p in BUILD.glob(pattern):
      if p.name!='shape-c6-engineering-report.json':
        records[str(p.relative_to(BUILD))]=dict(path=str(p),sha256=sha(p))
  history=[]
  for cycle in range(1,6):
    for kind in ('report','direction','decision'):
      p=ROOT/'.loop'/f'.chatgpt-alphafold-ane-shape-generalization-20261201-cycle-{cycle}-{kind}.json'
      history.append(dict(path=str(p),sha256=sha(p)))
  out=dict(cycle=6,status='PASS' if all(gates.values()) else 'FAIL',gates=gates,
      acceptance_gate_4='PASS' if all(gates.values()) else 'FAIL',
      engineering_acceptance='NOT_ESTABLISHED; independent review required',
      authority_sha256='42bdfc29155ddb39fb87ed0bdc5588b19a0e4b76e580c457cb92b7a8312a4dbe',
      repository='Ashtabula/alphafold_p',branch=BRANCH,commit_sha=commit,parent_sha=PARENT,
      remote_readback_sha=publication['remote_readback_sha'],fresh_clone_head_sha=clone['fresh_clone_head_sha'],
      push_receipt=dict(path=str(push_receipt),sha256=sha(push_receipt)),
      source_matches_tested_bytes=gates['source_matches_tested_bytes'],production_source_sha256=source,
      evidence=records,cycle_1_5_authority_and_review_records=history,
      retained_failure_history=read(BUILD/'shape-c5-engineering-report.json')['failure_history_retained'],
      biological_evidence='Cycle 5 unchanged production bytes; GFP and two real non-GFP r3 results retained without rerun.',
      not_run=dict(P04406='NOT_RUN_CAPACITY',T1079='NOT_RUN_CAPACITY',T1061='NOT_RUN',T1044='NOT_RUN'),
      unresolved_component_discrepancy='Finite N238 synthetic NE-vs-GPU16 exceeds prior .0005 reference; not claimed passing that threshold.',
      actual_ane_utilization='UNMEASURED',native_internal_fallback='UNMEASURED',energy='UNMEASURED',
      explicit_storage='LOOP_BUILD_ROOT; sanctioned scoped Git remote clone under task/.loop/runtime/remote-cleanroom',
      apple_managed_paths='Retained per-model actual path observations; compiler-internal writes not all observable or redirectable.',
      lifecycle='All closeout processes awaited; no signal, rebuild, prediction or cleanup requested.',
      drift_concerns='No production changes, new benchmark or scope expansion; remote regression advances final unmet gate.')
  write(BUILD/'shape-c6-engineering-report.json',out)
  print(json.dumps(dict(status=out['status'],gates=gates,commit_sha=commit,report=str(BUILD/'shape-c6-engineering-report.json'))))
  assert all(gates.values())


if __name__=='__main__':
  parser=argparse.ArgumentParser()
  parser.add_argument('action',choices=['prepare','request','verify-clone','report'])
  parser.add_argument('--clone',type=Path)
  parser.add_argument('--push-receipt',type=Path)
  args=parser.parse_args()
  if args.action=='prepare':prepare()
  elif args.action=='request':request()
  elif args.action=='verify-clone':verify_clone(args.clone)
  else:report(args.push_receipt)
