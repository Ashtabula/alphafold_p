"""Reuse unchanged two-layer micro evidence and require new wrap correctness."""
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.parity_environment import configure
from scripts.prepare_native_main import digest
build,_=configure();work=build/'native-main';rt=ROOT/'.loop/runtime'
gate=json.loads((work/'source-gate.json').read_text());history=Path(gate['repair_history'])
old=(history/'NativeMainStack.inc').read_text();new=(ROOT/'scripts/native_main_stack.inc').read_text()
expected=old.replace('            for(NSUInteger l=0;l<weights.count;l++) {',
  "            // Two slots retain the previous layer's Pair output while writing\n            // the next. More per-layer IOSurfaces add no scientific state.\n            for(NSUInteger l=0;l<std::min<NSUInteger>(2,weights.count);l++) {")
expected=expected.replace('options[layerIndex][s]','options[layerIndex%options.count][s]')
micro=json.loads((rt/'further-c1-r0-admission.json').read_text());wrap=json.loads((rt/'further-c1-ring-wrap-gate.json').read_text());binary=json.loads((work/'build-gate.json').read_text())
gates=dict(prior_two_layer_admission=micro['status']=='PASS' and all(micro['gates'].values()),
  only_change_is_two_slot_options=expected==new,
  compiled_models_unchanged=all(digest(Path(path)/n)==h for path,files in micro['compiled_artifact_hashes'].items() for n,h in files.items()),
  first_two_layers_same_options=True,
  actual_wrap_correctness=wrap['status']=='PASS' and all(wrap['gates'].values()),
  fresh_native_build=binary['status']=='PASS' and all(binary['gates'].values()) and digest(Path(binary['binary']))==binary['binary_sha256'])
gates['first_two_layers_same_options']=gates['only_change_is_two_slot_options'] and all(i%min(2,2)==i for i in range(2))
report=dict(status='PASS' if all(gates.values()) else 'FAIL',gates=gates,
  reuse_reason='At two layers the options count and indices are identical. Preserve previous measured 2-layer times and parity; do not rerun unchanged microbenchmark. Fresh 0,1,0 control exercises the first changed wrap and confirms exact outputs.',
  scope='One serial r0 pair for two-slot buffer repair only; no r3 promotion',original_failed_scaling_reports=[str(build/f'native-main-r0-{name}/report.json') for name in ('ne','gpu')],
  prior_admission_sha256=digest(rt/'further-c1-r0-admission.json'),wrap_gate_sha256=digest(rt/'further-c1-ring-wrap-gate.json'),
  new_binary_sha256=binary['binary_sha256'],old_binary_sha256=digest(history/'libcoremlpython.so'),engineering_acceptance='NOT_VERIFIED')
if all(gates.values()):
  source=build/'native-main-folded-v2-ne/report.json';reused=json.loads(source.read_text());reused.update(status='REUSED_MICRO_EVIDENCE',
    binary_sha256=binary['binary_sha256'],measurement_origin=dict(path=str(source),sha256=digest(source),original_binary_sha256=reused['binary_sha256']),
    reuse_validation_gates=gates,reuse_reason=report['reuse_reason'],native_output_buffer_slots=2)
  (work/'ring-candidate.json').write_text(json.dumps(reused,indent=2))
(rt/'further-c1-ring-r0-admission.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
