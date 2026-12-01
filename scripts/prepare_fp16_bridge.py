"""Prepare a task-local opt-in fp16 bridge from retained Apple 9.0 source.

The retained dependency installation is never modified. Source hashes and
native build receipts are separate from numerical/engineering acceptance.
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.parity_environment import configure,PRIOR_BUILD


def main():
  build,site=configure();work=build/'parity-c5-fp16-bridge';work.mkdir(exist_ok=False)
  prior=PRIOR_BUILD/'coreml-binding-repair-corrected'
  gate=json.loads((prior/'source-gate.json').read_text());source=Path(gate['source'])
  sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
  if not all(gate['gates'].values()):raise ValueError('Retained source gate failed')
  for name,key in [('coremlpython/CoreMLPythonArray.mm','patched_array_sha256'),('CMakeLists.txt','patched_cmake_sha256')]:
    if sha(source/name)!=gate[key]:raise ValueError('Retained source changed')
  target=work/'source';shutil.copytree(source,target)
  originals={name:sha(target/name) for name in ('coremlpython/CoreMLPythonArray.mm','coremlpython/CoreMLPythonUtils.mm','CMakeLists.txt')}
  array=target/'coremlpython/CoreMLPythonArray.mm';text=array.read_text()
  old="else if(kind == 'f' && itemsize == 4) {"
  assert text.count(old)==1
  text=text.replace(old,"else if(kind == 'f' && itemsize == 2) {\n        return MLMultiArrayDataTypeFloat16;\n    } "+old)
  array.write_text(text)
  utils=target/'coremlpython/CoreMLPythonUtils.mm';text=utils.read_text()
  text=text.replace('case MLMultiArrayDataTypeFloat32:\n        case MLMultiArrayDataTypeFloat16:\n            return sizeof(float);',
      'case MLMultiArrayDataTypeFloat16:\n            return sizeof(uint16_t);\n        case MLMultiArrayDataTypeFloat32:\n            return sizeof(float);')
  start=text.index('    if (type == MLMultiArrayDataTypeFloat16) {',text.index('py::object Utils::convertArrayValueToPython'))
  end=text.index('\n    std::vector<size_t> shape',start)
  text=text[:start]+text[end:]
  old='            case MLMultiArrayDataTypeFloat32:\n                array = py::array(shape, strides, reinterpret_cast<const float *>(bytes));'
  assert text.count(old)==1
  text=text.replace(old,'            case MLMultiArrayDataTypeFloat16:\n                array = py::array(py::dtype("float16"), shape, strides, bytes);\n                break;\n'+old)
  utils.write_text(text)
  cmake=target/'CMakeLists.txt';text=cmake.read_text()
  text=text.replace(str(PRIOR_BUILD/'tmp'),str(build/'tmp'));cmake.write_text(text)
  package=work/'site/coremltools';shutil.copytree(site/'coremltools',package)
  model=package/'models/model.py';text=model.read_text()
  old='            if isinstance(v, _np.ndarray) and v.dtype == _np.float16:'
  assert text.count(old)==1
  # The task-local native bridge now accepts fp16 directly. Preserve all other validation.
  text=text.replace(old,'            if False:  # task-local native fp16 support; keep original branch unreachable')
  model.write_text(text)
  gates=dict(retained_source_verified=True,ownership_gil_fix_preserved='py::gil_scoped_acquire gil;' in array.read_text(),
      native_half_input='itemsize == 2' in array.read_text(),native_half_output='py::dtype("float16")' in utils.read_text(),
      no_original_dependency_mutation=True)
  report=dict(status='PASS' if all(gates.values()) else 'FAIL',gates=gates,source=str(target),
      package=str(package),retained_source_gate=gate,original_hashes=originals,
      modified_hashes={name:sha(target/name) for name in originals},
      storage_after={v:shutil.disk_usage(v)._asdict() for v in ('/',str(build))},engineering_acceptance='NOT_VERIFIED')
  (work/'source-gate.json').write_text(json.dumps(report,indent=2));print(work/'source-gate.json')

if __name__=='__main__':main()
