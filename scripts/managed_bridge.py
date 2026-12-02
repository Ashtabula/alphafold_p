"""Build the accepted native bridge source recipe in the owned Python 3.12 environment.

A new local build has its own provenance, hashes and execution smoke test; it is
not the archived, performance-qualified binary. Historical receipt checks stay separate.
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.managed_install import digest, managed_root, save, run

BASE = '428d4b2658dfc44194f27f4f36870751be402ff7'
GIL_FIX = 'a207b1a3452eafe02f2d870f486287834af2c82d'
URL = 'https://github.com/apple/coremltools.git'
ORIGINALS = {'CMakeLists.txt':'5777bac01dee7c73fe82505948829967a3744185','coremlpython/CoreMLPythonArray.mm':'d6374a6aef0b34b92339563f1225cee6b1321f88','coremlpython/CoreMLPythonUtils.mm':'5fd5c678cf767a8384e355e3aa3bdab9ffd017a9','coremlpython/CoreMLPython.mm':'def24c4ca2302f48016e844287d81bf364d5a493'}
INCLUDE_BLOB = '8cb21cf7a385adf80c7ce22d7e2784b97470667a'
FIX_BLOB = '65f41d5c704a8805e389c022b8ecf0ee8ec6bdce'
SCHEMA = 'managed-coremltools-9-native-v1'


def blob(data):
    return hashlib.sha1(('blob '+str(len(data))+'\0').encode()+data).hexdigest()


def replace_once(text, old, new):
    if text.count(old)!=1: raise ValueError('Unexpected pinned source patch anchor: '+old[:100])
    return text.replace(old,new,1)


def owned_build(build):
    build=Path(build).resolve()
    if build != managed_root(ROOT)/'install': raise ValueError('Managed bridge must belong to this source checkout')
    return build


def verify_managed_native(build):
    """Check the current checkout's local build receipt, patched source and binaries."""
    build=owned_build(build); receipt=build/'managed-native.json'; r=json.loads(receipt.read_text())
    if r.get('schema')!=SCHEMA or r.get('base')!=BASE or r.get('gil_fix')!=GIL_FIX or r.get('recipe_sha256')!=digest(Path(__file__)) or r.get('smoke')!='PASS' or r.get('python_minor')!='3.12': raise ValueError('Managed native source/build receipt mismatch')
    include=ROOT/'scripts/native_main_stack.inc'
    if blob(include.read_bytes())!=INCLUDE_BLOB or r.get('include_sha256')!=digest(include): raise ValueError('Native source include mismatch')
    files=r.get('files',{}); required={'native-main/site/coremltools/libcoremlpython.so','cleanroom/venv/lib/python3.12/site-packages/coremltools/libcoremlpython.so','native-main/site/coremltools/models/model.py','native-smoke-stock.json','native-smoke-main.json'}
    if not required.issubset(files): raise ValueError('Missing managed native artifacts')
    for name,sha in files.items():
        p=build/name
        try: p.resolve().relative_to(build)
        except ValueError: raise ValueError('Managed native artifact outside installation: '+name)
        if not p.is_file() or digest(p)!=sha: raise ValueError('Managed native artifact hash mismatch: '+name)
    if r.get('native_sha256')!=files['native-main/site/coremltools/libcoremlpython.so'] or r.get('stock_sha256')!=files['cleanroom/venv/lib/python3.12/site-packages/coremltools/libcoremlpython.so']: raise ValueError('Managed bridge binary identity mismatch')
    for name in ('native-smoke-stock.json','native-smoke-main.json'):
        if json.loads((build/name).read_text()).get('status')!='PASS': raise ValueError('Managed bridge smoke failed')
    return r


def build_bridge(build):
    build=owned_build(build)
    if (build/'managed-native.json').is_file(): verify_managed_native(build); return
    if sys.platform!='darwin' or sys.version_info[:2]!=(3,12) or Path(sys.prefix).resolve()!=(build/'cleanroom/venv').resolve(): raise RuntimeError('Build requires managed macOS ARM64 Python 3.12')
    import numpy as np
    env=os.environ.copy(); work=Path(tempfile.mkdtemp(prefix='bridge-build-',dir=build)); source=work/'source'; source.mkdir(); cmake=Path(sys.prefix)/'bin/cmake'
    def git(*args,capture=False): return run(['git','-C',source,*args],env,capture=capture)
    git('init'); git('fetch','--depth=1',URL,BASE); git('checkout','--detach',BASE)
    if git('rev-parse','HEAD',capture=True).strip()!=BASE: raise ValueError('Unexpected coremltools source commit')
    for name,sha in ORIGINALS.items():
        if blob((source/name).read_bytes())!=sha: raise ValueError('Upstream source mismatch: '+name)
    git('fetch','--depth=1',URL,GIL_FIX)
    fix=git('show',GIL_FIX+':coremlpython/CoreMLPythonArray.mm',capture=True)
    if blob(fix.encode())!=FIX_BLOB: raise ValueError('Upstream GIL fix mismatch')
    include=ROOT/'scripts/native_main_stack.inc'
    if blob(include.read_bytes())!=INCLUDE_BLOB: raise ValueError('Pinned NativeMainStack source mismatch')
    array=source/'coremlpython/CoreMLPythonArray.mm'; utils=source/'coremlpython/CoreMLPythonUtils.mm'; binding=source/'coremlpython/CoreMLPython.mm'; cm=source/'CMakeLists.txt'
    method=fix[fix.index('- (void)dealloc {'):fix.rindex('@end')]; array.write_text(replace_once(array.read_text(),'@end',method+'@end'))
    text=cm.read_text(); start=text.index('  execute_process(',text.index('if (APPLE AND')); end=text.index('  include_directories(',start); text=text[:start]+'  set(NUMPY_INCLUDE "'+np.get_include()+'")\n'+text[end:]
    start=text.index('# Build kmeans-1d'); end=text.index('set(PYTHON_TAG',start); text=text[:start]+text[end:]; start=text.index('find_program(HAS_CCACHE'); end=text.index('add_subdirectory(deps)',start); cm.write_text(text[:start]+text[end:])
    native=work/'native'; configure=[cmake,'-S',source,'-B',native,'-DCMAKE_BUILD_TYPE=Release','-DCMAKE_POLICY_VERSION_MINIMUM=3.5','-DPYTHON_EXECUTABLE='+sys.executable,'-DPYTHON_INCLUDE_DIR='+sysconfig.get_path('include'),'-DCMAKE_OSX_ARCHITECTURES=arm64','-DCMAKE_CXX_FLAGS=-fmodules-cache-path="'+env['CLANG_MODULE_CACHE_PATH']+'"']
    lib=Path(sysconfig.get_config_var('LIBDIR') or '')/(sysconfig.get_config_var('LDLIBRARY') or 'missing')
    if lib.is_file(): configure.append('-DPYTHON_LIBRARY='+str(lib))
    run(configure,env); run([cmake,'--build',native,'--target','coremlpython','-j','4'],env)
    stock=build/'cleanroom/venv/lib/python3.12/site-packages/coremltools'; library=native/'libcoremlpython.dylib'
    if not library.is_file(): raise FileNotFoundError('CMake did not produce stock binding')
    pending=stock/'libcoremlpython.installing.so'; shutil.copy2(library,pending); pending.replace(stock/'libcoremlpython.so'); stock_sha=digest(stock/'libcoremlpython.so'); stock_source={name:digest(source/name) for name in ORIGINALS}
    run([sys.executable,'-B',Path(__file__),'probe-stock',build],env)
    text=array.read_text(); old="else if(kind == 'f' && itemsize == 4) {"; array.write_text(replace_once(text,old,"else if(kind == 'f' && itemsize == 2) {\n        return MLMultiArrayDataTypeFloat16;\n    } "+old))
    text=utils.read_text(); text=replace_once(text,'case MLMultiArrayDataTypeFloat32:\n        case MLMultiArrayDataTypeFloat16:\n            return sizeof(float);','case MLMultiArrayDataTypeFloat16:\n            return sizeof(uint16_t);\n        case MLMultiArrayDataTypeFloat32:\n            return sizeof(float);')
    start=text.index('    if (type == MLMultiArrayDataTypeFloat16) {',text.index('py::object Utils::convertArrayValueToPython')); end=text.index('\n    std::vector<size_t> shape',start); text=text[:start]+text[end:]
    old='            case MLMultiArrayDataTypeFloat32:\n                array = py::array(shape, strides, reinterpret_cast<const float *>(bytes));'; utils.write_text(replace_once(text,old,'            case MLMultiArrayDataTypeFloat16:\n                array = py::array(py::dtype("float16"), shape, strides, bytes);\n                break;\n'+old))
    text=binding.read_text(); idx=text.index('PYBIND11_PLUGIN'); text=text[:idx]+'#include "NativeMainStack.inc"\n\n'+text[idx:]; old='py::class_<Model>(m, "_MLModelProxy")'; binding.write_text(replace_once(text,old,'bindNativeMainStack(m);\n    '+old)); shutil.copyfile(include,source/'coremlpython/NativeMainStack.inc')
    run([cmake,'--build',native,'--target','coremlpython','-j','4'],env)
    # A separate package keeps ordinary stock dtype behavior and custom native half I/O isolated.
    site=build/'native-main/site/coremltools'; site.parent.mkdir(parents=True,exist_ok=True)
    if site.exists():
        # An incomplete earlier build is owned by this install; keep it as failure evidence.
        site.rename(work/'incomplete-coremltools')
    shutil.copytree(stock,site); shutil.copy2(library,site/'libcoremlpython.so')
    model=site/'models/model.py'; old='            if isinstance(v, _np.ndarray) and v.dtype == _np.float16:'; model.write_text(replace_once(model.read_text(),old,'            if False:  # Native bridge accepts float16 directly.'))
    run([sys.executable,'-B',Path(__file__),'probe-main',build],env)
    files={str(p.relative_to(build)):digest(p) for p in [stock/'libcoremlpython.so',site/'libcoremlpython.so',model,build/'native-smoke-stock.json',build/'native-smoke-main.json',*(source/n for n in ORIGINALS),source/'coremlpython/NativeMainStack.inc']}
    save(build/'managed-native.json',{'schema':SCHEMA,'base':BASE,'gil_fix':GIL_FIX,'recipe_sha256':digest(Path(__file__)),'python_minor':'3.12','include_sha256':digest(include),'stock_source_sha256':stock_source,'native_sha256':digest(site/'libcoremlpython.so'),'stock_sha256':stock_sha,'smoke':'PASS','files':files,'qualification':'LOCAL_BUILD_SMOKE_ONLY; biological benchmark required'}); verify_managed_native(build)


def probe(build, native):
    build=owned_build(build)
    if native: sys.path.insert(0,str(build/'native-main/site'))
    import numpy as np
    import coremltools as ct
    from coremltools.converters.mil import Builder as mb, types
    work=Path(tempfile.mkdtemp(prefix='native-probe-',dir=build)); half=np.float16 if native else np.float32; dtype=types.fp16 if native else types.fp32
    def graph(name, shape, index):
        if name=='msa_act':
            @mb.program(input_specs=[mb.TensorSpec(shape=shape,dtype=dtype)],opset_version=ct.target.macOS15)
            def program(msa_act): return mb.add(x=msa_act,y=half(1),name='out')
        else:
            @mb.program(input_specs=[mb.TensorSpec(shape=shape,dtype=dtype)],opset_version=ct.target.macOS15)
            def program(pair_act): return mb.add(x=pair_act,y=half(1),name='out')
        model=ct.convert(program,convert_to='mlprogram',minimum_deployment_target=ct.target.macOS15,inputs=[ct.TensorType(name=name,dtype=half)],outputs=[ct.TensorType(name='out',dtype=half)],compute_precision=ct.precision.FLOAT16 if native else ct.precision.FLOAT32,compute_units=ct.ComputeUnit.CPU_AND_GPU,skip_model_load=True)
        p=work/(str(index)+'.mlpackage'); model.save(str(p)); return ct.models.utils.compile_model(str(p),destination_path=str(work/(str(index)+'.mlmodelc')))
    m=np.ones((2,3,4),half); z=np.ones((3,3,4),half)
    if not native:
        p=graph('msa_act',m.shape,0); model=ct.models.CompiledMLModel(p,compute_units=ct.ComputeUnit.CPU_AND_GPU)
        for _ in range(8): np.testing.assert_array_equal(model.predict({'msa_act':m.copy()})['out'],m+1)
        del model
    else:
        from coremltools.libcoremlpython import _NativeMainStack
        paths=[graph('msa_act',m.shape,0),graph('msa_act',m.shape,1),graph('pair_act',z.shape,2)]
        stack=_NativeMainStack(paths,[[{},{},{}],[{},{},{}]],False,True,False,True); feed=dict(msa_act=m,msa_mask=np.ones(m.shape[:2],np.float32),pair_act=z,pair_mask=np.ones(z.shape[:2],np.float32)); result=stack.predict(feed)
        np.testing.assert_array_equal(result['msa_out'],m+4); np.testing.assert_array_equal(result['pair_out'],z+2)
        if result['msa_out'].dtype!=np.float16 or result['pair_out'].dtype!=np.float16 or result['backing_matches']!=6: raise ValueError('Native output dtype/backing smoke failed')
        try: stack.predict(feed,1)
        except RuntimeError: pass
        else: raise ValueError('Injected native failure did not propagate')
        again=stack.predict(feed); np.testing.assert_array_equal(again['msa_out'],m+4); np.testing.assert_array_equal(again['pair_out'],z+2); np.testing.assert_array_equal(result['msa_out'],m+4); np.testing.assert_array_equal(m,np.ones(m.shape,half)); np.testing.assert_array_equal(z,np.ones(z.shape,half))
    save(build/('native-smoke-main.json' if native else 'native-smoke-stock.json'),{'status':'PASS','kind':'local component smoke; not biological inference','coremltools':ct.__version__,'binary_sha256':digest(Path(ct.__file__).parent/'libcoremlpython.so')})


if __name__=='__main__':
    action, path=sys.argv[1:]; {'build':build_bridge,'probe-stock':lambda p:probe(p,False),'probe-main':lambda p:probe(p,True)}[action](Path(path))
