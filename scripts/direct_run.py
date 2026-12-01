"""Standalone supervised launcher. Child exit status is retained verbatim."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.direct_process import supervise
from scripts.direct_config import load_config
CONFIG=load_config()
BUILD=Path(CONFIG['build'])

def environment():
  env=os.environ.copy()
  env.pop('PYTHONPATH',None)
  env['PYTHONDONTWRITEBYTECODE']='1'
  env['PYTHONPYCACHEPREFIX']=str(BUILD/'pycache')
  for key,name in [('TMPDIR','tmp'),('TMP','tmp'),('TEMP','tmp'),
      ('XDG_CACHE_HOME','cache'),('MPLCONFIGDIR','matplotlib'),
      ('CLANG_MODULE_CACHE_PATH','clang-cache'),('SWIFT_MODULECACHE_PATH','swift-cache')]:
    p=BUILD/name;p.mkdir(parents=True,exist_ok=True);env[key]=str(p)
  env['LOOP_BUILD_ROOT']=str(BUILD)
  return env

def main():
  parser=argparse.ArgumentParser()
  parser.add_argument('--mode',choices=['tests','gfp','verify','cli','compare'],default='gfp')
  parser.add_argument('args',nargs=argparse.REMAINDER)
  args=parser.parse_args()
  extra=args.args[1:] if args.args[:1]==['--'] else args.args
  if args.mode=='tests':
    child=[CONFIG['python'],'-B',str(ROOT/'scripts/direct_tests.py'),*extra]
  elif args.mode=='verify':
    child=[CONFIG['python'],'-B',str(ROOT/'scripts/direct_origins.py')]
  elif args.mode=='cli':
    child=[CONFIG['python'],'-B',str(ROOT/'run_alphafold.py'),*extra]
  elif args.mode=='compare':
    child=[CONFIG['python'],'-B',str(ROOT/'scripts/validate_shape_gfp_regression.py'),*extra]
  else:
    child=[CONFIG['python'],'-B',str(ROOT/'scripts/validate_gfp_cli.py'),
        '--label','direct-'+time.strftime('%Y%m%d-%H%M%S')+'-gfp-cli','--compact-main-msa','--experimental-ane-main-stack',
        '--native-main','--cache-work-dir',str(BUILD/'direct-gfp-cache'),*extra]
  start=time.time()
  logs=BUILD/('supervisor-'+args.mode+'-'+str(time.time_ns()))
  logs.mkdir(parents=True)
  result=supervise(child,ROOT,environment(),logs)
  code=result['returncode']
  result.update(argv=child,cwd=str(ROOT),started=start,finished=time.time(),
      peak_rss_bytes=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
      temporary_paths={k:environment()[k] for k in ('TMPDIR','XDG_CACHE_HOME','CLANG_MODULE_CACHE_PATH','SWIFT_MODULECACHE_PATH')},
      oom_evidence=None,resource_reclassification=False)
  (logs/'execution.json').write_text(json.dumps(result,indent=2))
  print(json.dumps(result,indent=2),flush=True)
  print('Full child streams:',logs,flush=True)
  if code<0:
    # JSON preserves the signed status; Terminal receives 128+signal.
    return 128-code
  return code

if __name__=='__main__':raise SystemExit(main())
