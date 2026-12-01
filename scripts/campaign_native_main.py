"""Serial bounded Rank-1 variants and exact candidate GPU ablations."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.parity_environment import configure
def main():
  p=argparse.ArgumentParser();p.add_argument('--receipt',required=True);p.add_argument('--phase',choices=['initial','refined'],default='initial');a=p.parse_args();build,_=configure()
  work=build/'native-main';prefix=['/opt/homebrew/opt/python@3.12/bin/python3.12','-I','/Volumes/WD/Codes/loop/state/aimtellect/releases/7c121964fa8243845c2e3b04db3cae6505786a04/scripts/checked_step.py',
    '--context',str(ROOT/'.loop/runtime/gate-evidence/917b612e7d61758f/1/context.json'),'--context-sha256','891953ba104bef47b03da56fdceeb612da5426b0cef163feba609e599887d984','run','--require',a.receipt,'--',
    '/opt/homebrew/opt/python@3.12/bin/python3.12',str(ROOT/'scripts/probe_native_main.py')]
  base=str(build/'native-main-manual-ne/report.json')
  variants=[('manual-gpu',['--gpu','--reuse',base]),('hints-ne',['--hints','--reuse',base]),
    ('backings-ne',['--backings','--reuse',base]),('native-ne',['--lowering','native','--hints']),
    ('folded-ne',['--lowering','folded','--hints']),('folded-2d-ne',['--lowering','folded_2d','--hints']),
    ('folded-transpose-ne',['--lowering','folded_transpose','--hints'])]
  if a.phase=='refined':
    native=str(build/'native-main-native-ne/report.json')
    variants=[('backings-hints-ne',['--hints','--backings','--reuse',base]),
      ('backings-gpu',['--gpu','--backings','--reuse',base]),
      ('native-backings-ne',['--hints','--backings','--lowering','native','--reuse',native]),
      ('native-backings-gpu',['--hints','--backings','--gpu','--lowering','native','--reuse',native]),
      ('folded-v2-ne',['--hints','--backings','--lowering','folded','--reuse-common',base]),
      ('folded-2d-v2-ne',['--hints','--backings','--lowering','folded_2d','--reuse-common',base]),
      ('folded-transpose-v2-ne',['--hints','--backings','--lowering','folded_transpose','--reuse-common',base])]
  summary=[]
  for label,args in variants:
    label='native-main-'+label;cmd=prefix+['--label',label]+args;start=time.perf_counter()
    with (work/(label+'-dispatch-stdout.log')).open('wb') as out,(work/(label+'-dispatch-stderr.log')).open('wb') as err:
      proc=subprocess.Popen(cmd,cwd=ROOT,stdout=out,stderr=err)
      item=dict(argv=cmd)
      try:item['exit_code']=proc.wait(timeout=300)
      except subprocess.TimeoutExpired:
        proc.terminate();item['term_sent']=True
        try:item['exit_after_term']=proc.wait(timeout=30)
        except subprocess.TimeoutExpired:item['exit_after_term']='UNVERIFIED'
        summary.append(item);(work/'campaign.json').write_text(json.dumps(summary,indent=2));raise
    item.update(elapsed_s=time.perf_counter()-start,streams_closed=True,report=str(build/label/'report.json'));summary.append(item)
    (work/('campaign-'+a.phase+'.json')).write_text(json.dumps(summary,indent=2))
    if Path(item['report']).exists():
      report=json.loads(Path(item['report']).read_text())
      print(json.dumps(dict(label=label,exit_code=item['exit_code'],status=report['status'],error=report.get('error'),warm=report.get('warm_s'),
          stage_medians={s:v['median'] for s,v in report.get('warm_stage_s',{}).items()},parity=report.get('parity'))),flush=True)
      if item['exit_code'] and 'broadcast' in report.get('error',''):
        raise RuntimeError('Shared staging error; stop before additional variants')
  return 0
if __name__=='__main__':raise SystemExit(main())
