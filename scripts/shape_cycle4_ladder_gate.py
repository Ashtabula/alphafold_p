"""Release only finite admitted probes, retaining explicit capacity skips."""
import hashlib,json,os
from pathlib import Path
def main():
  build=Path(os.environ['LOOP_BUILD_ROOT']);rows=[]
  for n in (64,128,238,384,505,768,949):
    for k in (342,512):
      p=build/f'shape-c4-ladder-k{k}-n{n}/report.json';r=json.loads(p.read_text())
      rows.append(dict(N=n,K=k,status=r['status'],gates=r['gates'],path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
          admission=r.get('admission'),error=r.get('error'),peak_rss_bytes=r.get('peak_rss_bytes'),ne_vs_gpu16=r.get('ne_vs_gpu16'),
          native_vs_stage_ne=r.get('native_vs_stage_ne'),ANECCompile_FAILED_count=r.get('ANECCompile_FAILED_count')))
  gates=dict(all_14_decisions_recorded=len(rows)==14,
      admitted_runs_clean=all(r['status']=='PASS' and bool(r['gates']) and all(r['gates'].values()) for r in rows if r['status']!='NOT_RUN_CAPACITY'),
      no_unreported_failure=all(r['status'] in ('PASS','NOT_RUN_CAPACITY') for r in rows),
      at_least_one_full_stage_probe=any(r['status']=='PASS' for r in rows))
  report=dict(status='PASS' if all(gates.values()) else 'FAIL',gates=gates,rows=rows,
      scope='Prerequisite resolution for bounded GFP validation only; capacity skips are NOT shape execution PASS',engineering_acceptance='NOT_VERIFIED')
  p=build/'shape-c4-ladder-gate.json';p.write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
  return int(report['status']!='PASS')
if __name__=='__main__':raise SystemExit(main())
