"""Acquire provider real homolog MSAs with complete HTTP and sequence receipts."""
import argparse, hashlib, io, json, os, sys, tarfile, threading, time, traceback
from pathlib import Path
import urllib.request, urllib.parse, urllib.error
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.parity_environment import configure

def main():
  parser=argparse.ArgumentParser();parser.add_argument('--label',default='shape-c4-homologs')
  parser.add_argument('--targets',nargs='+',default=['T1079','P69905','P04406']);args=parser.parse_args()
  build,_=configure();work=build/args.label;work.mkdir(exist_ok=False)
  report=dict(status='RUNNING',targets={},requests=[],biological_benchmark=False,
      protocol=dict(endpoint='https://api.colabfold.com/ticket/msa',mode='env',databases=['UniRef30','environmental']),
      engineering_acceptance='NOT_VERIFIED')
  def sha(v):return hashlib.sha256(v).hexdigest()
  def save():
    p=work/'report.tmp';p.write_text(json.dumps(report,indent=2));p.replace(work/'report.json')
  stop=threading.Event()
  def heartbeat():
    while not stop.is_set():
      if os.environ.get('LOOP_TASK_HEARTBEAT_PATH'):
        p=Path(os.environ['LOOP_TASK_HEARTBEAT_PATH']);t=p.with_suffix('.tmp')
        t.write_text(json.dumps(dict(run_id=os.environ['LOOP_TASK_HEARTBEAT_RUN_ID'],cycle=int(os.environ['LOOP_TASK_HEARTBEAT_CYCLE']),
            attempt_id=os.environ['LOOP_TASK_HEARTBEAT_ATTEMPT_ID'],timestamp=int(time.time()),stage='downloading')));t.replace(p)
      stop.wait(30)
  thread=threading.Thread(target=heartbeat,daemon=True);thread.start()
  def fetch(url,name,data=None):
    item=dict(url=url,method='POST' if data else 'GET',request_sha256=sha(data) if data else None)
    report['requests'].append(item)
    try:
      try:response=urllib.request.urlopen(urllib.request.Request(url,data=data,headers={'User-Agent':'alphafold-macos-validation/1.0'}),timeout=60)
      except urllib.error.HTTPError as exc:response=exc
      with response:
        value=response.read(128*1024**2+1)
        if len(value)>128*1024**2:raise ValueError('Response exceeds bounded 128 MiB')
        item.update(http_status=response.code,headers=dict(response.headers),final_url=response.url,body_sha256=sha(value),body_path=str(work/name),bytes=len(value))
      (work/name).write_bytes(value);save()
      if item['http_status']!=200:raise RuntimeError('HTTP '+str(item['http_status']))
      return value
    except Exception as exc:item['error']=repr(exc);save();raise
  try:
    prior=build/'shape-c3-target-data/report.json';audit=json.loads(prior.read_text())
    report['prior_audit_sha256']=sha(prior.read_bytes())
    for target in args.targets:
      item=dict(status='PREPARING');report['targets'][target]=item;save()
      try:
        if target=='T1079':
          f=Path(audit['targets'][target]['sequence_path']);raw=f.read_bytes()
          sequence=''.join(s.strip() for s in raw.decode().splitlines() if not s.startswith('>'))
          assert sha(sequence.encode())=='755cff0de1fa657782bc064dfbb72427cfb78521d01ebe10eb42ed05e324b8d9'
          item['sequence_provenance']=dict(path=str(f),sha256=sha(raw),url=audit['targets'][target]['sequence_url'])
        elif target=='P69905':
          f=build/'shape-c3-target-data/P69905-metadata.json';raw=f.read_bytes();sequence=json.loads(raw)[0]['uniprotSequence']
          assert sha(sequence.encode())=='14725a10598943a7aa719eed7d24c7fee599192a6c63c75b051ee6f156341242'
          item['sequence_provenance']=dict(path=str(f),sha256=sha(raw),url='https://alphafold.ebi.ac.uk/api/prediction/P69905')
        else:
          url='https://rest.uniprot.org/uniprotkb/'+target+'.json';raw=fetch(url,target+'-uniprot.json')
          metadata=json.loads(raw);assert metadata['primaryAccession']==target
          sequence=metadata['sequence']['value'];assert len(sequence)==metadata['sequence']['length']
          item['sequence_provenance']=dict(path=str(work/(target+'-uniprot.json')),sha256=sha(raw),url=url)
        item.update(sequence_length=len(sequence),sequence_sha256=sha(sequence.encode()))
        (work/(target+'.fasta')).write_text('>'+target+'\n'+sequence+'\n')
        request=urllib.parse.urlencode({'q':'>101\n'+sequence+'\n','mode':'env'}).encode()
        (work/(target+'-request.txt')).write_bytes(request)
        response=json.loads(fetch('https://api.colabfold.com/ticket/msa',target+'-ticket.json',request))
        item['ticket']=response;deadline=time.monotonic()+900;poll=0
        while response['status'] in ('RUNNING','PENDING','UNKNOWN'):
          if time.monotonic()>=deadline:raise TimeoutError('900 second ticket deadline')
          stop.wait(10);poll+=1
          response=json.loads(fetch('https://api.colabfold.com/ticket/'+response['id'],f'{target}-poll-{poll}.json'))
        item['final_ticket']=response
        if response['status']!='COMPLETE':raise RuntimeError('MSA ticket status '+response['status'])
        blob=fetch('https://api.colabfold.com/result/download/'+response['id'],target+'-msa.tar.gz')
        item['download_sha256']=sha(blob);pieces=[];item['alignments']=[]
        from alphafold.data import parsers
        with tarfile.open(fileobj=io.BytesIO(blob),mode='r:gz') as tar:
          for name in ('uniref.a3m','bfd.mgnify30.metaeuk30.smag30.a3m'):
            text=tar.extractfile(name).read().decode().replace('\x00','')
            parsed=parsers.parse_a3m(text)
            match=parsed.sequences[0]==sequence
            rows=len(parsed.sequences);homologs=sum(s!=sequence for s in parsed.sequences[1:])
            item['alignments'].append(dict(provider_member=name,sha256=sha(text.encode()),rows=rows,nonquery_homolog_rows=homologs,query_exact_match=match))
            (work/(target+'-'+name)).write_text(text)
            if not match:raise ValueError('Provider query mismatch')
            pieces.append(text)
        merged=''.join(pieces);(work/(target+'-msa.a3m')).write_text(merged)
        if sum(x['nonquery_homolog_rows'] for x in item['alignments'])<1:raise ValueError('No real homolog rows returned')
        item.update(status='AVAILABLE',msa_path=str(work/(target+'-msa.a3m')),msa_sha256=sha(merged.encode()))
      except Exception as exc:item.update(status='BLOCKED',error=repr(exc),traceback=traceback.format_exc())
      save()
    report['status']='AVAILABLE' if all(t['status']=='AVAILABLE' for t in report['targets'].values()) else 'PARTIAL_OR_BLOCKED'
  finally:stop.set();thread.join(timeout=2);save();print(work/'report.json',flush=True)
  return 0
if __name__=='__main__':raise SystemExit(main())
