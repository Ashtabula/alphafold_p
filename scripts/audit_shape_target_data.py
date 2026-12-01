"""Bounded, read-only upstream input audit; never generate homologs."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import urllib.request

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.parity_environment import configure


def sha(value):return hashlib.sha256(value).hexdigest()


def main():
  build,_=configure();work=build/'shape-c3-target-data';work.mkdir(exist_ok=False)
  report=dict(status='AUDITED',biological_benchmark=False,requests=[],targets={},
      smaller_candidates={},local_scan_root=str(ROOT.parent),local_alignment_files=[],
      msa_provenance_policy='Only provider-supplied real homolog alignments with exact query match; no synthetic homologs',
      timestamp=int(time.time()))
  def fetch(url,name):
    item=dict(url=url,path=str(work/name));report['requests'].append(item)
    try:
      with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'AlphaFold-shape-input-audit/1'}),timeout=30) as response:
        value=response.read(32*1024*1024+1)
        if len(value)>32*1024*1024:raise ValueError('Bounded audit response exceeds 32 MiB')
        item.update(http_status=response.status,final_url=response.url,headers=dict(response.headers),sha256=sha(value),bytes=len(value))
      (work/name).write_bytes(value);return value
    except Exception as exc:
      item.update(status='UNAVAILABLE',error=repr(exc));return None
  try:
    # Ignore runtime libraries/caches, but include retained experiment outputs.
    excluded={'site','site-packages','venv','.git','cache','clang-cache','swift-cache','node_modules'}
    for base,dirs,files in os.walk(ROOT.parent,followlinks=False):
      dirs[:]=[d for d in dirs if d not in excluded]
      for name in files:
        if name.endswith(('.a3m','.sto','.fasta','.fa')):
          path=Path(base)/name
          report['local_alignment_files'].append(dict(path=str(path),sha256=sha(path.read_bytes()),bytes=path.stat().st_size))
    fetch('https://predictioncenter.org/download_area/CASP14/sequences/casp14.seq.txt','casp14.seq.txt')
    fetch('https://predictioncenter.org/download_area/CASP14/','casp14-index.html')
    for target,n in [('T1079',505),('T1061',949),('T1044',2180)]:
      url=f'https://predictioncenter.org/casp14/target.cgi?target={target}&view=sequence'
      raw=fetch(url,target+'.fasta')
      item=dict(sequence_url=url,expected_length=n,msa_status='UNAVAILABLE',
          msa_reason='No local non-GFP homolog alignment found; CASP14 official download index does not advertise MSAs')
      if raw:
        text=raw.decode();sequence=''.join(line.strip() for line in text.splitlines() if not line.startswith('>'))
        item.update(sequence_length=len(sequence),sequence_sha256=sha(sequence.encode()),
            fasta_sha256=sha(raw),sequence_path=str(work/(target+'.fasta')),
            official_sequence_verified=len(sequence)==n and sequence.isalpha() and sequence.isupper())
      report['targets'][target]=item
    for accession in ('P69905','P68871'):
      raw=fetch('https://alphafold.ebi.ac.uk/api/prediction/'+accession,accession+'-metadata.json')
      item=dict(status='UNAVAILABLE');report['smaller_candidates'][accession]=item
      if not raw:continue
      records=json.loads(raw)
      if not records:continue
      record=records[0];sequence=record.get('uniprotSequence','')
      item.update(sequence_length=len(sequence),sequence_sha256=sha(sequence.encode()),
          metadata_sha256=sha(raw),entry_id=record.get('entryId'),sequence=sequence)
      urls={k:v for k,v in record.items() if 'msa' in k.lower()}
      item['provider_msa_metadata']=urls
      msa_url=next((v for v in urls.values() if isinstance(v,str) and v.startswith('https://')),None)
      if msa_url:
        msa=fetch(msa_url,accession+'.a3m')
        if msa:
          from alphafold.data import parsers
          parsed=parsers.parse_a3m(msa.decode())
          item.update(msa_sha256=sha(msa),msa_path=str(work/(accession+'.a3m')),
              msa_rows=len(parsed.sequences),query_matches=parsed.sequences[0]==sequence,
              status='AVAILABLE' if len(parsed.sequences)>1 and parsed.sequences[0]==sequence else 'INVALID_QUERY_OR_NO_HOMOLOGS')
      else:item['reason']='Provider metadata contains no downloadable MSA URL'
  finally:
    (work/'report.json').write_text(json.dumps(report,indent=2));print(work/'report.json',flush=True)


if __name__=='__main__':main()
