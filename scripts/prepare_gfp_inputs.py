"""Fetch official AF2 parameters or reproduce the owner GFP MSA, with receipts.

MSA protocol reference:
https://github.com/sokrypton/ColabFold/blob/main/colabfold/colabfold.py
Reproduction does not establish identity to an unavailable historical MSA.
"""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import tarfile
import threading
import time
import urllib.parse
import urllib.request

GFP = ('MSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGKLPVPWPTLV'
       'TTFSYGVQCFSRYPDHMKQHDFFKSAMPEGYVQERTIFFKDDGNYKTRAEVKFEGDTLV'
       'NRIELKGIDFKEDGNILGHKLEYNYNSHNVYIMADKQKNGIKVNFKIRHNIEDGSVQLAD'
       'HYQQNTPIGDGPVLLPDNHYLSTQSALSKDPNEKRDHMVLLEFVTAAGITHGMDELYK')
PARAMS_URL = 'https://storage.googleapis.com/alphafold/alphafold_params_2022-12-06.tar'
PARAMS_SHA256 = '36d4b0220f3c735f3296d301152b738c9776d16981d054845a68a1370b26cfe3'
ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get('LOOP_BUILD_ROOT', ROOT / '.loop/runtime/build')) / 'gfp_inputs'


def save(path, obj):
  tmp = path.with_suffix(path.suffix + '.tmp')
  tmp.write_text(json.dumps(obj, indent=2))
  tmp.replace(path)


def request(url, data=None):
  return urllib.request.urlopen(urllib.request.Request(
      url, data=data, headers={'User-Agent': 'alphafold-macos-validation/1.0'}), timeout=60)


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument('kind', choices=['params', 'msa'])
  args = parser.parse_args()
  OUT.mkdir(parents=True, exist_ok=True)
  (OUT / 'gfp.fasta').write_text('>GFP_238aa\n' + GFP + '\n')
  report = dict(kind=args.kind, started=time.time(), status='RUNNING',
                sequence_sha256=hashlib.sha256(GFP.encode()).hexdigest(),
                disk_before={p: shutil.disk_usage(p)._asdict() for p in ('/', str(OUT))})
  stop = threading.Event()
  def heartbeat():
    while not stop.is_set():
      target = os.environ.get('LOOP_TASK_HEARTBEAT_PATH')
      if target:
        save(Path(target), dict(run_id=os.environ['LOOP_TASK_HEARTBEAT_RUN_ID'],
             cycle=int(os.environ['LOOP_TASK_HEARTBEAT_CYCLE']),
             attempt_id=os.environ['LOOP_TASK_HEARTBEAT_ATTEMPT_ID'],
             timestamp=int(time.time()), stage='downloading'))
      stop.wait(30)
  ticker = threading.Thread(target=heartbeat, daemon=True)
  ticker.start()
  try:
    if args.kind == 'params':
      report['url'] = PARAMS_URL
      archive = OUT / 'alphafold_params_2022-12-06.tar'
      if not archive.exists():
        partial = archive.with_suffix('.partial')
        h = hashlib.sha256()
        with request(PARAMS_URL) as src, partial.open('wb') as dst:
          report['response_headers'] = dict(src.headers)
          while chunk := src.read(8 * 1024**2):
            dst.write(chunk)
            h.update(chunk)
        report['archive_sha256'] = h.hexdigest()
        if h.hexdigest() != PARAMS_SHA256:
          raise ValueError('Official archive hash differs from documented provenance')
        partial.replace(archive)
      else:
        with archive.open('rb') as src:
          report['archive_sha256'] = hashlib.file_digest(src, 'sha256').hexdigest()
        if report['archive_sha256'] != PARAMS_SHA256:
          raise ValueError('Existing archive hash mismatch')
      params = OUT / 'params'
      params.mkdir(exist_ok=True)
      with tarfile.open(archive) as tar:
        member = next(m for m in tar if Path(m.name).name == 'params_model_3_ptm.npz')
        with tar.extractfile(member) as src, (params / 'params_model_3_ptm.npz').open('wb') as dst:
          shutil.copyfileobj(src, dst)
      target = params / 'params_model_3_ptm.npz'
      with target.open('rb') as src:
        report['parameter_sha256'] = hashlib.file_digest(src, 'sha256').hexdigest()
      report['parameter_path'] = str(target)
    else:
      api = 'https://api.colabfold.com'
      report['api'] = api
      ticket = OUT / 'msa-ticket.json'
      if ticket.exists():
        response = json.loads(ticket.read_text())
      else:
        with request(api + '/ticket/msa', urllib.parse.urlencode(
            {'q': '>101\n' + GFP + '\n', 'mode': 'env'}).encode()) as src:
          response = json.load(src)
        save(ticket, response)
      report['ticket'] = response
      deadline = time.monotonic() + 900
      while response['status'] in ('RUNNING', 'PENDING', 'UNKNOWN'):
        if time.monotonic() >= deadline:
          raise TimeoutError('MSA service did not complete within 900 seconds')
        time.sleep(10)
        with request(api + '/ticket/' + response['id']) as src:
          response = json.load(src)
        print(json.dumps(response), flush=True)
      if response['status'] != 'COMPLETE':
        raise RuntimeError('MSA service result: ' + json.dumps(response))
      with request(api + '/result/download/' + response['id']) as src:
        content = src.read()
      (OUT / 'msa-result.tar.gz').write_bytes(content)
      report['download_sha256'] = hashlib.sha256(content).hexdigest()
      with tarfile.open(fileobj=io.BytesIO(content), mode='r:gz') as tar:
        pieces = []
        for name in ('uniref.a3m', 'bfd.mgnify30.metaeuk30.smag30.a3m'):
          text = tar.extractfile(name).read().decode().replace('\x00', '')
          pieces.append(text)
          (OUT / name).write_text(text)
      merged = ''.join(pieces)
      (OUT / 'msa.a3m').write_text(merged)
      report['msa_sha256'] = hashlib.sha256(merged.encode()).hexdigest()
      report['historical_input_identity'] = 'UNVERIFIED: historical MSA hash unavailable'
    report['status'] = 'PASS'
    return 0
  except Exception as exc:
    report.update(status='BLOCKED', error=repr(exc))
    print(repr(exc), flush=True)
    return 1
  finally:
    stop.set()
    ticker.join(timeout=2)
    report['finished'] = time.time()
    report['disk_after'] = {p: shutil.disk_usage(p)._asdict() for p in ('/', str(OUT))}
    save(OUT / (args.kind + '-receipt.json'), report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
  raise SystemExit(main())
