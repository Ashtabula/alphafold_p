"""Retain and forward native stdout/stderr without changing child outcomes."""
from contextlib import contextmanager
import os
from pathlib import Path
import runpy
import select
import subprocess
import sys
import threading
import time


def _copy(source, log, destination):
  with source:
    while True:
      # BufferedReader.read waits for the entire request or EOF; read1 forwards
      # each available native write while long predictions are still running.
      block = source.read1(65536)
      if not block:
        break
      log.write(block)
      log.flush()
      destination.write(block)
      destination.flush()


def _copy_native(source, log, destination, stop, errors):
  # Native libraries may retain a duplicated fd after the request ends. Waiting
  # for pipe EOF then waits forever. Once the writer has finished and fd 1/2 are
  # restored, drain queued bytes and stop without depending on retained handles.
  try:
    with source:
      while True:
        ready, _, _ = select.select([source], [], [], 0 if stop.is_set() else .1)
        if not ready:
          if stop.is_set(): break
          continue
        block = os.read(source.fileno(), 65536)
        if not block: break
        log.write(block); log.flush()
        destination.write(block); destination.flush()
  except Exception as exc:
    errors.append(exc)


@contextmanager
def native_streams(directory):
  """Tee fd 1/2, including C/Swift output, to logs and the original caller."""
  sys.stdout.flush(); sys.stderr.flush()
  saved = [os.dup(fd) for fd in (1, 2)]
  threads = []
  logs = []
  destinations = []
  stop = threading.Event()
  errors = []
  try:
    for fd, original, name in zip((1, 2), saved, ('stdout.log', 'stderr.log')):
      read, write = os.pipe()
      log = open(Path(directory)/name, 'wb')
      destination = os.fdopen(os.dup(original), 'wb', buffering=0)
      logs.append(log); destinations.append(destination)
      thread = threading.Thread(target=_copy_native,
          args=(os.fdopen(read, 'rb', buffering=0), log, destination, stop, errors), daemon=True)
      thread.start(); threads.append(thread)
      os.dup2(write, fd); os.close(write)
    yield
  finally:
    sys.stdout.flush(); sys.stderr.flush()
    for fd, original in zip((1, 2), saved):
      os.dup2(original, fd); os.close(original)
    stop.set()
    for thread in threads:
      thread.join(timeout=5)
    if any(thread.is_alive() for thread in threads):
      raise RuntimeError('Native stream drain did not finish within five seconds')
    for stream in logs + destinations:
      stream.close()
    if errors:
      raise RuntimeError('Native stream forwarding failed') from errors[0]


def run_entrypoint(path):
  """Match Python CLI SystemExit semantics, preserving integer statuses."""
  try:
    runpy.run_path(str(path), run_name='__main__')
    return 0
  except SystemExit as exc:
    if exc.code is None:
      return 0
    if isinstance(exc.code, int):
      return exc.code
    print(exc.code, file=sys.stderr, flush=True)
    return 1


def failure_status(code):
  return {75: 'NOT_RUN_CAPACITY', 65: 'FAIL_NUMERICAL_RANGE'}.get(code, 'FAIL')


def supervise(argv, cwd, env, directory, *, pass_fds=()):
  """Wait for the actual child and drain both pipes before returning."""
  with open(Path(directory)/'stdout.log', 'wb') as out, open(Path(directory)/'stderr.log', 'wb') as err:
    process = subprocess.Popen(argv, cwd=cwd, env=env,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, pass_fds=pass_fds)
    threads = [threading.Thread(target=_copy, args=(pipe, log, destination))
        for pipe, log, destination in (
            (process.stdout, out, sys.stdout.buffer),
            (process.stderr, err, sys.stderr.buffer))]
    for thread in threads: thread.start()
    code = process.wait()
    for thread in threads: thread.join()
  return dict(child_pid=process.pid, returncode=code,
      signal=-code if code < 0 else None,
      target_exit_verified=process.poll() is not None,
      streams_closed=out.closed and err.closed and process.stdout.closed and process.stderr.closed,
      oom_evidence=None, resource_reclassification=False)
