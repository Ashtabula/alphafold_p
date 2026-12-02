"""Live host capacity and typed resource failures (CLI exit status 75).

Estimates are planning bounds, not a universal hardware limit or measured RSS.
No resource failure authorizes a retry on another execution device.
"""
import json
import platform
import re
import subprocess


class CoreMLResourceError(MemoryError):
  exit_code = 75

  def __init__(self, diagnostic):
    self.diagnostic = dict(error='INSUFFICIENT_RESOURCES', **diagnostic)
    super().__init__(json.dumps(self.diagnostic, sort_keys=True))


def live_memory():
  """Query actual memory; macOS fallback counts only free+inactive pages.

  This matches psutil's macOS available definition. Retain raw native output
  and query errors so the conservative fallback is independently inspectable.
  """
  try:
    import psutil
    result = psutil.virtual_memory()._asdict()
    if 0 <= result['available'] <= result['total'] and result['total'] > 0:
      return dict(result, source='psutil', hardware=platform.machine(),
                  system=' '.join(platform.uname()))
    raise ValueError('invalid virtual_memory result')
  except (ImportError, RuntimeError, OSError, ValueError) as exc:
    if platform.system() != 'Darwin':
      raise CoreMLResourceError(dict(stage='memory_query', cause=repr(exc),
          required_bytes=None, available_bytes=None)) from exc
    streams = {}
    try:
      for name, argv in (('vm_stat', ['/usr/bin/vm_stat']),
                         ('memsize', ['/usr/sbin/sysctl', '-n', 'hw.memsize'])):
        p = subprocess.run(argv, capture_output=True, text=True, timeout=10, check=True)
        streams[name] = dict(stdout=p.stdout, stderr=p.stderr)
      raw = streams['vm_stat']['stdout']
      page = int(re.search(r'page size of (\d+) bytes', raw)[1])
      pages = {k: int(v) for k, v in re.findall(r'^(Pages [^:]+):\s+(\d+)\.', raw, re.M)}
      total = int(streams['memsize']['stdout'].strip())
      available = page * (pages['Pages free'] + pages['Pages inactive'])
      if not 0 <= available <= total or total <= 0:
        raise ValueError('invalid native memory result')
      return dict(total=total, available=available, source='vm_stat+hw.memsize',
          hardware=platform.machine(), system=' '.join(platform.uname()),
          psutil_error=repr(exc), native_streams=streams)
    except Exception as native_exc:
      raise CoreMLResourceError(dict(stage='memory_query', cause=repr(native_exc),
          psutil_error=repr(exc), native_streams=streams,
          required_bytes=None, available_bytes=None)) from native_exc


def resource_failure(exc, *, shape, stage, admission=None):
  """Classify only explicit recoverable allocation failures; preserve others."""
  if isinstance(exc, CoreMLResourceError):
    exc.diagnostic.setdefault('shape', list(shape))
    return exc
  text = str(exc).lower()
  if isinstance(exc, MemoryError) or any(s in text for s in (
      'out of memory', 'failed to allocate', 'cannot allocate memory',
      'insufficient memory', 'std::bad_alloc')):
    memory = (admission or {}).get('memory_observation')
    if memory is None:
      try:
        memory = live_memory()
      except CoreMLResourceError as query_exc:
        memory = dict(query_error=query_exc.diagnostic)
    return CoreMLResourceError(dict(shape=list(shape), stage=stage,
        cause=repr(exc), admission=admission, hardware=platform.machine(),
        memory_observation=memory,
        required_bytes=(admission or {}).get('required_bytes'),
        available_bytes=(admission or {}).get('available_bytes', memory.get('available')),
        uncertainty='Compiler/driver workspace is not fully observable'))
  return None
