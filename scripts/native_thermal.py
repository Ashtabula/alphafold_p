"""Read public NSProcessInfo thermalState; optional, never an acceptance gate.

API: https://developer.apple.com/documentation/foundation/processinfo/thermalstate-swift.property
"""
import ctypes
from functools import lru_cache
import json
import sys
import time


@lru_cache(maxsize=1)
def _bridge():
  foundation = ctypes.CDLL('/System/Library/Frameworks/Foundation.framework/Foundation')
  objc = ctypes.CDLL('/usr/lib/libobjc.A.dylib')
  objc.objc_getClass.argtypes = [ctypes.c_char_p]
  objc.objc_getClass.restype = ctypes.c_void_p
  objc.sel_registerName.argtypes = [ctypes.c_char_p]
  objc.sel_registerName.restype = ctypes.c_void_p
  address = ctypes.cast(objc.objc_msgSend, ctypes.c_void_p).value
  send_object = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(address)
  send_integer = ctypes.CFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p)(address)
  return foundation, objc, send_object, send_integer


def thermal_state():
  if sys.platform != 'darwin':
    return None
  try:
    _, objc, send_object, send_integer = _bridge()
    info = send_object(objc.objc_getClass(b'NSProcessInfo'),
                       objc.sel_registerName(b'processInfo'))
    if not info:
      return None
    value = send_integer(info, objc.sel_registerName(b'thermalState'))
    return {0: 'nominal', 1: 'fair', 2: 'serious', 3: 'critical'}.get(value)
  except (OSError, AttributeError):
    return None


if __name__ == '__main__':
  print(json.dumps(dict(timestamp=time.time(), thermal_state=thermal_state())))
