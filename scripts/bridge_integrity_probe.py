"""Bounded replacement rejection tests against this disposable installation."""
import argparse
import json
from pathlib import Path
import sys

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.local_bridge import BASE, sha, write_json
from scripts.local_bridge_activation import verify_install


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--work', type=Path, required=True)
    args = parser.parse_args()
    work = args.work.resolve()
    native = verify_install(work, 'native')
    stock = verify_install(work, 'stock')
    report = dict(status='FAIL', gates=dict(initial_native=True, initial_stock=True))
    def reject(label, path):
        original = path.read_bytes()
        try:
            path.write_bytes(original + b'\nreplacement probe\n')
            try:
                verify_install(work, 'native')
                rejected = False
            except ValueError:
                rejected = True
            report['gates'][label] = rejected
        finally:
            path.write_bytes(original)
    try:
        reject('installed_binary_replacement', native/'libcoremlpython.so')
        reject('wrapper_replacement', native/'models/model.py')
        reject('built_binary_replacement', work/'native/build/libcoremlpython.dylib')
        source = work/'native'/('coremltools-'+BASE)/'coremlpython/NativeMainStack.inc'
        gatepath = work/'source-gate.json'
        original, gatebytes = source.read_bytes(), gatepath.read_bytes()
        try:
            source.write_bytes(original+b'\n// tampered source\n')
            gate = json.loads(gatebytes)
            gate['sources']['native']['coremlpython/NativeMainStack.inc'] = sha(source)
            write_json(gatepath, gate)
            try:
                verify_install(work,'native'); rejected = False
            except ValueError:
                rejected = True
            report['gates']['forged_pass_source_receipt_rejected'] = rejected
        finally:
            source.write_bytes(original); gatepath.write_bytes(gatebytes)
        verify_install(work,'native'); verify_install(work,'stock')
        report['gates']['restored_install_valid'] = True
        from scripts.install_macos_bridge import install
        calls = []
        def forbidden(label, argv):
            calls.append(argv)
            raise AssertionError('Valid installation must not run build/download commands')
        install(work, '/unavailable-cmake-for-reuse-probe', command_runner=forbidden)
        report['gates']['valid_install_reused_without_commands'] = not calls
        report['status'] = 'PASS' if all(report['gates'].values()) else 'FAIL'
    finally:
        write_json(work/'integrity-probe.json', report)
    if report['status'] != 'PASS':
        raise RuntimeError('Integrity probe failed')


if __name__ == '__main__':
    main()
