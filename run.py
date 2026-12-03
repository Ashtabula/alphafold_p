#!/usr/bin/env python3
"""AlphaFold installer and benchmark launcher (stdlib bootstrap, Python 3.8+)."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parent


def main():
    # Preserve positional lifecycle commands from earlier releases.
    if len(sys.argv) > 1 and sys.argv[1] == 'uninstall':
        from scripts.managed_install import installation_lock, uninstall
        q = argparse.ArgumentParser(description='Remove this checkout installation')
        q.add_argument('--dry-run', action='store_true')
        q.add_argument('--purge-results', '--all', action='store_true')
        options = q.parse_args(sys.argv[2:])
        with installation_lock(ROOT):
            uninstall(ROOT, options.dry_run, options.purge_results)
        return 0
    if len(sys.argv) > 1 and sys.argv[1] in ('install', 'run'):
        action = sys.argv.pop(1)
        if action == 'install': sys.argv.insert(1, '--install-only')
    from scripts.managed_install import ensure, host_key, installation_lock, isolated_env
    p = argparse.ArgumentParser(description=__doc__, add_help=False)
    p.add_argument('--device', choices=('gpu', 'npu', 'both'))
    p.add_argument('--install-only', action='store_true')
    p.add_argument('--managed-python', action='store_true')
    p.add_argument('--prepare', action='store_true')
    args, rest = p.parse_known_args()
    if any(x in rest for x in ('--help','-h','--list')):
        print(__doc__)
        print('python3 run.py [--device gpu|npu|both] [--target gfp|500|1000|1500|2000|all]')
        print('On Apple Silicon, run GFP with python3 run.py --device npu --target gfp --warm-runs 1')
        print('Default: auto-provision and run all five bundled targets. macOS runs GPU then Hybrid; Linux/WSL uses NVIDIA CUDA.')
        print('Explicit --device npu or --device gpu runs only that backend, with no baseline.')
        print('Each target and backend runs one cold prediction plus --warm-runs N (default 1). Failures return a nonzero exit status.')
        print('No prepare step required. Optional --prepare provisions without inference; --install-only provisions software only.')
        print('--managed-python --asset-dir PATH --reuse-root PATH --warm-runs N')
        print('Targets: GFP238, T1079/505, T1061/949, P11388/1531, T1044/2180')
        return 0
    key = host_key()
    default = 'both' if key.startswith('Darwin') else 'gpu'
    device = args.device or default
    if device not in ('gpu','npu','both') or device in ('npu','both') and not key.startswith('Darwin'):
        raise ValueError('NPU requires Apple Silicon macOS; Linux/WSL requires NVIDIA CUDA')
    with installation_lock(ROOT) as lock_fd:
        from scripts.benchmark_progress import Pulse
        with Pulse('Installation / verification'):
            python = ensure(ROOT, 'npu' if device == 'both' else device, force_managed=args.managed_python, lock_fd=lock_fd)
        if args.install_only:
            return 0
        if args.prepare:
            rest.insert(0, '--prepare')
        else:
            print('Automatic benchmark: backend=%s (all targets unless overridden)' % device, flush=True)
        env = isolated_env(ROOT/'.alphafold'); env['ALPHAFOLD_INSTALL_LOCK_FD'] = str(lock_fd)
        code = subprocess.call([str(python),'-B',str(ROOT/'scripts/benchmark_runner.py'),'--device',device]+rest,
                               cwd=str(ROOT),env=env,pass_fds=(lock_fd,))
        return 128-code if code < 0 else code


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (ValueError,RuntimeError,OSError) as exc:
        print('AlphaFold: %s' % exc,file=sys.stderr)
        sys.exit(2)

# 2026-12-01: Use automatic platform backend selection and announce default benchmark; preserve installation, locking and exit contracts (lines 36, 42, 49).

# 2026-12-02: Separate explicit software/weight provisioning from offline benchmark dispatch.

# 2026-12-02: One-command automatic provisioning (main); default serial GPU + Hybrid on Mac; explicit backend and prepare/install-only compatibility; installation heartbeat. Linux remains CUDA-only.
