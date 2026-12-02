#!/usr/bin/env python3
"""Remove this clone's managed AlphaFold software and downloads (Python 3.8+)."""
import argparse
from pathlib import Path
import sys
sys.dont_write_bytecode = True
from scripts.managed_install import installation_lock,uninstall


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dry-run',action='store_true')
    p.add_argument('--purge-results','--all',action='store_true',help='Also remove marked results from this clone')
    a = p.parse_args(); root = Path(__file__).resolve().parent
    with installation_lock(root): uninstall(root,a.dry_run,a.purge_results)
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (ValueError,RuntimeError,OSError) as exc:
        print('Uninstall refused: %s' % exc,file=sys.stderr); sys.exit(2)
