"""Real dependency imports and selected-environment/backend validation."""
import argparse
from pathlib import Path
import subprocess
import sys

if __name__ == '__main__': sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


def main():
    p = argparse.ArgumentParser(); p.add_argument('--managed',type=Path,required=True)
    p.add_argument('--dependencies-only',action='store_true')
    args = p.parse_args(); managed = args.managed.resolve()
    if Path(sys.prefix).resolve() != managed/'env': raise ValueError('Wrong environment')
    if any('site-packages' in x and not Path(x).resolve().is_relative_to(managed) for x in sys.path): raise ValueError('External site-packages contamination')
    if sys.platform == 'darwin' and not args.dependencies_only:
        from scripts.local_bridge_activation import verify_install
        verify_install(managed/'bridge','stock'); verify_install(managed/'bridge','native')
    import numpy
    import tensorflow as tf
    tf.config.set_visible_devices([], 'GPU')
    import jax
    import haiku
    import scipy
    import Bio
    from alphafold.data import pipeline
    # AlphaFold model imports may load Core ML, so defer them until the local
    # bridges exist and have been verified. Dependency-only preparation checks
    # distribution metadata without importing the vendor native loader.
    if not args.dependencies_only:
        from alphafold.model import config,model
    from alphafold.common import residue_constants
    residue_constants.load_stereo_chemical_props()
    if sys.platform == 'darwin':
        if args.dependencies_only:
            import importlib.metadata
            if importlib.metadata.version('coremltools') != '9.0': raise ValueError('Unexpected Core ML distribution')
        else:
            if model._macos_coreml is None: raise ValueError('Core ML integration import unavailable')
            import coremltools
            from coremltools import libcoremlpython
    elif jax.default_backend() != 'gpu': raise ValueError('CUDA unavailable; CPU-only install is not accepted')
    subprocess.run([sys.executable,'-I','-B','-m','pip','check'],check=True)
    print('Isolated dependency/backend imports PASS',sys.version,jax.__version__,tf.__version__)


if __name__ == '__main__': main()
