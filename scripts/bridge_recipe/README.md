# Local Core ML bridge recipe

The root `python3 run.py` installer provisions this bridge component inside
its isolated CPython 3.12 arm64 environment. It requires macOS 15 or newer and
an existing Apple SDK/C++ compiler. The SDK is a read-only external prerequisite;
the bootstrap acquires a pinned local Python when needed and installs locked CMake.

The source recipe uses Apple's Core ML Tools 9.0 revision
`428d4b2658dfc44194f27f4f36870751be402ff7`:

* [Official archive](https://codeload.github.com/apple/coremltools/tar.gz/428d4b2658dfc44194f27f4f36870751be402ff7),
  SHA256 `575888d3f2de2ff4da73b6e229f28b943642503f973888362e5d59870983e5d2`.
* [Official ownership/GIL repair](https://raw.githubusercontent.com/apple/coremltools/a207b1a3452eafe02f2d870f486287834af2c82d/coremlpython/CoreMLPythonArray.mm),
  SHA256 `10a9a6147d1667a285db573cb9455cfb53058107659a5ae884bbcaebac18981a`.

`NativeMainStack.inc` is the retained accepted source, byte-identical at SHA256
`e93fd127176613daa9c04d5f8fb5a5edb599b4ed7b910e9b76b20dd78e3e25ce`.
`bridge.patch` preserves the accepted native FP16, GIL and binding changes;
`stock.patch` applies only the upstream GIL repair. Their old machine-specific
CMake hunks were removed. The original complete retained patch hashes were
`d015edfb253e29b3557b1995bdaacdea287335525cef29b2941a64297e672ea9`
and `a58993c0e9c884caada5f355feccfbfd08dedb2a6edca38b15f4f7ad8dd4d150`.
The new portable patch hashes are pinned in `scripts/local_bridge.py`.
`python-model.patch` retains the accepted FP16 wrapper change without alteration.

The CMake adaptation takes Python and NumPy includes from the selected env,
removes unrelated kmeans packaging, and quotes the export-list linker argument
for installation paths containing spaces. No native algorithm changes are made.
Stock FP32 I/O and native FP16 I/O remain separate packages.

With the selected environment active, the component entry point is:

```sh
python scripts/install_macos_bridge.py
```

The platform-specific `requirements-macos-arm64-py312.lock` records the exact
PyPI wheel hashes resolved for the bridge milestone. It is a bridge-only lock;
it does not include JAX, TensorFlow or the full AlphaFold dependency set.
Install it with pip's `--require-hashes --only-binary=:all:` options. All explicit
pip/cache/temp paths must be configured within the installation by its caller.

The component creates `.alphafold/bridge/ownership.json` before downloading.
It retains verified downloads, patched source trees, CMake caches, object/static
library inputs and built dylibs. Activation checks reconstruct expected source
identities from the pinned archive and patches, verify architecture/ABI and
build artifacts, then check installed binary and wrapper identities. A status
field saying PASS is insufficient. Runtime selection also requires matching
real smoke evidence. These checks detect corruption/replacement; the source
checkout and installer are the trust root, not a security boundary against an
actor who can rewrite the installer and all local build provenance together.

For orchestrators, `build_commands()` exposes the exact CMake argv and
`install(..., command_runner=...)` supports per-command host routing without a
Loop dependency in the product. The milestone's Runner harness routes builds
through checked gates. Ordinary users invoke the root launcher directly.

Runtime entry paths verify stock/native source, build, installed binary and
wrapper identities before imports that can load Core ML. Dependency-only
preparation reads Core ML distribution metadata without loading its native bridge.
Interrupted preparation retains incomplete trees and reuses hash-verified
downloads. Staging preserves wheel originals, uses a new staging tree for each
attempt, and retains abandoned trees. A verified activation with missing or
failed smoke evidence reruns the real smokes before installation is accepted;
it does not silently turn an earlier failure into a pass.

Explicit generated files remain under `.alphafold/`. Core ML can additionally
write OS-managed caches, which this component does not remove or promise to
remove. No historical venv, binary or receipt is a runtime prerequisite.
