# Standalone installer inputs

The private repository source at `9da528f6cf071d3ca2e954df7d15841657fc391f`,
`scripts/prepare_gfp_inputs.py`, was read through authenticated GitHub access
(blob `277db6f7077e7e77492f70af0bff7500e7e7b2b3`). It produces fixed public
GFP FASTA, obtains the official parameter archive, verifies its hash, extracts
the model member, and obtains public MSA ticket/results. A locally missing
processed feature file is a generated output, not an unavailable original input.

Current upstream reads inspected Apple's pinned [CMake source](https://raw.githubusercontent.com/apple/coremltools/428d4b2658dfc44194f27f4f36870751be402ff7/CMakeLists.txt)
and [GIL repair](https://raw.githubusercontent.com/apple/coremltools/a207b1a3452eafe02f2d870f486287834af2c82d/coremlpython/CoreMLPythonArray.mm).
The [official 9.0 release](https://github.com/apple/coremltools/releases/tag/9.0)
identifies base revision `428d4b2`. Exact archive and repair file hashes, local
patch hashes and verification procedures are in `scripts/local_bridge.py` and
`scripts/bridge_recipe/README.md`. These are source/build inputs; historical
installed environments and compiled binaries are not installation inputs.

[Astral documentation](https://docs.astral.sh/python-build-standalone/) links
its portable release archives and recommends `install_only` distributions.
The [20261124 release](https://github.com/astral-sh/python-build-standalone/releases/tag/20261124)
is marked immutable at revision `48d61fc`. Exact platform asset URLs and SHA256
values are pinned in `scripts/interpreters.json`; retained successful acquisition
and release metadata checks are separate from the web page's unavailable dynamic
asset listing.

The [official AlphaFold repository](https://github.com/google-deepmind/alphafold)
links `https://storage.googleapis.com/alphafold/alphafold_params_2022-12-06.tar`.
The archive SHA256 is `36d4b0220f3c735f3296d301152b738c9776d16981d054845a68a1370b26cfe3`;
the extracted `params_model_3_ptm.npz` SHA256 is
`b53a724294cdd46a45d530b306bced8e429ffee74a4f9a2a897551b30966c415`.
These are different identities. Current browser access to the archive failed
without an HTTP status; that does not establish upstream disappearance.
No new giant archive download is claimed.

Chemistry is pinned to
`https://raw.githubusercontent.com/sokrypton/alphafold/44a144b1590956e80e95badb7c29bf9df49659c1/alphafold/common/stereo_chemical_props.txt`,
SHA256 `24510899eeb49167cffedec8fa45363a4d08279c0c637a403b452f7d0ac09451`.
Current browser access returned a cache miss; retained authenticated content
and actual installer download evidence are separate. No replacement chemistry
table was manufactured.

GFP acceptance reuses only authenticated immutable alignment and weight bytes,
with alignment SHA256
`880127b1a72e0b1752a0f5b89da7e3106301870e9bdde397eca3a8c57af8de94`.
Generated model/feature/output files are excluded from source publication.
Fresh public MSA acquisition freezes a separate profile and cannot establish
archived correctness unless sequence, MSA, weights and processed features match.
