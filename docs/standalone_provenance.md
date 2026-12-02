# Standalone installer inputs

`scripts/prepare_gfp_inputs.py` documents the original fixed-public-sequence
input workflow. The managed installer verifies downloaded archive bytes and
the selected model member separately. Processed features and compiled models
are generated outputs, never substitutes for authentic parameters or alignments.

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
values are pinned in `scripts/interpreters.json` and checked against the official
release API's asset digests during installer validation.

The [official AlphaFold repository](https://github.com/google-deepmind/alphafold)
links `https://storage.googleapis.com/alphafold/alphafold_params_2022-12-06.tar`.
The archive SHA256 is `36d4b0220f3c735f3296d301152b738c9776d16981d054845a68a1370b26cfe3`;
the extracted `params_model_3_ptm.npz` SHA256 is
`b53a724294cdd46a45d530b306bced8e429ffee74a4f9a2a897551b30966c415`.
These are different identities. Bounded installer validation retrieves only the
first 1024 bytes with HTTP Range and checks HTTP206/Content-Range. This proves
bounded distribution access, not a full 5.59GB archive download or archive hash
validation. Exact verified extracted weights can be reused without that download.

Chemistry is pinned to
`https://raw.githubusercontent.com/sokrypton/alphafold/44a144b1590956e80e95badb7c29bf9df49659c1/alphafold/common/stereo_chemical_props.txt`,
SHA256 `24510899eeb49167cffedec8fa45363a4d08279c0c637a403b452f7d0ac09451`.
Fresh installation downloads and verifies those bytes before dependency smoke.

GFP acceptance reuses only authenticated immutable alignment and weight bytes,
with alignment SHA256
`880127b1a72e0b1752a0f5b89da7e3106301870e9bdde397eca3a8c57af8de94`.
Generated model/feature/output files are excluded from source publication.
Fresh public MSA acquisition freezes a separate profile and cannot establish
archived correctness unless sequence, MSA, weights and processed features match.
