# Current Runner source and input reads

Before engineering, authenticated GitHub `fetch_file` completed for the private
snapshot `25bafefc6cb0562610a08aae0600a22d18fa0a79`:

* [prepare_gfp_inputs.py](https://github.com/Ashtabula/alphafold_p/blob/25bafefc6cb0562610a08aae0600a22d18fa0a79/scripts/prepare_gfp_inputs.py), blob `277db6f7077e7e77492f70af0bff7500e7e7b2b3`: owner FASTA, official archive URL/checksum/extraction, ColabFold submission/poll/download and receipt generation.
* [benchmark_real_gfp.py](https://github.com/Ashtabula/alphafold_p/blob/25bafefc6cb0562610a08aae0600a22d18fa0a79/scripts/benchmark_real_gfp.py), blob `953e6856e56876c928a75296155d240956e5fcb5`: feature generation and first-Evoformer tensor capture from retained model_3_ptm/UniRef inputs, seed42, no templates, r0/r3.
* [setup_macos_env.py](https://github.com/Ashtabula/alphafold_p/blob/25bafefc6cb0562610a08aae0600a22d18fa0a79/scripts/setup_macos_env.py), blob `076611131733e545382af3f50e301bb07bb7a9a7`: existing chemical-table downloader and upstream fallback.
* [macos_coreml.py](https://github.com/Ashtabula/alphafold_p/blob/25bafefc6cb0562610a08aae0600a22d18fa0a79/alphafold/model/macos_coreml.py), blob `95e189613756ce16f876635e78d087bd08e309b5`: inspected complete runtime-weight Pair stack and extraction/layout/mask operations.

Then current browser reads completed for the official
[v2.3.2 parameter producer](https://raw.githubusercontent.com/google-deepmind/alphafold/v2.3.2/scripts/download_alphafold_params.sh),
[ColabFold v1.5.5 producer](https://raw.githubusercontent.com/sokrypton/ColabFold/v1.5.5/colabfold/colabfold.py),
and [official v2.3.2 Dockerfile](https://raw.githubusercontent.com/google-deepmind/alphafold/v2.3.2/docker/Dockerfile).
They identify respectively the official parameter archive, MSA ticket/result
protocol at api.colabfold.com, and pinned OpenStructure chemical table.

Exact distribution checks in this cycle:

* `https://storage.googleapis.com/alphafold/alphafold_params_2022-12-06.tar`: browser inaccessible without HTTP status; not an assertion that retained original input is unavailable. Successful retained retrieval/checksum receipts remain authoritative for local bytes.
* `https://api.colabfold.com`: GET root404; no new submission. A root404 does not test ticket endpoints or invalidate retained responses.
* `https://git.scicore.unibas.ch/schwede/openstructure/-/raw/7102c63615b64735c4941278d92b554ec94415f8/modules/mol/alg/src/stereo_chemical_props.txt`: browser inaccessible without HTTP status; prior Runner403 retained.
* `https://raw.githubusercontent.com/sokrypton/alphafold/main/alphafold/common/stereo_chemical_props.txt`: browser read actual bond/angle table successfully. Existing fallback source is mutable main; identity with pinned original is unverified.

No original inputs were manufactured. A missing processed feature or capture
would be a locally missing generated file, reproducible by the inspected
benchmark producer. The required capture exists. Current input/file hashes and
the unchanged C2 source-snapshot checks are saved in
`.loop/runtime/cycle3-input-admission.json`. Historical MSA byte identity remains
unverified. New native artifacts use supplied LOOP_BUILD_ROOT; historical
misplaced artifacts and failures remain retained.

During this cycle `benchmark_real_gfp.py` gained the optional
`--capture-extra-inputs` flag. Actual fresh r0/r3 full predictions generated
`cycle3-gpu-r0/first-extra-msa-tensors.npz` and
`cycle3-gpu-r3/first-extra-msa-tensors.npz` under supplied LOOP_BUILD_ROOT.
Both have SHA256 `c9fd49afc7f8c03dd33f3951b896d53dc98688adb7de05e1f76f05ef050f0ac5`.
They retain all5120 rows,238 residues,64 channels, binary masks, pair input and
complete original output arrays. All rows are masked for this retained GFP
input; nonzero masked representations are still kept. The r3 first-Evoformer
capture matches the retained C2 capture hash
`185edad8b2ca62cc51cd5ae5f358cb3656c40d3563d27b91c07f5f51ff140c6a`.
Both fresh full predictions compare bitwise with retained C2 pLDDT, positions
and atom masks. Individual capture/output gates and receipt hashes are in
`.loop/runtime/cycle3-gpu-r0-gate.json` and `cycle3-gpu-r3-gate.json`.
The source-only publication manifest binds the updated generator; generated
tensors remain outside Git. This is generation from retained authentic inputs,
not substitution for an unavailable original input.
