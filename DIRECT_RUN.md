Run from a private source clone on an Apple Silicon Mac with the verified Python
3.12 installation and native bridge available read-only. This launcher reuses
those installation assets; it does not build dependencies or download weights.
Dependencies include JAX, TensorFlow, Core ML Tools, OpenMM, PDBFixer and pytest.
Models are generated on the actual request and cached with source/shape/weight identity.

Configure once from the clone directory, replacing the paths with your assets:

```sh
python3 scripts/setup_direct_run.py --dependency-build /absolute/verified/build --inputs /absolute/gfp_inputs --stereo-properties /absolute/stereo_chemical_props.txt
python3 scripts/direct_run.py --mode verify
```

The dependency build must contain `cleanroom/venv`,
`native-main/site/coremltools/libcoremlpython.so`, and the immutable
`cleanroom/bridge/{source,build,activation}-gate.json` receipts. Setup and runtime
verify the accepted bridge hashes and receipt chain. The receipts include an
original source location; preserve that installation at its original location.
Arbitrarily relocating its venv or editing receipts is not supported. Supply your
own verified asset locations; source contains no machine-specific installation
paths. `direct_run.example.json` illustrates machine-local configuration, excluded
from Git. Configuration paths may be absolute or relative to the configuration
file. `ALPHAFOLD_DIRECT_CONFIG` selects another local configuration file. Explicit
output/cache/scratch paths must stay inside this clone's `.loop/runtime` directory
on the external volume.

Inputs must contain authentic `gfp.fasta`, `uniref.a3m`, and
`params/params_model_3_ptm.npz`. Setup verifies accepted SHA256 values and links
them as read-only inputs without copying weights. It stages the stereo properties
dependency into `alphafold/common`. User-supplied weights and alignments, binaries,
environments, local configuration, outputs and logs are excluded from source
publication. The standalone benchmark includes its separate fixed datasets.
`--control /absolute/parity-c7-cli-gpu` optionally configures archived-control
comparison; ordinary inference does not require that control.

Launch GFP in Terminal from the configured clone:

```sh
python3 scripts/direct_run.py
```

No Loop session or caller `LOOP_*` variables are required. The supervisor selects
the configured interpreter, sets local scratch/cache paths, runs the actual CLI
as a child, forwards stdout/stderr and saves both streams. It records signed child
status and exit/stream closure in a unique `supervisor-gfp-*/execution.json`.
Results appear in `direct-*-gfp-cli/gfp` under the configured build directory.
Startup does not rebuild or download the installation.

The demo uses model_3_ptm, seed42, template-free r3/four passes, subbatch16,
Main512/Extra5120, mask-derived compaction, verified native Main stack and CPU
AMBER. Static NE placement is recorded; this is not measured actual ANE utilization.
Memory estimates never veto execution. Actual recoverable allocation failures
retain exit75, numerical range failures retain exit65, and other nonzero CLI
statuses are preserved. Signals are recorded as signed returncodes and returned
to Terminal as 128+signal without inventing OOM evidence or retrying. Apple-managed
internal write/cache paths cannot all be redirected; reports disclose observed
paths and internal/external free space.

For another supported template-free monomer, supply a single FASTA and authentic
precomputed A3M without artificial sequence or depth truncation:

```sh
python3 scripts/direct_run.py -- --fasta /absolute/target.fasta --msa /absolute/target.a3m
```

Add `--label unique-name` after `--` to choose an output label. Existing labels are
refused to preserve evidence. For normal CLI options, use
`python3 scripts/direct_run.py --mode cli -- <run_alphafold.py arguments>` with
explicit data/output/precomputed-MSA arguments. Native Main bridge activation
also works with `--coreml_experimental_native_main=true`; default route flags
remain unchanged. This does not promise capacity or accuracy for every input.
