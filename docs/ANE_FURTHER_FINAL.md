# GFP Rank 1 native Main closeout

The Rank 1 two-slot IOSurface candidate completes Main with folded MSA LayerNorm,
shared runtime weights, public Core ML optimization hints and GPU low precision
accumulation disabled. Extra MSA offload is NO-GO and is not integrated; no
GPU/host-only Extra rewrite is pursued. All flags remain default OFF, the stock
FP32 path remains available, and native errors replay from untouched full inputs.

## Performance and attribution

Retained Cycle 2 ABBA r3 warm pooled untrimmed medians: 43.050965 s NE versus
archived accepted ANE 46.467757 s, a reduction of 3.416792 s (7.353%). This
comparison is NONCONTEMPORANEOUS. No archived baseline was rerun in Cycle 3.
No baseline job was dispatched. The second attempted candidate automatically
fell back to the full GPU path after a preparation error; its output and timings
are retained as failed-candidate recovery evidence and excluded from acceptance
and performance comparisons.
Matched contemporaneous GPU ablation: 46.759577 s, giving 3.708612 s observed
advantage. Native Main medians: 27.779138 s NE / 30.748290 s GPU, reduction
2.969152 s. MSA stage: 2.575720 s / 5.423687 s, reduction 2.847968 s.
Non-Main residual medians: 15.575448 s / 16.133576 s, so the entire full-model
difference cannot be attributed to ANE. Ten warm observations per route are
nested in two blocks, with NE block drift 1.059957 s and GPU drift 1.431320 s;
all samples, cold runs and block variability remain in Cycle 2 artifacts.
Runtime ANE utilization, internal native fallback and energy remain UNMEASURED.
Static MLComputePlan assignment is not measured hardware utilization.

## Retained failures and Extra NO-GO

Cycle 1's first per-layer output-backing implementation was numerically valid
but regressed badly at r0 (18.600204 s NE median). The verified two-slot repair
reduced the allocation footprint; cache/traffic causality remains unmeasured.
Cycle 2's first Extra attempt failed on locked IOSurface byte access; the error
and repaired component observations remain. Serial Extra NE lost to serial GPU;
overlap did not offer a sufficiently useful gain. The failed Extra promotion
gate remains FAIL and never authorizes integration. Serial Extra NE lost to
serial GPU; NE overlap was faster but projected only 0.267 s versus split GPU
or 0.498 s versus fused GPU over 16 blocks, below observed r3 block variability.
Historical failures were
not overwritten and are not reclassified as success by this closeout.
The Cycle 1 folded-weight shape failures and rejected folded-2D route also
remain in the Cycle 1 rejected_candidates records, with exact hashes.

Cycle 3's initial native prediction completed, but AMBER stopped because the
checkout lacked stereo_chemical_props.txt. The original report remains FAIL.
The exact retained accepted-CLI table was restored (SHA256
24510899eeb49167cffedec8fa45363a4d08279c0c637a403b452f7d0ac09451).
This is the retained community fallback; equivalence to original pinned upstream
bytes remains unverified. The entry point has no resume support, so a clean
candidate end-to-end retry follows this prerequisite repair. The completed
initial prediction is reused as an exact structure determinism control.
The second attempt completed CPU AMBER but failed native integration gates:
an optional logging query requested an implicit compiled path on a graph created
with skip_model_load=True, causing preparation fallback. Its FAIL report is
retained separately. The query is now nonblocking and a targeted regression
reproduces this exception. Only the final fresh candidate with every native
gate satisfied is acceptance evidence.

## Actual CLI, CPU AMBER and crystals

Candidate CLI status: PASS; elapsed 74.501296 s (includes preparation and CPU relaxation; not a warm benchmark). Peak RSS 6.061 GiB. Thermal states nominal / nominal.

Actual entrypoint argv (the harness selects and verifies the bridge before Core ML imports):

```json
[
  "/Volumes/WD/Codes/loop/LOOP_WORKSPACE_ROOT/alphafold_p/alphafold_ane_further_reviewed_20261201_113037_343299Z/run_alphafold.py",
  "--fasta_paths=/Volumes/WD/Codes/loop/LOOP_WORKSPACE_ROOT/alphafold_p/alphafold_ane_further_reviewed_20261201_113037_343299Z/.loop/runtime/runner/c9129c340c178753cb600857a33d9c1f/build/gfp_inputs/gfp.fasta",
  "--data_dir=/Volumes/WD/Codes/loop/LOOP_WORKSPACE_ROOT/alphafold_p/alphafold_ane_further_reviewed_20261201_113037_343299Z/.loop/runtime/runner/c9129c340c178753cb600857a33d9c1f/build/gfp_inputs",
  "--output_dir=/Volumes/WD/Codes/loop/LOOP_WORKSPACE_ROOT/alphafold_p/alphafold_ane_further_reviewed_20261201_113037_343299Z/.loop/runtime/runner/c9129c340c178753cb600857a33d9c1f/build/further-c3-cli-final",
  "--model_preset=monomer_ptm",
  "--models_to_run=model_3_ptm",
  "--random_seed=42",
  "--use_precomputed_msas=true",
  "--use_templates=false",
  "--sequential_model_loading=true",
  "--subbatch_size=16",
  "--use_coreml=true",
  "--coreml_precision=fp16",
  "--coreml_compute_units=CPU_AND_GPU",
  "--use_gpu_relax=false",
  "--models_to_relax=best",
  "--coreml_compact_main_msa=true",
  "--coreml_experimental_ane_main_stack=true",
  "--coreml_experimental_native_main=true"
]
```

Direct CLI selection additionally uses `--coreml_experimental_fp16_bridge=true` before imports; `--coreml_experimental_native_main=true` selects the Rank 1 bridge rather than Cycle 7.

AMBER: {"initial_energy": 5507.863769754926, "final_energy": -4720.817276100113, "attempts": 1.0, "rmsd": 0.3895231619423492}; CPU: True; violations {"model_3_ptm_pred_0": {"remaining_violations": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "remaining_violations_count": 0.0}}.

Fixed Cycle 6 contract: 238/238 CA, aligned CA RMSD <=0.03511813 Angstrom, mean pLDDT delta <=0.1, pTM delta <=0.001 for unrelaxed and relaxed outputs against hash-verified archived production GPU CLI controls.

```json
{
  "status": "PASS",
  "gates": {
    "candidate_cli_gates": true,
    "archived_control_gates": true,
    "retained_evidence_unchanged": true,
    "partial_prediction_reused_as_exact_control": true,
    "unrelaxed_accuracy": true,
    "unrelaxed_plddt": true,
    "relaxed_accuracy": true,
    "relaxed_plddt": true,
    "mean_plddt_delta": true,
    "ptm_delta": true,
    "both_structures_all_crystals": true,
    "crystal_hashes_exact": true
  },
  "engineering_acceptance": "NOT_ESTABLISHED",
  "comparisons": {
    "unrelaxed": {
      "ca_rmsd_angstrom": 0.002736185469516062,
      "ca_coverage": 238,
      "tm_score": 0.9999997711394383,
      "sha256": {
        "/Volumes/WD/Codes/loop/LOOP_WORKSPACE_ROOT/alphafold_p/alphafold_ane_further_reviewed_20261201_113037_343299Z/.loop/runtime/runner/c9129c340c178753cb600857a33d9c1f/build/further-c3-cli-final/gfp/unrelaxed_model_3_ptm_pred_0.pdb": "8b64559c134720760f478e9c2fc4c1e082132f5830f7801eec173cca2f456dbc",
        "/Volumes/WD/Codes/loop/LOOP_WORKSPACE_ROOT/alphafold_p/alphafold_ane_gpu_parity_20261201_015150_222388Z/.loop/runtime/runner/d3b0750b69640650cab32a4ce644fa32/build/parity-c7-cli-gpu/gfp/unrelaxed_model_3_ptm_pred_0.pdb": "0bd149e2f8a53cd1cb194a04afa3227e2fc5df1a35f14daa8648acaeab653a88"
      },
      "pdb_mean_plddt_delta": 0.0021848739495595737
    },
    "relaxed": {
      "ca_rmsd_angstrom": 0.011331776750138179,
      "ca_coverage": 238,
      "tm_score": 0.9999960749142168,
      "sha256": {
        "/Volumes/WD/Codes/loop/LOOP_WORKSPACE_ROOT/alphafold_p/alphafold_ane_further_reviewed_20261201_113037_343299Z/.loop/runtime/runner/c9129c340c178753cb600857a33d9c1f/build/further-c3-cli-final/gfp/relaxed_model_3_ptm_pred_0.pdb": "60d78ead5bfc2548de9002c82a304071b7ff7393a8fda7a13884d3ada2c7a70a",
        "/Volumes/WD/Codes/loop/LOOP_WORKSPACE_ROOT/alphafold_p/alphafold_ane_gpu_parity_20261201_015150_222388Z/.loop/runtime/runner/d3b0750b69640650cab32a4ce644fa32/build/parity-c7-cli-gpu/gfp/relaxed_model_3_ptm_pred_0.pdb": "1c2b0dca5c92aa88cc044c327f1f34933da176e363640a9bcba08ce7a07fed7c"
      },
      "pdb_mean_plddt_delta": 0.0021848739495595737
    }
  },
  "mean_plddt_delta": 0.0022325247847447827,
  "ptm_delta": 8.888229602099784e-06,
  "crystals": {
    "engineering_acceptance": "NOT_VERIFIED",
    "references": {
      "1GFL": {
        "url": "https://files.rcsb.org/download/1GFL.pdb",
        "sha256": "60eb370ad1a2c7c63382399d8655e0448fc29acc2a436e1a6112a5d599390d6f",
        "residue_policy": "chain A standard amino acids and MSE mapped to M with CA; CRO and missing residues excluded"
      },
      "1W7S": {
        "url": "https://files.rcsb.org/download/1W7S.pdb",
        "sha256": "0e2c585767084f047fd0a00dce474e9af576f9fbda30b95d96feadc9493d4d1d",
        "residue_policy": "chain A standard amino acids and MSE mapped to M with CA; CRO and missing residues excluded"
      },
      "1EMA": {
        "url": "https://files.rcsb.org/download/1EMA.pdb",
        "sha256": "f1b9fdc2b871cc41f21f645a21b4948ce12d79b29197256330b108c9b503b088",
        "residue_policy": "chain A standard amino acids and MSE mapped to M with CA; CRO and missing residues excluded"
      }
    },
    "predictions": {
      "/Volumes/WD/Codes/loop/LOOP_WORKSPACE_ROOT/alphafold_p/alphafold_ane_further_reviewed_20261201_113037_343299Z/.loop/runtime/runner/c9129c340c178753cb600857a33d9c1f/build/further-c3-cli-final/gfp/unrelaxed_model_3_ptm_pred_0.pdb": {
        "sha256": "8b64559c134720760f478e9c2fc4c1e082132f5830f7801eec173cca2f456dbc",
        "comparisons": {
          "1GFL": {
            "ca_rmsd_angstrom": 0.4597966723654514,
            "tm_normalized_prediction": 0.9606022459067136,
            "tm_normalized_reference": 0.993833884628195,
            "prediction_residues": 238,
            "reference_residues": 230,
            "aligned_residues": 230,
            "prediction_alignment_coverage": 0.9663865546218487,
            "reference_alignment_coverage": 1.0,
            "aligned_sequence_identity": 0.991304347826087,
            "alignment_prediction": "MSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGKLPVPWPTLVTTFSYGVQCFSRYPDHMKQHDFFKSAMPEGYVQERTIFFKDDGNYKTRAEVKFEGDTLVNRIELKGIDFKEDGNILGHKLEYNYNSHNVYIMADKQKNGIKVNFKIRHNIEDGSVQLADHYQQNTPIGDGPVLLPDNHYLSTQSALSKDPNEKRDHMVLLEFVTAAGITHGMDELYK",
            "alignment_reference": "ASKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGKLPVPWPTLVTTFSYGVQCFSRYPDHMKRHDFFKSAMPEGYVQERTIFFKDDGNYKTRAEVKFEGDTLVNRIELKGIDFKEDGNILGHKLEYNYNSHNVYIMADKQKNGIKVNFKIRHNIEDGSVQLADHYQQNTPIGDGPVLLPDNHYLSTQSALSKDPNEKRDHMVLLEFVTAAGIT--------"
          },
          "1W7S": {
            "ca_rmsd_angstrom": 0.43463545612812593,
            "tm_normalized_prediction": 0.9489697718900546,
            "tm_normalized_reference": 0.9947512367566802,
            "prediction_residues": 238,
            "reference_residues": 227,
            "aligned_residues": 227,
            "prediction_alignment_coverage": 0.9537815126050421,
            "reference_alignment_coverage": 1.0,
            "aligned_sequence_identity": 0.9955947136563876,
            "alignment_prediction": "MSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGKLPVPWPTLVTTFSYGVQCFSRYPDHMKQHDFFKSAMPEGYVQERTIFFKDDGNYKTRAEVKFEGDTLVNRIELKGIDFKEDGNILGHKLEYNYNSHNVYIMADKQKNGIKVNFKIRHNIEDGSVQLADHYQQNTPIGDGPVLLPDNHYLSTQSALSKDPNEKRDHMVLLEFVTAAGITHGMDELYK",
            "alignment_reference": "-SKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGKLPVPWPTLVTTF---VQCFSRYPDHMKRHDFFKSAMPEGYVQERTIFFKDDGNYKTRAEVKFEGDTLVNRIELKGIDFKEDGNILGHKLEYNYNSHNVYIMADKQKNGIKVNFKIRHNIEDGSVQLADHYQQNTPIGDGPVLLPDNHYLSTQSALSKDPNEKRDHMVLLEFVTAAGITH-------"
          },
          "1EMA": {
            "ca_rmsd_angstrom": 0.3416429478499481,
            "tm_normalized_prediction": 0.9420872663647588,
            "tm_normalized_reference": 0.9963347967423142,
            "prediction_residues": 238,
            "reference_residues": 225,
            "aligned_residues": 225,
            "prediction_alignment_coverage": 0.9453781512605042,
            "reference_alignment_coverage": 1.0,
            "aligned_sequence_identity": 0.9955555555555555,
            "alignment_prediction": "MSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGKLPVPWPTLVTTFSYGVQCFSRYPDHMKQHDFFKSAMPEGYVQERTIFFKDDGNYKTRAEVKFEGDTLVNRIELKGIDFKEDGNILGHKLEYNYNSHNVYIMADKQKNGIKVNFKIRHNIEDGSVQLADHYQQNTPIGDGPVLLPDNHYLSTQSALSKDPNEKRDHMVLLEFVTAAGITHGMDELYK",
            "alignment_reference": "-SKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGKLPVPWPTLVTTF---VQCFSRYPDHMKRHDFFKSAMPEGYVQERTIFFKDDGNYKTRAEVKFEGDTLVNRIELKGIDFKEDGNILGHKLEYNYNSHNVYIMADKQKNGIKVNFKIRHNIEDGSVQLADHYQQNTPIGDGPVLLPDNHYLSTQSALSKDPNEKRDHMVLLEFVTAAGI---------"
          }
        },
        "beta_analysis": {
          "method": "DSSP-like energy and TestBridge; bridge-contiguous grouping with gaps <=2",
          "full_dssp_assignment": false,
          "bridge_count": 95,
          "parallel_bridges": 10,
          "antiparallel_bridges": 85,
          "strand_residue_ranges": [
            [
              11,
              22
            ],
            [
              25,
              36
            ],
            [
              41,
              48
            ],
            [
              92,
              100
            ],
            [
              105,
              115
            ],
            [
              118,
              128
            ],
            [
              148,
              155
            ],
            [
              160,
              171
            ],
            [
              176,
              187
            ],
            [
              199,
              208
            ],
            [
              217,
              227
            ]
          ],
          "strand_count": 11,
          "strand_graph_edges": [
            [
              0,
              1
            ],
            [
              0,
              5
            ],
            [
              1,
              2
            ],
            [
              2,
              10
            ],
            [
              3,
              4
            ],
            [
              3,
              8
            ],
            [
              4,
              5
            ],
            [
              6,
              7
            ],
            [
              6,
              9
            ],
            [
              7,
              8
            ],
            [
              9,
              10
            ]
          ],
          "strand_graph_degrees": {
            "0": 2,
            "1": 2,
            "2": 2,
            "3": 2,
            "4": 2,
            "5": 2,
            "6": 2,
            "7": 2,
            "8": 2,
            "9": 2,
            "10": 2
          },
          "closed_11_cycle": true
        }
      },
      "/Volumes/WD/Codes/loop/LOOP_WORKSPACE_ROOT/alphafold_p/alphafold_ane_further_reviewed_20261201_113037_343299Z/.loop/runtime/runner/c9129c340c178753cb600857a33d9c1f/build/further-c3-cli-final/gfp/relaxed_model_3_ptm_pred_0.pdb": {
        "sha256": "60d78ead5bfc2548de9002c82a304071b7ff7393a8fda7a13884d3ada2c7a70a",
        "comparisons": {
          "1GFL": {
            "ca_rmsd_angstrom": 0.4720764821929644,
            "tm_normalized_prediction": 0.960288011307303,
            "tm_normalized_reference": 0.9934983411066669,
            "prediction_residues": 238,
            "reference_residues": 230,
            "aligned_residues": 230,
            "prediction_alignment_coverage": 0.9663865546218487,
            "reference_alignment_coverage": 1.0,
            "aligned_sequence_identity": 0.991304347826087,
            "alignment_prediction": "MSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGKLPVPWPTLVTTFSYGVQCFSRYPDHMKQHDFFKSAMPEGYVQERTIFFKDDGNYKTRAEVKFEGDTLVNRIELKGIDFKEDGNILGHKLEYNYNSHNVYIMADKQKNGIKVNFKIRHNIEDGSVQLADHYQQNTPIGDGPVLLPDNHYLSTQSALSKDPNEKRDHMVLLEFVTAAGITHGMDELYK",
            "alignment_reference": "ASKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGKLPVPWPTLVTTFSYGVQCFSRYPDHMKRHDFFKSAMPEGYVQERTIFFKDDGNYKTRAEVKFEGDTLVNRIELKGIDFKEDGNILGHKLEYNYNSHNVYIMADKQKNGIKVNFKIRHNIEDGSVQLADHYQQNTPIGDGPVLLPDNHYLSTQSALSKDPNEKRDHMVLLEFVTAAGIT--------"
          },
          "1W7S": {
            "ca_rmsd_angstrom": 0.44007173006245065,
            "tm_normalized_prediction": 0.9487821445887057,
            "tm_normalized_reference": 0.9945438437366122,
            "prediction_residues": 238,
            "reference_residues": 227,
            "aligned_residues": 227,
            "prediction_alignment_coverage": 0.9537815126050421,
            "reference_alignment_coverage": 1.0,
            "aligned_sequence_identity": 0.9955947136563876,
            "alignment_prediction": "MSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGKLPVPWPTLVTTFSYGVQCFSRYPDHMKQHDFFKSAMPEGYVQERTIFFKDDGNYKTRAEVKFEGDTLVNRIELKGIDFKEDGNILGHKLEYNYNSHNVYIMADKQKNGIKVNFKIRHNIEDGSVQLADHYQQNTPIGDGPVLLPDNHYLSTQSALSKDPNEKRDHMVLLEFVTAAGITHGMDELYK",
            "alignment_reference": "-SKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGKLPVPWPTLVTTF---VQCFSRYPDHMKRHDFFKSAMPEGYVQERTIFFKDDGNYKTRAEVKFEGDTLVNRIELKGIDFKEDGNILGHKLEYNYNSHNVYIMADKQKNGIKVNFKIRHNIEDGSVQLADHYQQNTPIGDGPVLLPDNHYLSTQSALSKDPNEKRDHMVLLEFVTAAGITH-------"
          },
          "1EMA": {
            "ca_rmsd_angstrom": 0.34597082691572667,
            "tm_normalized_prediction": 0.9419989444255221,
            "tm_normalized_reference": 0.9962362001804113,
            "prediction_residues": 238,
            "reference_residues": 225,
            "aligned_residues": 225,
            "prediction_alignment_coverage": 0.9453781512605042,
            "reference_alignment_coverage": 1.0,
            "aligned_sequence_identity": 0.9955555555555555,
            "alignment_prediction": "MSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGKLPVPWPTLVTTFSYGVQCFSRYPDHMKQHDFFKSAMPEGYVQERTIFFKDDGNYKTRAEVKFEGDTLVNRIELKGIDFKEDGNILGHKLEYNYNSHNVYIMADKQKNGIKVNFKIRHNIEDGSVQLADHYQQNTPIGDGPVLLPDNHYLSTQSALSKDPNEKRDHMVLLEFVTAAGITHGMDELYK",
            "alignment_reference": "-SKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGKLPVPWPTLVTTF---VQCFSRYPDHMKRHDFFKSAMPEGYVQERTIFFKDDGNYKTRAEVKFEGDTLVNRIELKGIDFKEDGNILGHKLEYNYNSHNVYIMADKQKNGIKVNFKIRHNIEDGSVQLADHYQQNTPIGDGPVLLPDNHYLSTQSALSKDPNEKRDHMVLLEFVTAAGI---------"
          }
        },
        "beta_analysis": {
          "method": "DSSP-like energy and TestBridge; bridge-contiguous grouping with gaps <=2",
          "full_dssp_assignment": false,
          "bridge_count": 95,
          "parallel_bridges": 10,
          "antiparallel_bridges": 85,
          "strand_residue_ranges": [
            [
              11,
              22
            ],
            [
              25,
              36
            ],
            [
              41,
              48
            ],
            [
              92,
              100
            ],
            [
              105,
              115
            ],
            [
              118,
              128
            ],
            [
              148,
              155
            ],
            [
              160,
              171
            ],
            [
              176,
              187
            ],
            [
              199,
              208
            ],
            [
              217,
              227
            ]
          ],
          "strand_count": 11,
          "strand_graph_edges": [
            [
              0,
              1
            ],
            [
              0,
              5
            ],
            [
              1,
              2
            ],
            [
              2,
              10
            ],
            [
              3,
              4
            ],
            [
              3,
              8
            ],
            [
              4,
              5
            ],
            [
              6,
              7
            ],
            [
              6,
              9
            ],
            [
              7,
              8
            ],
            [
              9,
              10
            ]
          ],
          "strand_graph_degrees": {
            "0": 2,
            "1": 2,
            "2": 2,
            "3": 2,
            "4": 2,
            "5": 2,
            "6": 2,
            "7": 2,
            "8": 2,
            "9": 2,
            "10": 2
          },
          "closed_11_cycle": true
        }
      }
    }
  },
  "candidate_report_sha256": "18f9c40bc1cd89574459a7b1afd67f6515f45fa825c630e7fae6fbc8bdb73ed3",
  "archived_report_sha256": "05e1a582a35d0b4b9baae9ee3afe287eba71294025cad404c925248aa907097a"
}
```

## On-demand preparation, storage and identity

No prebuilt probe report is a CLI input. All three models are converted and compiled from current runtime weights under runtime.work_dir. Model paths below are actual Core ML compiler return paths; any additional Apple-managed cache writes are not exhaustively observable or redirected by task scratch variables.

```json
{
  "io_dtype": "float16",
  "weight_dtype": "float16",
  "verified_fp16_bridge": true,
  "models": [
    {
      "stage": "row_col",
      "conversion_s": 0.36919929197756574,
      "compute_units": "ComputeUnit.CPU_AND_GPU",
      "runtime_weights": true,
      "apple_managed_compiled_path_unavailable": "This model was not loaded or compiled with the Core ML Framework.",
      "conversion_includes_implicit_compile_load": false,
      "compilation_s": 0.05209874996216968,
      "compiled_path": "/Volumes/WD/Codes/loop/LOOP_WORKSPACE_ROOT/alphafold_p/alphafold_ane_further_reviewed_20261201_113037_343299Z/.loop/runtime/runner/c9129c340c178753cb600857a33d9c1f/build/coreml_hybrid_cache/main_stack_fp16_1796131297928500000/row_col.mlmodelc",
      "model_loading_s": 1.6705598682165146e-07,
      "compute_plan": [
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios16.reduce_mean",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.sub",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.mul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios16.reduce_mean",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.add",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.rsqrt",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.mul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.mul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.add",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios16.reduce_mean",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.sub",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.mul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios16.reduce_mean",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.add",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.rsqrt",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.mul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.mul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.add",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.matmul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.transpose",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.expand_dims",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.matmul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.reshape",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.matmul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.reshape",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.matmul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.reshape",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.cast",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.sub",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.mul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.expand_dims",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.add",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.expand_dims",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.transpose",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.transpose",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.transpose",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.scaled_dot_product_attention",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios16.reduce_sum",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.greater",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios16.reduce_mean",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.transpose",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "select",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.transpose",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.reshape",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.matmul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.add",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.sigmoid",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.mul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.matmul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.add",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.add",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.transpose",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios16.reduce_mean",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.sub",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.mul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios16.reduce_mean",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.add",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.rsqrt",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.mul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.mul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.add",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.matmul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.reshape",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.matmul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.reshape",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.matmul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.reshape",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.transpose",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.sub",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.mul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.expand_dims",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.expand_dims",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.transpose",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.transpose",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.transpose",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.scaled_dot_product_attention",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios16.reduce_sum",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.greater",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios16.reduce_mean",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.transpose",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "select",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.transpose",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.reshape",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.matmul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.add",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.sigmoid",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.mul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.matmul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.add",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.transpose",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.add",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "identity",
          "preferred": "MLGPUComputeDevice"
        }
      ],
      "typed_device_op_counts": {
        "MLGPUComputeDevice": 91
      }
    },
    {
      "stage": "msa",
      "conversion_s": 0.10628045903285965,
      "compute_units": "ComputeUnit.CPU_AND_NE",
      "runtime_weights": true,
      "apple_managed_compiled_path_unavailable": "This model was not loaded or compiled with the Core ML Framework.",
      "conversion_includes_implicit_compile_load": false,
      "compilation_s": 0.019360125006642193,
      "compiled_path": "/Volumes/WD/Codes/loop/LOOP_WORKSPACE_ROOT/alphafold_p/alphafold_ane_further_reviewed_20261201_113037_343299Z/.loop/runtime/runner/c9129c340c178753cb600857a33d9c1f/build/coreml_hybrid_cache/main_stack_fp16_1796131297928500000/msa.mlmodelc",
      "model_loading_s": 8.300412446260452e-08,
      "compute_plan": [
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.layer_norm",
          "preferred": "MLNeuralEngineComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.matmul",
          "preferred": "MLNeuralEngineComputeDevice"
        },
        {
          "op": "ios18.add",
          "preferred": "MLNeuralEngineComputeDevice"
        },
        {
          "op": "ios18.relu",
          "preferred": "MLNeuralEngineComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.matmul",
          "preferred": "MLNeuralEngineComputeDevice"
        },
        {
          "op": "ios18.add",
          "preferred": "MLNeuralEngineComputeDevice"
        },
        {
          "op": "ios18.add",
          "preferred": "MLNeuralEngineComputeDevice"
        },
        {
          "op": "identity",
          "preferred": "MLNeuralEngineComputeDevice"
        }
      ],
      "typed_device_op_counts": {
        "MLNeuralEngineComputeDevice": 7
      }
    },
    {
      "stage": "opm_pair",
      "conversion_s": 0.5276147089898586,
      "compute_units": "ComputeUnit.CPU_AND_GPU",
      "runtime_weights": true,
      "apple_managed_compiled_path_unavailable": "This model was not loaded or compiled with the Core ML Framework.",
      "conversion_includes_implicit_compile_load": false,
      "compilation_s": 0.04134420899208635,
      "compiled_path": "/Volumes/WD/Codes/loop/LOOP_WORKSPACE_ROOT/alphafold_p/alphafold_ane_further_reviewed_20261201_113037_343299Z/.loop/runtime/runner/c9129c340c178753cb600857a33d9c1f/build/coreml_hybrid_cache/main_stack_fp16_1796131297928500000/opm_pair.mlmodelc",
      "model_loading_s": 8.300412446260452e-08,
      "compute_plan": [
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios16.reduce_mean",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.sub",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.mul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios16.reduce_mean",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.add",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.rsqrt",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.mul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.mul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.add",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.cast",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.expand_dims",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.matmul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.add",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.mul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.matmul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.add",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.mul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.transpose",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.reshape",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.reshape",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.matmul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.reshape",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.transpose",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.reshape",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.matmul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.add",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.matmul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.add",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.expand_dims",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.real_div",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.add",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios16.reduce_mean",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.sub",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.mul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios16.reduce_mean",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.add",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.rsqrt",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.mul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.mul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.add",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.cast",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.expand_dims",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.matmul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.add",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.mul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.matmul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.add",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.sigmoid",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.mul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.matmul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.add",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.mul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.matmul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.add",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.sigmoid",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.mul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.transpose",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.transpose",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.matmul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.transpose",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios16.reduce_mean",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.sub",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.mul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios16.reduce_mean",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.add",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.rsqrt",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.mul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.mul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.add",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.matmul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.add",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.matmul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.add",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.sigmoid",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.mul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.add",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios16.reduce_mean",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.sub",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.mul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios16.reduce_mean",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.add",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.rsqrt",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.mul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.mul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.add",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.matmul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.add",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.mul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.matmul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.add",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.sigmoid",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.mul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.matmul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.add",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.mul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.matmul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.add",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.sigmoid",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.mul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.transpose",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.transpose",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.matmul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.transpose",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios16.reduce_mean",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.sub",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.mul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios16.reduce_mean",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.add",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.rsqrt",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.mul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.mul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.add",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.matmul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.add",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.matmul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.add",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.sigmoid",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.mul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.add",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios16.reduce_mean",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.sub",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.mul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios16.reduce_mean",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.add",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.rsqrt",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.mul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.mul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.add",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.matmul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.transpose",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.expand_dims",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.matmul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.reshape",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.matmul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.reshape",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.matmul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.reshape",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.sub",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.mul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.expand_dims",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.add",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.expand_dims",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.transpose",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.transpose",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.transpose",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.scaled_dot_product_attention",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios16.reduce_sum",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.greater",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios16.reduce_mean",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.transpose",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "select",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.transpose",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.reshape",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.matmul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.add",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.sigmoid",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.mul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.matmul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.add",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.add",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.transpose",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios16.reduce_mean",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.sub",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.mul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios16.reduce_mean",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.add",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.rsqrt",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.mul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.mul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.add",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.matmul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.transpose",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.expand_dims",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.matmul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.reshape",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.matmul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.reshape",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.matmul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.reshape",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.transpose",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.sub",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.mul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.expand_dims",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.add",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.expand_dims",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.transpose",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.transpose",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.transpose",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.scaled_dot_product_attention",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios16.reduce_sum",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.greater",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios16.reduce_mean",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.transpose",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "select",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.transpose",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.reshape",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.matmul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.add",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.sigmoid",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.mul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.matmul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.add",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.transpose",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.add",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios16.reduce_mean",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.sub",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.mul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios16.reduce_mean",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.add",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.rsqrt",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.mul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.mul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.add",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.matmul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.add",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.relu",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "const",
          "preferred": "Unknown"
        },
        {
          "op": "ios18.matmul",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.add",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "ios18.add",
          "preferred": "MLGPUComputeDevice"
        },
        {
          "op": "identity",
          "preferred": "MLGPUComputeDevice"
        }
      ],
      "typed_device_op_counts": {
        "MLGPUComputeDevice": 219
      }
    }
  ],
  "work_dir": "/Volumes/WD/Codes/loop/LOOP_WORKSPACE_ROOT/alphafold_p/alphafold_ane_further_reviewed_20261201_113037_343299Z/.loop/runtime/runner/c9129c340c178753cb600857a33d9c1f/build/coreml_hybrid_cache/main_stack_fp16_1796131297928500000",
  "native_loop": true,
  "strip_unused_inputs": true,
  "msa_lowering": "folded",
  "bridge": {
    "path": "/Volumes/WD/Codes/loop/LOOP_WORKSPACE_ROOT/alphafold_p/alphafold_ane_further_reviewed_20261201_113037_343299Z/.loop/runtime/runner/c9129c340c178753cb600857a33d9c1f/build/native-main/site/coremltools/libcoremlpython.so",
    "sha256": "e52538f002edef53ac70515d3634065de848c73fe2991cb2d3a001cb6f73701b"
  },
  "native_load_and_weight_prewrap_s": 0.21897570905275643,
  "optimization_hints": true,
  "allowLowPrecisionAccumulationOnGPU": false,
  "output_backings": "two-slot IOSurface"
}
```

For the native route, the per-stage Python model_loading_s fields are no-op Python overhead; actual loading of all three models plus native weight prewrapping is measured once in native_load_and_weight_prewrap_s. No claim of per-stage native load timing is made.

Actual Apple-managed compiled paths observed for base-runtime models (internal Core ML writes are not redirected by the task scratch variables):

```json
{
  "evoformer_pair_stack_fused": "/var/folders/ln/wndplfxn3gj_0z468hd8vf6m0000gn/T/tmpezcbv677.mlmodelc",
  "evoformer_msa_opm_fused": "/var/folders/ln/wndplfxn3gj_0z468hd8vf6m0000gn/T/tmp1f78nzoi.mlmodelc",
  "extra_msa_row_attn_fused": "/var/folders/ln/wndplfxn3gj_0z468hd8vf6m0000gn/T/tmp69s4wmmo.mlmodelc",
  "extra_msa_col_global_attn_fused": "/var/folders/ln/wndplfxn3gj_0z468hd8vf6m0000gn/T/tmpzfcbjkra.mlmodelc",
  "extra_msa_trans_opm_fused": "/var/folders/ln/wndplfxn3gj_0z468hd8vf6m0000gn/T/tmpthgm6vpm.mlmodelc"
}
```

Storage and authenticated input/binary provenance:

```json
{
  "storage_before": {
    "/": {
      "total": 245107195904,
      "used": 212621205504,
      "free": 32485990400
    },
    "/Volumes/WD/Codes/loop/LOOP_WORKSPACE_ROOT/alphafold_p/alphafold_ane_further_reviewed_20261201_113037_343299Z/.loop/runtime/runner/c9129c340c178753cb600857a33d9c1f/build": {
      "total": 999995129856,
      "used": 239562575872,
      "free": 760432553984
    }
  },
  "storage_after": {
    "/": {
      "total": 245107195904,
      "used": 212622512128,
      "free": 32484683776
    },
    "/Volumes/WD/Codes/loop/LOOP_WORKSPACE_ROOT/alphafold_p/alphafold_ane_further_reviewed_20261201_113037_343299Z/.loop/runtime/runner/c9129c340c178753cb600857a33d9c1f/build": {
      "total": 999995129856,
      "used": 239607398400,
      "free": 760387731456
    }
  },
  "provenance": {
    "/Volumes/WD/Codes/loop/LOOP_WORKSPACE_ROOT/alphafold_p/alphafold_ane_gpu_parity_20261201_015150_222388Z/.loop/runtime/runner/d3b0750b69640650cab32a4ce644fa32/build/parity-c7-cli-gpu/report.json": "05e1a582a35d0b4b9baae9ee3afe287eba71294025cad404c925248aa907097a",
    "/Volumes/WD/Codes/loop/LOOP_WORKSPACE_ROOT/alphafold_p/alphafold_ane_gpu_parity_20261201_015150_222388Z/.loop/runtime/runner/d3b0750b69640650cab32a4ce644fa32/build/parity-c7-cli-gpu/gfp/unrelaxed_model_3_ptm_pred_0.pdb": "0bd149e2f8a53cd1cb194a04afa3227e2fc5df1a35f14daa8648acaeab653a88",
    "/Volumes/WD/Codes/loop/LOOP_WORKSPACE_ROOT/alphafold_p/alphafold_ane_gpu_parity_20261201_015150_222388Z/.loop/runtime/runner/d3b0750b69640650cab32a4ce644fa32/build/parity-c7-cli-gpu/gfp/relaxed_model_3_ptm_pred_0.pdb": "1c2b0dca5c92aa88cc044c327f1f34933da176e363640a9bcba08ce7a07fed7c",
    "/Volumes/WD/Codes/loop/LOOP_WORKSPACE_ROOT/alphafold_p/alphafold_ane_gpt_20261130_185010_650856Z/.loop/runtime/runner/8e932f85d1e5b6c3508f1abf50c3ed21/build/structure-analysis/1EMA.pdb": "f1b9fdc2b871cc41f21f645a21b4948ce12d79b29197256330b108c9b503b088",
    "/Volumes/WD/Codes/loop/LOOP_WORKSPACE_ROOT/alphafold_p/alphafold_ane_gpt_20261130_185010_650856Z/.loop/runtime/runner/8e932f85d1e5b6c3508f1abf50c3ed21/build/structure-analysis/1GFL.pdb": "60eb370ad1a2c7c63382399d8655e0448fc29acc2a436e1a6112a5d599390d6f",
    "/Volumes/WD/Codes/loop/LOOP_WORKSPACE_ROOT/alphafold_p/alphafold_ane_gpt_20261130_185010_650856Z/.loop/runtime/runner/8e932f85d1e5b6c3508f1abf50c3ed21/build/structure-analysis/1W7S.pdb": "0e2c585767084f047fd0a00dce474e9af576f9fbda30b95d96feadc9493d4d1d",
    "/Volumes/WD/Codes/loop/LOOP_WORKSPACE_ROOT/alphafold_p/alphafold_ane_further_reviewed_20261201_113037_343299Z/.loop/runtime/runner/c9129c340c178753cb600857a33d9c1f/build/native-main/site/coremltools/libcoremlpython.so": "e52538f002edef53ac70515d3634065de848c73fe2991cb2d3a001cb6f73701b",
    "/Volumes/WD/Codes/loop/LOOP_WORKSPACE_ROOT/alphafold_p/alphafold_ane_further_reviewed_20261201_113037_343299Z/.loop/runtime/runner/c9129c340c178753cb600857a33d9c1f/build/gfp_inputs/uniref.a3m": "880127b1a72e0b1752a0f5b89da7e3106301870e9bdde397eca3a8c57af8de94",
    "/Volumes/WD/Codes/loop/LOOP_WORKSPACE_ROOT/alphafold_p/alphafold_ane_further_reviewed_20261201_113037_343299Z/.loop/runtime/runner/c9129c340c178753cb600857a33d9c1f/build/gfp_inputs/params/params_model_3_ptm.npz": "b53a724294cdd46a45d530b306bced8e429ffee74a4f9a2a897551b30966c415"
  }
}
```

Accepted checkpoint f0a6be9a9362662746baf87bbe614241fb17f90c remains untouched. Cycle 1 source a3c15c457865518c1d9f25f64ea995a045b9192d; Cycle 2 source 27d19bdac71f6fb63693ecab2a8e7d5efa8c0c44. New source identity, exact remote SHA readback and fresh clone regression are recorded in the final Cycle 3 engineering report and scoped Git receipts. Publication is source-only to a new private experiment branch, with no main merge or accepted branch overwrite. Independent engineering acceptance remains pending.

Full local regression: {"status": "PASS", "gates": {"pytest_exit_zero": true, "tests_collected": true, "no_test_failures": true, "source_unchanged_during_tests": true, "project_imports_from_current_checkout": true}, "tests": 288, "skipped": 1, "junitxml": "/Volumes/WD/Codes/loop/LOOP_WORKSPACE_ROOT/alphafold_p/alphafold_ane_further_reviewed_20261201_113037_343299Z/.loop/runtime/further-c3-local.xml", "engineering_acceptance": "NOT_VERIFIED"}. Full remote-source regression follows the exact private publication; see final report for actual outcome.
