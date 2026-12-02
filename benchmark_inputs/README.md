# Bundled AlphaFold benchmark inputs

Each directory holds the fixed public query FASTA, a gzip-compressed A3M and a
manifest with the hashes, row count, byte length and acquisition provenance.
The normal benchmark verifies and expands these inputs locally. It never sends
a sequence to an MSA service.

GFP and T1079 use the exact historical A3M bytes already pinned by the benchmark.
The three longer targets use retained results from the public ColabFold
MMseqs2 service. Their manifests record the raw result archive hash and the
mode used for the acquisition. The published A3M is the unmodified output of
the repository's acquisition workflow, which removes inter-block NUL
separators and concatenates its UniRef and environmental A3M records.

Sources and attribution:

- CASP targets [T1079](https://predictioncenter.org/casp14/target.cgi?target=T1079&view=sequence), [T1061](https://predictioncenter.org/casp14/target.cgi?target=T1061&view=sequence) and [T1044](https://predictioncenter.org/casp14/target.cgi?target=T1044&view=sequence).
- [UniProtKB P11388](https://www.uniprot.org/uniprotkb/P11388/entry).
- [ColabFold methodology](https://www.nature.com/articles/s41592-022-01488-1) and [reference database sources](https://colabfold.mmseqs.com/).

The model weights and installed software are separate setup inputs. See
[`BENCHMARK.md`](../BENCHMARK.md) for preparation and offline execution.
