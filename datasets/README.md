# Dataset manifests

One `*.h5.metadata.json` per generated dataset. The data files themselves live
outside the repository, one directory per dataset
(`../data/SpinForge/outputs/<dataset>/`, holding the `.h5`, its sidecar, the run
log and any preview). These sidecars are small, so the repository keeps a record
of what was generated and exactly how, without needing the data disk mounted.

Each manifest carries the resolved configuration, the seed and RNG scheme, the
actual record count and completion flag, and provenance: a sha256 for every
resolved input file, the code commit with its dirty-state digest, and the
environment versions. The same content is embedded in the HDF5 file itself under
the `dataset_metadata` attribute, which is authoritative if the two disagree.

| Dataset | Spectra | Seed | Notes |
|---|---|---|---|
| `csf_c1_20000_seed20260916` | 20000 | 20260916 | Regenerated 2026-09-21 under six-digit group names and per-dataset directories. Bit-identical to the first run on a 40-spectrum sample, arrays and metadata alike, which is what the rename was expected to leave untouched. |
| `csf_c2_12500_seed42` | 12500 | 42 | Generated 2026-10-12. The csf_c1 recipe and generator code with six settings changed: count, seed, path, `shift_random` 0.003 instead of 0.001, no per-line shift inside a multiplet, and a profile table without the 20000 rows csf_c1 used. 250 records per water library entry. Beside the data, `.provenance.tsv` maps each record to its water entry, water source and profile id, and `.qc.md` holds the result of `scripts/qc_csf_dataset.py` on all records. The first 200 records are bit-identical to a separate 200-spectrum pilot run. |
