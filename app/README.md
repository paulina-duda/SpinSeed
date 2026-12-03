# CSF-SpinSeed: Interactive Explorer

A lightweight browser app for qualitative inspection of simulated CSF spectra.

All commands need the project environment; plain `python3` resolves to conda
`base`, which has no `h5py`:

```bash
conda activate spinforge
```

## 1) Run a local server (with generator)

```bash
python app/server.py --port 8010
```

Open <http://localhost:8010> and use the **Generate & Load** controls to produce
up to 10 spectra directly from the app. Generation runs
`src/spinforge_simulator.py` in the same interpreter as the server.

## 2) Optional: load spectra exported from an existing HDF5

The file picker expects JSON, not HDF5. Export first:

```bash
python app/export_hdf5_to_json.py <input.h5> app/csf_new.json
```

Optional flags:
- `--max-spectra 25` limits output size.
- `--downsample 4` keeps every 4th point.

Then load `csf_new.json` through the file picker. No JSON ships with the
repository, so on a fresh checkout use **Generate & Load** instead.
