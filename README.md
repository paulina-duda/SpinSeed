<div align="center">

<img src="assets/spinseed-banner.png" alt="SpinSeed — Generate simulated NMR spectra of metabolic profiles for machine-learning datasets." width="820">

<p>
  <img alt="Python 3.12" src="https://img.shields.io/badge/python-3.12-blue?logo=python&amp;logoColor=white">
  <img alt="Licence: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-blue">
</p>

</div>

> **Project status:** SpinSeed is an ongoing research project under active development.
> A corresponding scientific manuscript has not yet been published. This repository is a
> public snapshot of the code; development continues in a private repository.

Generate simulated NMR spectra of metabolic profiles for machine-learning datasets.
SpinSeed writes HDF5 spectra, labels and metadata; this guide covers CSF generation
with the Voigt simulator. SpinSeed was developed as SpinForge; module, environment
and path names still use `spinforge`.

---

## Contents

[Setup](#setup) · [Required inputs](#required-inputs) · [CSF — Voigt](#csf--voigt) ·
[Configuration](#configuration) · [Preview](#preview-a-generated-dataset) · [Checks](#checks) ·
[Repository layout](#repository-layout) · [Licence](#licence)

---

## Setup

Run all commands from the repository root:

```bash
cd /path/to/SpinSeed
conda env create -f environment.yml   # first installation only
conda activate spinforge
```

`requirements.txt` lists direct dependencies.

## Required inputs

| Input | What it provides | Where |
| --- | --- | --- |
| **SpinBase JSON** | metabolite spectral parameters | `data/spinbase/` |
| **Panel / range TSV** | metabolite selection and amounts; optionally predefined mixture profiles | `data/metabolites_lists/` |
| **YAML config** | input paths, sampling, noise, shifts, linewidths, output settings | `src/` |
| **Empirical libraries** *(optional)* | baseline / water, when enabled | external |

> [!IMPORTANT]
> A config *references* inputs; it does not contain or download them. Raw HMDB XML is
> not required for generation. Keep generated files and experimental data outside the
> repository. `SPINFORGE_DATA_ROOT` defaults to `../data/SpinForge`; YAML paths containing
> `${SPINFORGE_DATA_ROOT}` expand to this location. Use a new output filename for each run.

## CSF — Voigt

The existing CSF workflow uses `src/spinforge_simulator.py`. Copy its preset:

```bash
cp src/config.yaml src/config_csf_run.yaml
```

In the copy, **replace** the following settings (do not append duplicate YAML keys) for a
small run sampling from the existing CSF ranges/panels without empirical libraries:

```yaml
num_spectra: 5
seed_rng: 17
output_format: hdf5
hdf5_output_path: "${SPINFORGE_DATA_ROOT}/outputs/csf-example.h5"
input_profiles_tsv: null
use_water_library: false
use_baseline_library: false
```

Then run:

```bash
python src/spinforge_simulator.py --config src/config_csf_run.yaml
```

## Configuration

Keep or check these paths and choices in the copied config:

| Setting | Role |
| --- | --- |
| `spinbase_json_path` | CSF SpinBase; `artifact_spinbase_json_path` optionally adds a broader base |
| `metabolites_tsv_path` | core concentration ranges (currently `csf_list.tsv`) |
| `panel_mode: multi_panel`, `panel_*_tsv_path` | core / high / medium / optional CSF panels |
| `input_profiles_tsv`, `input_profile_value_mode` | optional predefined mixtures; values mean concentration or peak/anchor height according to mode |
| `signal_manual_positions*_tsv_path`, `manual_concentration_scales_tsv_path`, `constraints_yaml_path` | existing CSF corrections and constraints |
| `noise_level`, `gamma_range`, `sigma_range`, shift/phase settings | spectral variability |
| `n_points`, `full_n_points`, `auto_adjust_n_points`, ppm limits | sampling grid and saved range |

The shipped preset enables an external `input_profiles_tsv`: when set, it supplies the core
mixture instead of random concentration sampling; additional panels can still contribute.
Use `null` as above for panel/range sampling. To include empirical water/baseline, enable
the corresponding `use_*_library` and set `*_library_path`. The generic Voigt CLI accepts
`--config`; run settings belong in that YAML.

## Preview a generated dataset

`scripts/plot_spectra.py` draws a few spectra into one self-contained HTML file
you can open in a browser. It reads only the groups it plots, so it is cheap even
on a large dataset.

```bash
python scripts/plot_spectra.py ../data/SpinForge/outputs/csf_c1_20000_seed20260916/csf_c1_20000_seed20260916.h5
```

That writes `csf_c1_20000_seed20260916.preview.html` next to the dataset: five
randomly chosen spectra drawn as separate traces in one plot, the ppm axis
reversed as NMR convention expects, and the legend down the right-hand side.
Below the figure it tabulates what each plotted spectrum holds — metabolites,
how many of them sit at concentration zero, signals, how many carry phase, the
phase tier, the reference shift and scale, and the record's own ppm range — and
then the dataset's own provenance: seed, commit, environment and how many inputs
were hashed.

The same seed and count always pick the same spectra, so a plot can be repeated;
pass `--seed 1` for a different draw.

| Option | Effect |
| --- | --- |
| `-n 8` | how many spectra to draw (default 5) |
| `--seed 42` | which spectra get chosen; the same seed and count repeat a plot |
| `--ids 0 7 spectrum_000123` | draw these instead of a random choice; indices or names |
| `--ppm 3 4` | restrict the plotted range |
| `--stacked` | one panel per spectrum instead of a single plot |
| `--water` | also draw the stored water background, where the route saves one |
| `--height 1000` | figure height in pixels |
| `-o path.html` | write somewhere else |

It works for any of the three routes; FID records also carry a frequency axis and
the FID itself, which this ignores in favour of the ppm spectrum.

## Checks

```bash
python src/spinforge_simulator.py --help
python -m unittest discover -s tests -v
```

> [!WARNING]
> Before a large run, generate a small seeded sample and inspect HDF5 arrays, labels and
> metadata. The Voigt route embeds a manifest with input hashes, the code commit and
> environment versions, so its output describes its own provenance; the FID and liver
> routes do not, and there the HDF5 alone is not a complete reproduction record. Tests
> check software behavior, not the scientific validity of tissue panels.

## Repository layout

| Path | Contents |
| --- | --- |
| `src/spinforge_simulator.py` | Voigt-summation engine (CSF workflow above) |
| `src/spinforge_fid_simulator.py` | synthetic FID → FFT engine |
| `src/generate_liver_spectra.py` | existing liver-specific workflow |
| `src/peaklists/` | SpinBase construction from HMDB peaklists |
| `src/processing/`, `src/pipelines/` | baseline/water libraries, plotting and export helpers |
| `data/spinbase/`, `data/metabolites_lists/` | spectral parameters, panels and ranges |
| `scripts/` | run wrappers and the dataset preview plotter |
| `datasets/` | manifest of every generated dataset; the data files stay external |
| `src/spinforge_h5.py` | spectrum group naming and lookup, used by every route |
| `tests/` | `unittest` suite |
| `app/` | browser explorer for qualitative inspection of generated spectra |

Augmentation coverage differs between the engines.

## Licence

Code in this repository is licensed under the Apache License 2.0 — see
[LICENSE](LICENSE). The SpinBase JSON files under `data/spinbase/` are derived
from HMDB peaklists and carry HMDB's own terms, which this licence does not
grant; see [data/README.md](data/README.md). DeepPicker is an optional external
executable under its own GPLv3 licence and is not distributed here.
