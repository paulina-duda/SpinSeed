#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_ROOT="${SPINFORGE_DATA_ROOT:-$ROOT/../data/SpinForge}"
OUTPUT="$DATA_ROOT/liver/v2/liver_v2_t001_5000_universal_seed20260720.h5"

cd "$ROOT"
mkdir -p "$DATA_ROOT/liver/v2"

time conda run -n spinforge python src/generate_liver_spectra.py \
  --config src/config.yaml \
  --config-overlay src/config_liver_v2.yaml \
  --panel data/metabolites_lists/liver_simulation_panel_v2.tsv \
  --output "$OUTPUT" \
  --num-spectra 5000 \
  --points 65536 \
  --seed 20260720 \
  --domain-profile universal_v2 \
  --metabolite-scale 25 \
  --known-nuisance-scale 0.05 \
  --known-nuisance-presence-scale 3.0 \
  --known-nuisance-max 30 \
  --unknown-nuisance-families 2 \
  --unknown-nuisance-height-scale 1.0 \
  --no-residual-texture \
  --baseline-correction arpls \
  --arpls-lam 100000 \
  --arpls-ratio 0.001 \
  --arpls-max-iter 100 \
  --h5-flush-every 1 \
  --run-deeppicker \
  --deeppicker-output "$OUTPUT.deeppicker.json" \
  --deeppicker-workdir "$OUTPUT.deeppicker" \
  --deeppicker-scale 5.5 \
  --deeppicker-scale2 3.0 \
  --deeppicker-model 2 \
  --deeppicker-maxround 50 \
  --deeppicker-combine 0.01

echo "[OK] liver v2 dataset: $OUTPUT"
echo "[OK] DeepPicker manifest: $OUTPUT.deeppicker.json"
