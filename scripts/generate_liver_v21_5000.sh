#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_ROOT="${SPINFORGE_DATA_ROOT:-$ROOT/../data/SpinForge}"
COUNT="${1:-5000}"
SEED="${2:-20260722}"
OUTPUT="$DATA_ROOT/liver/v2_1/liver_v21_t001_${COUNT}_seed${SEED}.h5"

cd "$ROOT"
mkdir -p "$DATA_ROOT/liver/v2_1"

time conda run -n spinforge python src/generate_liver_spectra.py \
  --config src/config.yaml \
  --config-overlay src/config_liver_v2.yaml \
  --panel data/metabolites_lists/liver_simulation_panel_v2.tsv \
  --baseline-library "$DATA_ROOT/derived/liver/liver_baseline_library_train12_smooth60.h5" \
  --water-library "$DATA_ROOT/derived/liver/liver_water_library_train12_smooth60.h5" \
  --output "$OUTPUT" \
  --num-spectra "$COUNT" \
  --points 65536 \
  --seed "$SEED" \
  --domain-profile universal_v2_calibrated \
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


echo "[OK] liver V2.1 dataset: $OUTPUT"
echo "[OK] DeepPicker manifest: $OUTPUT.deeppicker.json"
