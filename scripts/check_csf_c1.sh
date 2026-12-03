#!/usr/bin/env bash
# Progress of the csf_c1 generation run. Safe to run at any time.
#
# State comes from the files, not from matching process names: `pgrep -f` also
# matches any shell whose own command line happens to contain the pattern, which
# made an earlier version report RUNNING when nothing was running. The process
# check below only confirms, and only counts real python processes.
NAME=csf_c1_20000_seed20260916
DIR="$(dirname "$0")/../../data/SpinForge/outputs/$NAME"
FINAL="$DIR/$NAME.h5"
TOTAL_MB=16500

generator_alive() {
    local pid
    for pid in $(pgrep -f "config_csf_c1.yaml" 2>/dev/null); do
        [ "$(cat "/proc/$pid/comm" 2>/dev/null)" = "python" ] && return 0
    done
    return 1
}

PARTIAL=$(ls -S "$DIR"/*.partial 2>/dev/null | head -1)

if [ -f "$FINAL" ]; then
    echo "DONE     $(du -h "$FINAL" | cut -f1)  $FINAL"
elif [ -n "$PARTIAL" ]; then
    MB=$(du -m "$PARTIAL" | cut -f1)
    AGE=$(( $(date +%s) - $(stat -c %Y "$PARTIAL") ))
    if generator_alive; then
        echo "RUNNING  ${MB} MB of ~${TOTAL_MB} MB  (~$(( MB * 100 / TOTAL_MB ))%), last write ${AGE}s ago"
    else
        echo "STALLED  partial file of ${MB} MB, no generator process, last write ${AGE}s ago"
        echo "         $PARTIAL"
        tail -5 "$DIR/$NAME.log" 2>/dev/null
    fi
elif generator_alive; then
    echo "RUNNING  (starting up, no partial file yet)"
else
    echo "NOT STARTED  nothing in $DIR"
    tail -5 "$DIR/$NAME.log" 2>/dev/null
fi
