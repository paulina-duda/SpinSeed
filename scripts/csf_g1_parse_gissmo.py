#!/usr/bin/env python3
"""Parse downloaded GISSMO spin_simulation.xml files into the JSON the G1 library reads.

Downloads are untrusted data: run with `python -I`, pass paths as arguments. Each argument
is <entry>=<path to spin_simulation.xml>. Shifts are DSS-referenced ppm, couplings Hz.
For glucose the alpha share of GISSMO's merged spectrum is taken from its two H1 integrals.
"""
import hashlib
import json
import sys
import xml.etree.ElementTree as ET

import numpy as np


def parse(path):
    root = ET.parse(path).getroot()
    out = {"name": root.findtext("name"), "field_mhz": float(root.findtext("field_strength")),
           "roi_rmsd": float(root.findtext("roi_rmsd")), "matrices": []}
    for cm in root.iter("coupling_matrix"):
        out["matrices"].append({
            "label": cm.findtext("label"), "lw_hz": float(cm.findtext("lw")),
            "names": {s.get("index"): s.get("name") for s in cm.find("spin_names")},
            "shifts_ppm": {c.get("index"): float(c.get("ppm")) for c in cm.find("chemical_shifts_ppm")},
            "J_hz": [(c.get("from_index"), c.get("to_index"), float(c.get("value"))) for c in cm.find("couplings_Hz")],
        })
        if cm.findtext("label") == "spin_matrix":
            pts = cm.find("spectrum")
            x = np.array([float(p.get("PPM")) for p in pts]); y = np.array([float(p.get("Amp")) for p in pts])
            order = np.argsort(x); x, y = x[order], y[order]
            def area(a, b):
                m = (x >= a) & (x <= b)
                return float(np.trapezoid(y[m], x[m]))
            alpha, beta = area(5.15, 5.30), area(4.55, 4.72)
            out["merged_h1_areas"] = {"alpha_fraction": alpha / (alpha + beta), "alpha_h1_area": alpha,
                                      "beta_h1_area": beta, "windows_ppm": {"alpha_h1": [5.15, 5.30], "beta_h1": [4.55, 4.72]}}
    out["sha256"] = hashlib.sha256(open(path, "rb").read()).hexdigest()
    return out


result = {}
for arg in sys.argv[1:]:
    entry, path = arg.split("=", 1)
    result[entry] = parse(path)
json.dump(result, sys.stdout, indent=1)
