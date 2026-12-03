"""Generate SpinSeed brand assets (banner + square mark) as SVG.

Usage: python assets/generate_brand_assets.py [output_dir]

The decorative trace is a real pseudo-Voigt multiplet spectrum, so the artwork
is built from the same lineshape family the simulator produces.

The committed PNGs were rendered from these SVGs with headless Chrome at a 2x
device scale (banner 820x282 CSS px, mark 256x256).
"""
import math
import numpy as np

AMBER_1, AMBER_2 = "#FFC152", "#FF9E14"
CYAN_1, CYAN_2 = "#8CF0F2", "#00B3C6"
INK = "#0B0F13"
TEXT = "#F3F7FA"
MUTED = "#9AA5B1"
BORDER = "#28313D"

FONT = "Inter Display, Inter, Segoe UI, Helvetica Neue, Arial, sans-serif"
MONO = "JetBrains Mono, DejaVu Sans Mono, monospace"


def binomial(n):
    return [math.comb(n - 1, k) for k in range(n)]


def multiplet(center, lines, j, amp):
    w = binomial(lines)
    tot = sum(w)
    start = center - j * (lines - 1) / 2.0
    return [(start + i * j, amp * w[i] / tot) for i in range(lines)]


# (ppm, amplitude, number of lines, J in ppm)
PEAKS = [
    (8.44, 0.20, 1, 0.0),
    (7.86, 0.16, 2, 0.008),
    (7.20, 0.11, 1, 0.0),
    (5.24, 0.26, 2, 0.010),
    (4.12, 0.40, 4, 0.010),
    (3.90, 0.30, 2, 0.011),
    (3.56, 0.78, 3, 0.010),
    (3.27, 0.58, 1, 0.0),
    (3.04, 0.36, 1, 0.0),
    (2.68, 0.24, 2, 0.009),
    (2.41, 0.33, 3, 0.010),
    (2.03, 0.52, 1, 0.0),
    (1.91, 0.28, 2, 0.009),
    (1.48, 0.66, 2, 0.011),
    (1.33, 1.00, 2, 0.011),
    (1.19, 0.44, 3, 0.010),
    (0.95, 0.62, 3, 0.011),
]

SIGMA, GAMMA, ETA = 0.0055, 0.0045, 0.45


def spectrum(ppm):
    y = np.zeros_like(ppm)
    for center, amp, lines, j in PEAKS:
        for pos, weight in multiplet(center, lines, j, amp):
            g = np.exp(-((ppm - pos) ** 2) / (2 * SIGMA ** 2))
            l = 1.0 / (1.0 + ((ppm - pos) / GAMMA) ** 2)
            y += weight * (ETA * l + (1 - ETA) * g)
    return y / y.max()


def trace_path(x0, x1, base, height, n=1600, ppm_hi=8.9, ppm_lo=0.45, close=False):
    """Path string; ppm decreases left to right (NMR convention)."""
    px = np.linspace(x0, x1, n)
    ppm = np.linspace(ppm_hi, ppm_lo, n)
    y = base - spectrum(ppm) * height
    d = "M " + " L ".join(f"{a:.1f},{b:.1f}" for a, b in zip(px, y))
    if close:
        d += f" L {x1:.1f},{base:.1f} L {x0:.1f},{base:.1f} Z"
    return d


def defs():
    return f"""
  <defs>
    <linearGradient id="card" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#18222C"/>
      <stop offset="45%" stop-color="#101820"/>
      <stop offset="100%" stop-color="{INK}"/>
    </linearGradient>
    <radialGradient id="glowAmber" cx="0.5" cy="0.5" r="0.5">
      <stop offset="0%" stop-color="{AMBER_2}" stop-opacity="0.22"/>
      <stop offset="100%" stop-color="{AMBER_2}" stop-opacity="0"/>
    </radialGradient>
    <radialGradient id="glowCyan" cx="0.5" cy="0.5" r="0.5">
      <stop offset="0%" stop-color="{CYAN_2}" stop-opacity="0.28"/>
      <stop offset="100%" stop-color="{CYAN_2}" stop-opacity="0"/>
    </radialGradient>
    <linearGradient id="accent" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="{AMBER_1}"/>
      <stop offset="100%" stop-color="{AMBER_2}"/>
    </linearGradient>
    <linearGradient id="traceStroke" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="{CYAN_2}" stop-opacity="0.15"/>
      <stop offset="18%" stop-color="{CYAN_1}" stop-opacity="0.95"/>
      <stop offset="62%" stop-color="{CYAN_1}" stop-opacity="0.95"/>
      <stop offset="82%" stop-color="{AMBER_1}" stop-opacity="0.95"/>
      <stop offset="100%" stop-color="{AMBER_2}" stop-opacity="0.15"/>
    </linearGradient>
    <linearGradient id="traceFill" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="{CYAN_1}" stop-opacity="0.22"/>
      <stop offset="100%" stop-color="{CYAN_1}" stop-opacity="0"/>
    </linearGradient>
    <linearGradient id="markBg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="{AMBER_1}"/>
      <stop offset="46%" stop-color="#8ADCC0"/>
      <stop offset="100%" stop-color="{CYAN_2}"/>
    </linearGradient>
    <linearGradient id="rule" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="{CYAN_2}" stop-opacity="0"/>
      <stop offset="50%" stop-color="{CYAN_2}" stop-opacity="0.45"/>
      <stop offset="100%" stop-color="{AMBER_2}" stop-opacity="0"/>
    </linearGradient>
    <filter id="soft" x="-20%" y="-60%" width="140%" height="260%">
      <feGaussianBlur stdDeviation="7"/>
    </filter>
  </defs>"""


def banner(path):
    W, H = 1280, 440
    ghost = trace_path(30, 1250, 452, 165, close=True)
    hero = trace_path(215, 1065, 306, 74)
    ticks = []
    for i, label in enumerate(["8", "6", "4", "2"]):
        x = 215 + (1065 - 215) * (8.9 - float(label)) / (8.9 - 0.45)
        ticks.append(f'<line x1="{x:.1f}" y1="309" x2="{x:.1f}" y2="316" stroke="{MUTED}" '
                     f'stroke-opacity="0.45" stroke-width="1.4"/>')
        ticks.append(f'<text x="{x:.1f}" y="332" font-family="{MONO}" font-size="13" '
                     f'fill="{MUTED}" fill-opacity="0.65" text-anchor="middle">{label}</text>')
    ticks.append(f'<text x="1080" y="332" font-family="{MONO}" font-size="13" fill="{MUTED}" '
                 f'fill-opacity="0.5" text-anchor="start">ppm</text>')
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}"
     role="img" aria-label="SpinSeed — generate simulated NMR spectra of metabolic profiles for machine-learning datasets">
  <title>SpinSeed</title>{defs()}
  <clipPath id="cardClip"><rect width="{W}" height="{H}" rx="34"/></clipPath>
  <rect width="{W}" height="{H}" rx="34" fill="url(#card)"/>
  <g clip-path="url(#cardClip)">
    <ellipse cx="180" cy="70" rx="430" ry="250" fill="url(#glowAmber)"/>
    <ellipse cx="1090" cy="360" rx="470" ry="280" fill="url(#glowCyan)"/>
    <g opacity="0.13">
      <path d="{ghost}" fill="url(#traceFill)"/>
      <path d="{ghost}" fill="none" stroke="{CYAN_1}" stroke-width="1.6" stroke-opacity="0.55"/>
    </g>
  </g>
  <text x="640" y="190" text-anchor="middle" font-family="{FONT}" font-size="118"
        font-weight="800" letter-spacing="-3.5">
    <tspan fill="{TEXT}">Spin</tspan><tspan fill="url(#accent)">Seed</tspan>
  </text>
  <line x1="215" y1="306" x2="1065" y2="306" stroke="url(#rule)" stroke-width="1.5"/>
  <path d="{hero}" fill="none" stroke="url(#traceStroke)" stroke-width="7" stroke-linejoin="round"
        stroke-linecap="round" opacity="0.30" filter="url(#soft)"/>
  <path d="{hero}" fill="none" stroke="url(#traceStroke)" stroke-width="2.6" stroke-linejoin="round"
        stroke-linecap="round"/>
  {"".join(ticks)}
  <text x="640" y="390" text-anchor="middle" font-family="{FONT}" font-size="24.5"
        font-weight="450" fill="{MUTED}" letter-spacing="0.1">Generate simulated NMR spectra of metabolic profiles for machine-learning datasets.</text>
  <rect x="0.75" y="0.75" width="{W - 1.5}" height="{H - 1.5}" rx="33.5" fill="none"
        stroke="{BORDER}" stroke-opacity="0.9"/>
</svg>
"""
    open(path, "w").write(svg)


def mark(path):
    """Square mark: a 1:2:1-style triplet over a baseline.

    Three bars rather than a full multiplet, so the shape survives a 16 px
    favicon; the banner carries the detailed spectrum.
    """
    S = 512
    heights = [0.50, 1.00, 0.68]
    bw, gap = 74, 46
    total = len(heights) * bw + (len(heights) - 1) * gap
    x0 = (S - total) / 2
    base = 366.0
    rects = []
    for i, h in enumerate(heights):
        x = x0 + i * (bw + gap)
        height = 82 + h * 158
        rects.append(f'<rect x="{x:.1f}" y="{base - height:.1f}" width="{bw}" height="{height:.1f}" '
                     f'rx="{bw / 2}" fill="{INK}" fill-opacity="0.9"/>')
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {S} {S}" width="{S}" height="{S}"
     role="img" aria-label="SpinSeed mark">
  <title>SpinSeed</title>{defs()}
  <rect width="{S}" height="{S}" rx="116" fill="url(#markBg)"/>
  <circle cx="256" cy="232" r="198" fill="#FFFFFF" fill-opacity="0.16"/>
  {"".join(rects)}
  <rect x="86" y="{base + 26}" width="340" height="22" rx="11" fill="{INK}" fill-opacity="0.9"/>
</svg>
"""
    open(path, "w").write(svg)


if __name__ == "__main__":
    import sys
    out = sys.argv[1] if len(sys.argv) > 1 else "assets"
    banner(f"{out}/spinseed-banner.svg")
    mark(f"{out}/spinseed-mark.svg")
    print(f"written to {out}")
