"""Bank planning of CSF-G2, fixed before any record is generated (seeded, label free).

Base derivative bank (plan section 3.4, owner decisions 6-7): one derivative per parent. Per
background source the parents split into three equal groups (remove_metabolite,
unknown_in_place, competitor; a remainder of one or two goes to types in seeded order); the
focal target signals cycle through the 17 targets (10 multiplet targets for unknown_in_place)
in a seeded order, so every group is balanced by source and signal. A focal metabolite must
be positive in the parent (a parent without any positive target, 0.3^10 per parent, takes a
trace one): the state draws come first from their own stream, and slots are matched to parents
by augmenting paths (a complete bipartite matching), slots in seeded order.

Intervention bank (dev_select and test, plan section 4.5): per target signal 32 parents with a
positive focal metabolite, balanced over the role's sources (the remainder rotates with the
signal), distinct parents across signals; 13 derivatives each, without the two context types
for metabolites of one signal (acetate, glycine), which have no siblings.
"""
from __future__ import annotations

import numpy as np

from csf_g1 import library
from csf_g2 import RECIPE_TAG, generate, unknown


def parent_states(cfg: dict, seed: int, count: int) -> list[dict]:
    return [generate.draw_states(generate.stream(seed, i, "state"), cfg) for i in range(count)]


def _positive(states: dict, key: str) -> bool:
    return states[key.split("__sig")[0]]["state"] == "positive"


def _eligible(states: dict, metabolite: str) -> bool:
    """A derivative's focal metabolite: positive; for a parent without any positive target
    (0.3^10 per parent) a trace one, and without any trace target any."""
    st = states[metabolite]["state"]
    if st == "positive":
        return True
    if any(v["state"] == "positive" for v in states.values()):
        return False
    return st == "trace" or not any(v["state"] == "trace" for v in states.values())


def assign_derivatives(sources_of: list[str], states: list[dict], seed: int) -> list[dict]:
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 0x42414E4B, RECIPE_TAG]))
    out: list[dict | None] = [None] * len(sources_of)
    for src in sorted(set(sources_of)):
        idx = [i for i, s in enumerate(sources_of) if s == src]
        base, extra = divmod(len(idx), 3)
        counts = {}
        for k, t in enumerate(rng.permutation(3)):
            counts[generate.BASE_TYPES[int(t)]] = base + (1 if k < extra else 0)
        slots = []
        for typ in generate.BASE_TYPES:
            keys = unknown.MULTIPLET_TARGETS if typ == "unknown_in_place" else tuple(library.TARGET_KEYS)
            perm = [keys[int(k)] for k in rng.permutation(len(keys))]
            slots += [(typ, perm[k % len(perm)]) for k in range(counts[typ])]
        order = [idx[int(k)] for k in rng.permutation(len(idx))]
        fits = {m: [p for p in order if _eligible(states[p], m)]
                for m in {key.split("__sig")[0] for _, key in slots}}
        match_p: dict[int, int] = {}
        match_s: dict[int, int] = {}
        for si in rng.permutation(len(slots)):
            si = int(si)
            if not _augment(si, slots, fits, match_p, match_s):
                raise RuntimeError(f"{src}: slot {slots[si]} cannot be matched to a parent with a positive target")
        assigned = match_p
        for p, si in assigned.items():
            typ, key = slots[si]
            out[p] = {"bank": "derivative", "type": typ, "focal": key, "slot": 0,
                      "focal_parent_state": states[p][key.split("__sig")[0]]["state"]}
    if any(o is None for o in out):
        raise RuntimeError("a parent has no derivative")
    return out


def _augment(s0: int, slots: list, fits: dict, match_p: dict, match_s: dict) -> bool:
    """Breadth-first augmenting path from slot s0 (bipartite matching of slots to parents)."""
    prev = {s0: None}
    queue = [s0]
    while queue:
        s = queue.pop(0)
        for p in fits[slots[s][1].split("__sig")[0]]:
            if p not in match_p:
                while True:
                    match_p[p], match_s[s] = s, p
                    if prev[s] is None:
                        return True
                    s, p = prev[s]
            s2 = match_p[p]
            if s2 not in prev:
                prev[s2] = (s, p)
                queue.append(s2)
    return False


def select_interventions(sources_of: list[str], states: list[dict], seed: int, per_signal: int,
                         sources: list[str]) -> list[tuple[int, str]]:
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 0x494E5456, RECIPE_TAG]))
    used: set[int] = set()
    picks = []
    base, extra = divmod(per_signal, len(sources))
    for ki, key in enumerate(library.TARGET_KEYS):
        rot = {(ki + k) % len(sources) for k in range(extra)}
        for j, src in enumerate(sources):
            quota = base + (1 if j in rot else 0)
            cand = [i for i, s in enumerate(sources_of) if s == src and i not in used and _positive(states[i], key)]
            if len(cand) < quota:
                raise RuntimeError(f"{key} {src}: {len(cand)} candidate parents for {quota}")
            chosen = sorted(cand[int(k)] for k in rng.permutation(len(cand))[:quota])
            used.update(chosen)
            picks += [(i, key) for i in chosen]
    return picks


def intervention_types(key: str, lib: dict) -> list[str]:
    entry = lib["entries"][key.split("__sig")[0]]
    single = len(entry["signals"]) == 1
    return [t for t in generate.INTERVENTION_TYPES if not (single and t.startswith("siblings_"))]
