#!/usr/bin/env python3
"""The arithmetic of the band theorem (paper section 5.1), and nothing else.

A point has three objectives on the log scale, higher better: throughput per GPU, interactivity
(1000 / tpot_p90) and the negated time to first token. An estimate values them as yhat; the run's
values y are unknown, but |yhat_k - y_k| <= eps_k at each point (eps per regime).

  x is in the band of width lambda when no q has
      yhat_k(q) - yhat_k(x) > tau + lambda * (eps_k(q) + eps_k(x))      for every k.
  lambda = 1 is the theorem's band: it holds the run's front, and the run's front of the band is the run's
  front of the whole case. Entry(x) is the least lambda that puts x in the band, so bands are nested and
  running points by increasing Entry runs every band of width lambda before any point outside it.

Mirrors the Go package substrate/band of the simulator (the scale path); this one is O(n^2) and serves
cases of a few thousand points. Library code, no I/O.
"""
import math

K = 3
INF = math.inf


def finite(v):
    return v is not None and all(isinstance(x, (int, float)) and math.isfinite(x) for x in v)


def _beats(q, x, tau):
    """(lambda at which q stops beating x, True) when q beats x by more than tau on every objective at width 0."""
    lam = INF
    for k in range(K):
        gap = q["v"][k] - x["v"][k]
        if not gap > tau:
            return 0.0, False
        den = q["eps"][k] + x["eps"][k]
        if den > 0:
            lam = min(lam, (gap - tau) / den)
    return lam, True


def entry(points, tau=0.0):
    """Least lambda at which each point is in the band. A point with no estimate enters at 0 and beats nothing.
    `points` are dicts with `v` (3 logs, or None) and `eps` (3 non-negative bounds)."""
    out = [0.0] * len(points)
    for xi, x in enumerate(points):
        if not finite(x["v"]):
            continue
        for qi, q in enumerate(points):
            if qi == xi or not finite(q["v"]):
                continue
            lam, ok = _beats(q, x, tau)
            if ok and lam > out[xi]:
                out[xi] = lam
    return out


def in_band(points, tau, lam):
    """Straight from the definition (does not use `entry`): whether each point is in the band of width lam."""
    out = []
    for xi, x in enumerate(points):
        inside = True
        if finite(x["v"]):
            for qi, q in enumerate(points):
                if qi == xi or not finite(q["v"]):
                    continue
                if all(q["v"][k] - x["v"][k] > tau + lam * (q["eps"][k] + x["eps"][k]) for k in range(K)):
                    inside = False
                    break
        out.append(inside)
    return out


def dominates(a, b, tau=0.0):
    return all(a[k] - b[k] > tau for k in range(K))


def front(values, subset, tau=0.0):
    """Indices of `subset` that no other member of it dominates by more than tau on every objective."""
    return [x for x in subset
            if not any(q != x and dominates(values[q], values[x], tau) for q in subset)]


def lam_reached(entries, ran, cap=1.0):
    """The largest band width run in full: 1 when every point entering at width <= cap has run; else the
    largest entry among run points below the least entry of an unrun point (0 if none).
    Returns (lambda, complete)."""
    unrun = [e for e, r in zip(entries, ran) if not r and e <= cap]
    if not unrun:
        return min(cap, 1.0), True
    stop = min(unrun)
    below = [e for e, r in zip(entries, ran) if r and e < stop]
    return (max(below) if below else 0.0), False


def pair_margin(q, x, tau, dom):
    """Margin of the relation `q dominates x` (dom True) or `q does not dominate x` (dom False), per objective
    it is min_k (gap - tau - e) for dominance and max_k (tau - gap - e) for non-dominance, with e the summed
    error bounds of the members that were only estimated (`q["e"]`, `x["e"]`; zero for a run value)."""
    if dom:
        return min(q["v"][k] - x["v"][k] - tau - q["e"][k] - x["e"][k] for k in range(K))
    return max(tau - (q["v"][k] - x["v"][k]) - q["e"][k] - x["e"][k] for k in range(K))
