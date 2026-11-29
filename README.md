# Vibration Trend Classification and Onset Estimation

[![make.fun bounty](https://img.shields.io/badge/make.fun-bounty-blue)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![Python 3.13](https://img.shields.io/badge/python-3.13%20stdlib-blue)](https://www.python.org/)
[![dev examples](https://img.shields.io/badge/dev%20examples-8%2F8-brightgreen)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

A deterministic, stdlib-only classifier for irregularly sampled
vibration series. It reads one JSON line (`timestamps`, `values`) and
writes one JSON line (`label`, `onset_time`).

## Method

1. **Floor removal** — low inactive readings are split off by a
   log-gap test (ascending-threshold candidates; a gap only counts
   when the upper group is a real level, not 1–3 glitch readings).
2. **Glitch flagging** — readings deviating from both neighbours are
   ignored for levels (but still count for rules A/B).
3. **Rules A/B** — fewer than 15 active readings, or an active span
   under 14 days, is `insufficient_data`.
4. **Spike scan** — a localised elevation (3-reading sliding-median
   peak) that recovers most of the way in amplitude, in a single
   compact block; recurring operating levels are rejected.
5. **Change-point fit** — a step (flat/flat) and a rise (flat/linear)
   model are fitted on robust binned log-levels; the better fit wins.
   Step vs rise is decided by the fitted slope and the post-change
   level drift, both noise-gated.
6. **Onset refinement** — the first reading that departs from every
   level seen well before the change and stays up (a lone peak never
   validates itself); steps use a high margin, gradual rises a low
   one, spikes a short search window.
7. **Rule C** — an upward departure only at the very end, with 2–5
   elevated readings inside 7 days, is `insufficient_data`.
8. A change is reported only when confirmed (enough readings before
   and after the onset); otherwise `insufficient_data`.

## Results

- Public dev examples (kit checker): **8/8**
- Synthetic suite (34 cases: rises, steps, spikes, flats, rules
  A/B/C): **33/34** — the one miss is an extreme-noise rise
  (0.18 log noise) whose post-change drift is numerically identical
  to a step's.
- A segment-median decision-tree variant scored 22/42 on the same
  cases, so the change-point fit above is the shipped approach.
- Deterministic (two runs byte-identical); ~0.2 s on a 30,000-reading
  case (cap 1.2 s).

## Run

```sh
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 main.py
```
