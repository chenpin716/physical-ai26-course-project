# `eval/advanced_v1/` — Pure-RGB Closed-Loop Evaluation & Fixed Benchmark Panels

Closed-loop evaluation runtime and fixed deterministic benchmark panels for the Advanced Level (`multi40` = 40 tables / 336 objects; `single16` = 16 tables / 16 objects).

| File / Folder | Role |
|---|---|
| `eval_adv45_joint.py` | Main pure-RGB closed-loop evaluation entrypoint (Pi0.5 policy + SAM 3.1 + DP planner + safety guard) |
| `scan_r3.py`, `sam_cache.py`, `tilt_rim.py` | Pure-RGB SAM 3.1 perception, geometric filtering, and tilted-rim estimation |
| `network_r3.py`, `planner_place.py`, `table_memory.py` | Directed dependency graph, risk-aware DP task planner, and cross-transfer bowl-color memory |
| `handoff_r3.py`, `helm_verifier.py`, `rtc_r3.py` | Causal SADP atomic instruction switching, post-release basket verification, and fault recovery |
| `sim143.py`, `sim_fresh.py`, `sim91.py`, `panel143.py`, `loop91.py` | Isaac Lab deterministic simulator bridges and official terminal scoring hooks |
| `panels/` | Fixed held-out test panels: `multi20_panel_a.json` (T01–T20), `multi20_panel_b.json` (T21–T40), `single16_panel.json` (S01–S16) |
| `tests/` | Unit tests for perception, planning, and recovery upgrades |
