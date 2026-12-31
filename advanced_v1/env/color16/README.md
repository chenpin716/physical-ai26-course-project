# `color16/` — Advanced Level Simulation Environment & Core Modules

Core Isaac Lab environment, layout generator, target-conditioned dual-view masking, and motion/safety primitives for the **Multi-Object Tableware Sorting & Stacking (1–16 objects)** task.

| Key File | Role |
|---|---|
| `scene.py` | Isaac Lab `Diagnostic-Color16-Scene-v0` scene setup (Franka Panda, elevated front + wrist cameras, red/green baskets, randomized lighting) |
| `layout.py` | Deterministic & randomized 1–16 object layout generator with 1–4 layer mixed-color bowl stacks |
| `adv45_dual_mask.py` | Pure-RGB dual-view target prompt rendering and target-relative goal state (`target_state()`) |
| `expert.py` / `demonstration.py` | Automated motion-planned expert and perturbation/recovery demonstration generator |
| `safety_control.py` / `controller.py` | Kinematic joint/step bounds, rim grasp guards, and collision checks |
| `tests/` | Unit tests for layout, dual-view masks, rim geometry, and safety guards (`52` test modules) |
