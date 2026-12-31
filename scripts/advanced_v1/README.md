# `scripts/advanced_v1/` — Data Collection, 4-Stage Training & Official Scoring

All executable scripts for the Advanced Level (`color16` V1) pipeline, separated cleanly from the stock course scripts:

```text
scripts/advanced_v1/
├── datagen/          # Automated Isaac Sim expert data collection & LeRobot v3 merging
│   ├── collect_color16_lerobot.py
│   ├── color16_sim_worker.py
│   ├── merge_color16_lerobot.py
│   ├── color16_quota.py
│   └── color16_quota_dense56.py
├── training/         # 4-stage full-parameter Pi0.5 fine-tuning (83,000 cumulative steps)
│   ├── train_pi05_optimized.py
│   ├── train_pi05_p2_recap.py
│   ├── train_adv45_v1_dualmask_joint200_pi05.sbatch   # Stage 1: 200 eps, 30k steps
│   ├── train_adv45_v1_target_joint307_pi05.sbatch     # Stage 2: 307 eps, 15k steps
│   ├── train_v1_grip_mix.sbatch                       # Stage 3: 205 eps, 16k steps
│   └── train_v1_p2_recap300.sbatch                    # Stage 4: 300 eps, 22k steps (Final)
└── eval/             # Official terminal scorer & runner helper
    ├── evaluate_color16.py
    └── run_eval_color16.sh
```

See [`results/advanced_v1/REPRODUCIBILITY.md`](../../results/advanced_v1/REPRODUCIBILITY.md) for exact environment setup and run commands.
