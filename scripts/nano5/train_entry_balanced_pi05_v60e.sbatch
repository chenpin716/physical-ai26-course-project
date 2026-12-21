#!/bin/bash
#SBATCH -J entry-v60e-pi05
#SBATCH -A ACD114220
#SBATCH -p normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=06:30:00
#SBATCH -o /home/allen0416/physicalai26/logs/entry_v60e_pi05_%j.out
#SBATCH -e /home/allen0416/physicalai26/logs/entry_v60e_pi05_%j.err

set -eo pipefail
module load cuda/12.6
set -u
if [ -d "$HOME/envs/ffmpeg_lib/lib" ]; then
  export LD_LIBRARY_PATH="$HOME/envs/ffmpeg_lib/lib:${LD_LIBRARY_PATH:-}"
fi
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

OUT_DIR="$HOME/physicalai26/outputs/train/entry-balanced-200-v60e-pi05"
rm -rf "$OUT_DIR"

# Safe disk guard: prune 006000/training_state >90s after model.safetensors finishes
# so saving 012000 stays well below /home 100G quota.
(
  CKPT_DIR="$OUT_DIR/checkpoints"
  while true; do
    sleep 60
    [ -d "$CKPT_DIR/006000/training_state" ] || continue
    if [ -f "$CKPT_DIR/006000/pretrained_model/model.safetensors" ]; then
      AGE=$(( $(date +%s) - $(stat -c %Y "$CKPT_DIR/006000/pretrained_model/model.safetensors") ))
      if [ "$AGE" -ge 90 ]; then
        rm -rf "$CKPT_DIR/006000/training_state"
      fi
    fi
  done
) &
GUARD_PID=$!
trap 'kill $GUARD_PID 2>/dev/null || true' EXIT

cd "$HOME/physicalai26"
"$HOME/venv_pi/bin/lerobot-train" \
  --dataset.repo_id=local/entry-balanced-200-v60e \
  --dataset.root="$HOME/physicalai26/datasets/local/entry-balanced-200-v60e" \
  --policy.type=pi05 \
  --policy.pretrained_path="$HOME/physicalai26/pretrained/pi05_base_044" \
  --policy.device=cuda \
  --policy.dtype=bfloat16 \
  --policy.gradient_checkpointing=true \
  --policy.train_expert_only=false \
  --policy.compile_model=true \
  --policy.compile_mode=default \
  --policy.push_to_hub=false \
  --policy.scheduler_decay_steps=20000 \
  --batch_size=32 \
  --num_workers=8 \
  --steps=12000 \
  --save_freq=6000 \
  --log_freq=200 \
  --eval_freq=0 \
  --output_dir="$OUT_DIR" \
  --job_name=entry-balanced-200-v60e-pi05 \
  --wandb.enable=false

rm -rf "$OUT_DIR/checkpoints/006000/training_state" "$OUT_DIR/checkpoints/012000/training_state"
ls -lh "$OUT_DIR/checkpoints/"
