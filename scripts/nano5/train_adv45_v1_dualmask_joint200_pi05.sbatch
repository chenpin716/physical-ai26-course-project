#!/bin/bash
#SBATCH -J adv45_dualmask_j200
#SBATCH -A ACD114220
#SBATCH -p normal2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --gres=gpu:2
#SBATCH --mem=128G
#SBATCH --time=08:30:00
#SBATCH -o /home/allen0416/physicalai26/logs/adv45_dualmask_j200_%j.out
#SBATCH -e /home/allen0416/physicalai26/logs/adv45_dualmask_j200_%j.err

set -eo pipefail
module load cuda/12.6
set -u
if [ -d "$HOME/envs/ffmpeg_lib/lib" ]; then
  export LD_LIBRARY_PATH="$HOME/envs/ffmpeg_lib/lib:${LD_LIBRARY_PATH:-}"
fi
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export NCCL_IB_DISABLE=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

SRC_DS="/work/allen0416/adv45_v1_dualmask_joint200/dataset"
SHM_ROOT="/dev/shm/adv45_dualmask_j200_${SLURM_JOB_ID}"
SHM_DS="$SHM_ROOT/dataset"
SHM_OUT="$SHM_ROOT/out"
FINAL_DIR="$HOME/physicalai26/outputs/train/adv45-v1-dualmask-joint200-pi05-30k-ema"
BASE_CKPT="$HOME/physicalai26/pretrained/pi05_base_044"

mkdir -p "$HOME/physicalai26/logs" "$FINAL_DIR/checkpoints"
rm -rf "$FINAL_DIR/checkpoints"/* "$SHM_ROOT"
mkdir -p "$SHM_ROOT"

# Pre-flight: verify $HOME has >= 15 GB free (never write 7GB checkpoints to 99%-full /work!)
HOME_AVAIL_GB=$(df -BG "$HOME" | awk 'NR==2{gsub(/G/,"",$4); print $4}')
echo "[PreFlight] HOME free=${HOME_AVAIL_GB}G (need >=15G for 2x 7GB EMA snapshots)"
if [ "$HOME_AVAIL_GB" -lt 15 ]; then
  echo "ERROR: insufficient HOME quota (${HOME_AVAIL_GB}G < 15G)" >&2
  exit 2
fi

# Stage ~3.2 GB LeRobot v3.0 dataset into node RAM disk (/dev/shm) for zero I/O stalls
cp -r "$SRC_DS" "$SHM_DS"

sync_ema_ckpt() {
  local tag="$1"
  local src="$SHM_OUT/checkpoints/$tag/pretrained_model"
  local dst="$FINAL_DIR/checkpoints/$tag/pretrained_model"
  [ -d "$src" ] || return 0
  # Immediately prune heavy training_state (~18GB) in /dev/shm
  rm -rf "$SHM_OUT/checkpoints/$tag/training_state"
  # Ensure >= 9 GB free on $HOME before copying (prune oldest 010000 if saving 030000)
  local avail_gb
  avail_gb=$(df -BG "$HOME" | awk 'NR==2{gsub(/G/,"",$4); print $4}')
  if [ "$avail_gb" -lt 9 ] && [ "$tag" = "030000" ] && [ -d "$FINAL_DIR/checkpoints/010000" ]; then
    echo "[Sync] Pruning 010000 on HOME to make room for 030000 (avail=${avail_gb}G)"
    rm -rf "$FINAL_DIR/checkpoints/010000"
  fi
  mkdir -p "$dst"
  rsync -a "$src/" "$dst/"
  rm -rf "$SHM_OUT/checkpoints/$tag"
  echo "[Sync] Persisted EMA checkpoint $tag -> $dst ($(du -sh "$dst" | awk '{print $1}'))"
}

# Race-free watcher: waits for lerobot atomic `last -> <step>` symlink in /dev/shm, then syncs ONLY pretrained_model to $HOME
(
  CKPT_DIR="$SHM_OUT/checkpoints"
  SYNCED=""
  while true; do
    sleep 15
    [ -L "$CKPT_DIR/last" ] || continue
    LAST_TARGET="$(readlink "$CKPT_DIR/last" 2>/dev/null || true)"
    case "$LAST_TARGET" in
      010000|020000)
        if [[ "$SYNCED" != *"$LAST_TARGET"* ]]; then
          sleep 5
          sync_ema_ckpt "$LAST_TARGET"
          SYNCED="$SYNCED $LAST_TARGET"
        fi
        ;;
    esac
  done
) &
GUARD_PID=$!

cleanup() {
  kill "$GUARD_PID" 2>/dev/null || true
  rm -rf "$SHM_ROOT"
}
trap cleanup EXIT

cd "$HOME/physicalai26"
MASTER_PORT=$((29500 + (SLURM_JOB_ID % 1000)))

# Battle-tested OOM-free 2x H100 config (proven on 538403 @ 0.823s/step, data_s=0.027, loss=0.015 @ 10k!):
# Full-param Pi0.5 (freeze_vision_encoder=false) + Native 8D Joint Space + EMA 0.999
# + Critical-Phase Weighting (align=1, close=2, lower=5, release=6 @ 1.5x)
# Outputs directly to /dev/shm (252GB RAM disk) and syncs ONLY 7GB EMA pretrained_model to $HOME!
"$HOME/venv_pi/bin/accelerate" launch \
  --num_processes=2 \
  --num_machines=1 \
  --mixed_precision=bf16 \
  --main_process_port="$MASTER_PORT" \
  scripts/train_pi05_optimized.py \
  --ema_decay=0.999 \
  --ema_warmup_steps=1000 \
  --ema_device=cuda \
  --phase_weight_phases=1,2,5,6 \
  --phase_weight_value=1.5 \
  --dataset.repo_id=local/adv45-v1-dualmask-joint200 \
  --dataset.root="$SHM_DS" \
  --dataset.video_backend=pyav \
  --dataset.image_transforms.enable=false \
  --policy.type=pi05 \
  --policy.pretrained_path="$BASE_CKPT" \
  --policy.device=cuda \
  --policy.dtype=bfloat16 \
  --policy.gradient_checkpointing=true \
  --policy.freeze_vision_encoder=false \
  --policy.train_expert_only=false \
  --policy.compile_model=true \
  --policy.compile_mode=default \
  --policy.push_to_hub=false \
  --policy.optimizer_lr=2.5e-5 \
  --policy.scheduler_warmup_steps=1000 \
  --policy.scheduler_decay_steps=30000 \
  --policy.scheduler_decay_lr=2.5e-6 \
  --batch_size=16 \
  --num_workers=8 \
  --steps=30000 \
  --save_freq=10000 \
  --log_freq=200 \
  --eval_freq=0 \
  --output_dir="$SHM_OUT" \
  --job_name=adv45-v1-dualmask-joint200-pi05-30k-ema \
  --wandb.enable=false

# Final sync for any remaining EMA checkpoints (especially 030000)
kill "$GUARD_PID" 2>/dev/null || true
wait "$GUARD_PID" 2>/dev/null || true
for tag in 010000 020000 030000; do
  if [ -d "$SHM_OUT/checkpoints/$tag/pretrained_model" ] && [ ! -d "$FINAL_DIR/checkpoints/$tag/pretrained_model" ]; then
    sync_ema_ckpt "$tag"
  fi
done
echo "DONE adv45-v1-dualmask-joint200 30k EMA!"
