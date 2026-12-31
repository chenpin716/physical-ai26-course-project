#!/bin/bash
#SBATCH -J v1_p2_recap300
#SBATCH -A ACD114220
#SBATCH -p normal2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --gres=gpu:2
#SBATCH --mem=160G
#SBATCH --time=06:00:00
#SBATCH -o /home/allen0416/physicalai26/logs/v1_p2_recap300_%j.out
#SBATCH -e /home/allen0416/physicalai26/logs/v1_p2_recap300_%j.err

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

SRC_DS="$HOME/physicalai26/data/adv45_v1_p2_recap300/dataset"
SHM_ROOT="/dev/shm/v1_p2_recap300_${SLURM_JOB_ID}"
SHM_DS="$SHM_ROOT/dataset"
SHM_OUT="$SHM_ROOT/out"
FINAL_DIR="$HOME/physicalai26/outputs/train/v1-p2-recap300"
BACKUP_DIR="/work/$USER/v1-p2-recap300"
BASE_CKPT="$HOME/physicalai26/outputs/train/v1-grip-mix/checkpoints/016000/pretrained_model"

mkdir -p "$HOME/physicalai26/logs" "$FINAL_DIR/checkpoints"
if [ -n "$(ls -A "$FINAL_DIR/checkpoints")" ]; then echo "ERROR: $FINAL_DIR already holds a model" >&2; exit 2; fi
if [ -e "$BACKUP_DIR" ]; then echo "ERROR: $BACKUP_DIR already exists" >&2; exit 2; fi
rm -rf "$SHM_ROOT"
mkdir -p "$SHM_ROOT"

# Pre-flight: verify $HOME has >= 15 GB free (never write 7GB checkpoints to 99%-full /work!)
HOME_AVAIL_GB=$(df -BG "$HOME" | awk 'NR==2{gsub(/G/,"",$4); print $4}')
echo "[PreFlight] HOME free=${HOME_AVAIL_GB}G (need >=20G for 2x 7GB EMA snapshots)"
if [ "$HOME_AVAIL_GB" -lt 20 ]; then
  echo "ERROR: insufficient HOME quota (${HOME_AVAIL_GB}G < 20G)" >&2
  exit 2
fi

# Stage ~3.2 GB LeRobot v3.0 dataset into node RAM disk (/dev/shm) for zero I/O stalls
cp -r "$SRC_DS" "$SHM_DS"

persist() {  # copy SRC to DST with coreutils only; DST appears only after every byte was compared
  rm -rf "$2.partial" && mkdir -p "$2.partial" && cp -r "$1/." "$2.partial/" && diff -rq "$1" "$2.partial" && mv "$2.partial" "$2"
}

sync_ema_ckpt() {  # never deletes the source unless the copy was verified
  local tag="$1" avail_gb root dst
  local src="$SHM_OUT/checkpoints/$tag/pretrained_model"
  [ -d "$src" ] || return 0
  rm -rf "$SHM_OUT/checkpoints/$tag/training_state"
  avail_gb=$(df -BG "$HOME" | awk 'NR==2{gsub(/G/,"",$4); print $4}')
  if [ "$avail_gb" -lt 9 ] && [ "$tag" = "022000" ] && [ -d "$FINAL_DIR/checkpoints/011000" ]; then
    echo "[Sync] Pruning 011000 on HOME to make room for 022000 (avail=${avail_gb}G)"
    rm -rf "$FINAL_DIR/checkpoints/011000"
  fi
  for root in "$FINAL_DIR" "$BACKUP_DIR"; do  # HOME first, then the work area
    dst="$root/checkpoints/$tag/pretrained_model"
    if [ -d "$dst" ] || persist "$src" "$dst"; then
      rm -rf "$src"
      echo "[Sync] Persisted EMA checkpoint $tag -> $dst ($(du -sh "$dst" | awk '{print $1}'))"
      return 0
    fi
    echo "[Sync] saving $tag to $root failed"
  done
  echo "ALERT [Sync] could not save $tag; it is still in $src"
  return 1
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
      011000)
        if [[ "$SYNCED" != *"$LAST_TARGET"* ]]; then
          sleep 5
          if sync_ema_ckpt "$LAST_TARGET"; then SYNCED="$SYNCED $LAST_TARGET"; else sleep "${RETRY_S:-60}"; fi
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
echo "30840a57ba92fe696cc928c99d4fe5a4214c553b1a115e167a1f40cf1e05af9a  scripts/train_pi05_p2_recap.py" | sha256sum -c -
MASTER_PORT=$((29500 + (SLURM_JOB_ID % 1000)))

# Weights are trained in fp32 with bf16 autocast. With bf16 weights, 80-87% of the sampled backbone
# weights never moved in the 30k run: the updates were rounded away. Needs the 141 GB of an H200.
launch() {  # out steps save_freq log_freq warmup gradient_checkpointing
  "$HOME/venv_pi/bin/accelerate" launch \
    --num_processes=2 \
    --num_machines=1 \
    --mixed_precision=bf16 \
    --main_process_port="$MASTER_PORT" \
    scripts/train_pi05_p2_recap.py \
    --speedups \
    --scored_only \
    --save_bf16 \
    --ema_decay=0.999 \
    --ema_warmup_steps="$5" \
    --ema_device=cuda \
    --phase_weight_phases=1,2,5,6 \
    --phase_weight_value=1.5 \
    --high_stack_weight=1.5 \
    --recovery_weight=1.5 \
    --dataset.repo_id=local/v1-p2-recap300 \
    --dataset.root="$SHM_DS" \
    --dataset.video_backend=pyav \
    --dataset.image_transforms.enable=false \
    --policy.type=pi05 \
    --policy.pretrained_path="$BASE_CKPT" \
    --policy.device=cuda \
    --policy.dtype=float32 \
    --policy.gradient_checkpointing="$6" \
    --policy.freeze_vision_encoder=false \
    --policy.train_expert_only=false \
    --policy.compile_model=true \
    --policy.compile_mode=default \
    --policy.push_to_hub=false \
    --policy.optimizer_lr=2.5e-5 \
    --policy.scheduler_warmup_steps=500 \
    --policy.scheduler_decay_steps=22000 \
    --policy.scheduler_decay_lr=2.5e-6 \
    --batch_size=16 \
    --num_workers=8 \
    --steps="$2" \
    --save_freq="$3" \
    --log_freq="$4" \
    --eval_freq=0 \
    --output_dir="$1" \
    --job_name=v1-p2-recap300 \
    --wandb.enable=false
}

# Short check in the same allocation: 80 steps each way, then keep the faster setting that fits.
step_time() { grep -a -o "updt_s:[0-9.]*" "$1" | tail -3 | cut -d: -f2 | sort -n | sed -n 2p; }
BEST=""; BEST_T=999
for GC in false true; do  # without checkpointing is 36% faster and fits an H200; the slow setting is only a fallback
  LOG="$HOME/physicalai26/logs/v1_p2_recap300_${SLURM_JOB_ID}_gc_${GC}.log"
  if launch "$SHM_ROOT/check_$GC" 80 80 10 20 "$GC" > "$LOG" 2>&1; then
    BEST="$GC"; BEST_T="$(step_time "$LOG")"
    echo "[Check] checkpointing=$GC step=${BEST_T}s $(grep -a -o 'peak GPU memory.*' "$LOG" | tail -1)"
    mv "$SHM_ROOT/check_$GC/checkpoints/000080/pretrained_model" "$SHM_ROOT/check_model"
  else
    echo "[Check] checkpointing=$GC failed: $(grep -a 'Error' "$LOG" | tail -1 | cut -c1-200)"
  fi
  rm -rf "$SHM_ROOT/check_$GC"
  [ -z "$BEST" ] || break
done
[ -n "$BEST" ] || { echo "ERROR: both checks failed" >&2; exit 3; }
grep -a -q "Sampling .* scored frames" "$HOME/physicalai26/logs/v1_p2_recap300_${SLURM_JOB_ID}_gc_${BEST}.log"
grep -a -q "high stacks 1.5x, recovery 1.5x" "$HOME/physicalai26/logs/v1_p2_recap300_${SLURM_JOB_ID}_gc_${BEST}.log"
"$HOME/venv_pi/bin/python" - "$SHM_ROOT/check_model" "$BASE_CKPT" <<'PY'
import json, sys
from safetensors import safe_open
new, old = (safe_open(f"{p}/model.safetensors", "pt") for p in sys.argv[1:3])
cfg = json.load(open(sys.argv[1] + "/config.json"))
assert cfg["input_features"]["observation.state"]["shape"] == [14], cfg["input_features"]
assert cfg["dtype"] == "bfloat16" and set(new.keys()) == set(old.keys())
bad = [k for k in new.keys() if new.get_slice(k).get_dtype() != old.get_slice(k).get_dtype()]
assert not bad, bad[:3]
pre = json.load(open(sys.argv[1] + "/policy_preprocessor.json"))
shapes = [s["config"]["features"]["observation.state"]["shape"] for s in pre["steps"] if s["registry_name"] == "normalizer_processor"]
assert shapes == [[14]], shapes
moved = [k for k in new.keys() if "self_attn.q_proj.weight" in k and (new.get_tensor(k) != old.get_tensor(k)).any()]
assert moved, "no backbone weight changed"
print(f"[Check] saved model ok: state 14, bf16, {len(moved)} attention layers updated")
PY
# Prove on this node that a real model can be saved before spending hours on training.
persist "$SHM_ROOT/check_model" "$FINAL_DIR/save_test" || { echo "ERROR: cannot save a model to $FINAL_DIR" >&2; exit 5; }
rm -rf "$FINAL_DIR/save_test" "$SHM_ROOT/check_model"
echo "[Check] save to HOME ok"
echo "[Check] training with checkpointing=$BEST (${BEST_T}s per step)"

launch "$SHM_OUT" 22000 11000 200 1000 "$BEST"

# Final save: keep the job (and the RAM copy) alive and retry until both models are verified on HOME.
kill "$GUARD_PID" 2>/dev/null || true
wait "$GUARD_PID" 2>/dev/null || true
for tag in 022000 011000; do
  for try in $(seq 1 30); do
    if sync_ema_ckpt "$tag"; then break; fi
    sleep "${RETRY_S:-60}"
  done
done
[ -s "$FINAL_DIR/checkpoints/022000/pretrained_model/model.safetensors" ] || [ -s "$BACKUP_DIR/checkpoints/022000/pretrained_model/model.safetensors" ] || { echo "ALERT final model was not saved" >&2; exit 4; }
echo "DONE"
