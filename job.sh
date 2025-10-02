#!/bin/bash
#SBATCH --job-name=optimize-with-vllm
#SBATCH --partition=cais               # 改成你集群的分区名
#SBATCH --nodes=1
#SBATCH --gres=gpu:8                   # 需要 8 张卡，vLLM 用前 4 张，训练用后 4 张
#SBATCH --cpus-per-task=16             # 按需
#SBATCH --mem=0                        # 或者给个具体内存
#SBATCH --time=1-00:00:00              # 2 天，按需
#SBATCH --output=logs/%j.out
#SBATCH --error=logs/%j.err

set -euo pipefail
mkdir -p logs images

echo "[`date`] Allocated node: $SLURMD_NODENAME"
echo "[`date`] SLURM job id: $SLURM_JOB_ID"

############################
# 1) 启动 vLLM API Server  #
############################
# 激活 vLLM 的环境（改成你的环境名）
# 确保在非交互式 shell 中正确初始化 conda
if command -v conda >/dev/null 2>&1; then
  eval "$(conda shell.bash hook)"
elif [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then
  source "$HOME/miniconda3/etc/profile.d/conda.sh"
elif [ -f "$HOME/anaconda3/etc/profile.d/conda.sh" ]; then
  source "$HOME/anaconda3/etc/profile.d/conda.sh"
else
  echo "[`date`] ERROR: conda not found. Please install or load conda (e.g., module load anaconda)."
  exit 1
fi
conda activate vllm  # <--- 改成你的

# 只让 vLLM 看到 0,1,2,3 号 GPU
export CUDA_VISIBLE_DEVICES=0,1,2,3
export VLLM_USE_FLASH_ATTENTION=0
export VLLM_USE_FLASH_ATTENTION_2=0

echo "[`date`] Starting vLLM on GPUs 0-3..."
python3 -m vllm.entrypoints.openai.api_server \
  --model /data/wenjie_jacky_mo/models/Qwen2.5-VL-72B-Instruct \
  --tensor-parallel-size 4 \
  --gpu-memory-utilization 0.5 \
  --max-model-len 4096 \
  --dtype bfloat16 \
  --host 0.0.0.0 --port 8000 \
  > logs/vllm_${SLURM_JOB_ID}.log 2>&1 &

VLLM_PID=$!
echo "[`date`] vLLM PID: ${VLLM_PID}"

# 退出时清理 vLLM
cleanup() {
  echo "[`date`] Cleaning up vLLM (PID ${VLLM_PID})"
  kill ${VLLM_PID} 2>/dev/null || true
}
trap cleanup EXIT TERM INT

# 等待端口就绪
echo "[`date`] Waiting for vLLM to be ready on :8000 ..."
for i in {1..120}; do
  if curl -s http://localhost:8000/v1/models >/dev/null 2>&1; then
    echo "[`date`] vLLM is up."
    break
  fi
  sleep 5
  if ! kill -0 ${VLLM_PID} 2>/dev/null; then
    echo "[`date`] vLLM crashed early. See logs/vllm_${SLURM_JOB_ID}.log"
    exit 1
  fi
  if [ $i -eq 120 ]; then
    echo "[`date`] vLLM failed to start within timeout."
    exit 1
  fi
done

######################################
# 2) 启动训练（使用 4,5,6,7 号 GPU）   #
######################################
# 切换到训练的环境（改成你的环境名）
conda deactivate || true
conda activate flux  # <--- 改成你的



# 只让训练看到 4,5,6,7 号 GPU
export CUDA_VISIBLE_DEVICES=4,5,6,7

echo "[`date`] Starting optimizing on GPUs 4-7..."
python /data/wenjie_jacky_mo/finetune_flux/optimize_latent_hybrid.py \
  --model-id black-forest-labs/FLUX.1-dev \
  --height 256 --width 256 \
  --num-inference-steps 30 \
  --prompt "Your favorite image." \
  --guidance-scale 5.0 \
  --iters 100 --lr 2e-3 \
  --target-mean 0.5 \
  --reg-weight 2.0 \
  --llm-base-url http://localhost:8000/v1 \
  --llm-api-key dummy \
  --llm-model /data/wenjie_jacky_mo/models/Qwen2.5-VL-72B-Instruct \
  --ref-a /data/wenjie_jacky_mo/DanceGRPO/images_dynamic/step18/flux_1_1.png \
  --ref-b /data/wenjie_jacky_mo/DanceGRPO/images_dynamic/step72/flux_0_5.png \
  --ref-c /data/wenjie_jacky_mo/DanceGRPO/images_dynamic_08/step28/flux_2_0.png \
  --nes-sigma 0.15 --nes-samples 32 \
  --save-all-steps \
  --save-dir /data/wenjie_jacky_mo/finetune_flux/latent_opt/optimize_with_high_guidance \
  # --use-lora --lora-rank 8 --lora-alpha 16 

echo "[`date`] optimizing finished."
