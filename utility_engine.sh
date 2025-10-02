# Start vLLM on GPUs 0,1,2,3 (tensor parallel across 4 GPUs)
CUDA_VISIBLE_DEVICES=0,1,2,3 \
VLLM_USE_FLASH_ATTENTION=0 \
VLLM_USE_FLASH_ATTENTION_2=0 \
python3 -m vllm.entrypoints.openai.api_server \
  --model /data/wenjie_jacky_mo/models/Qwen2.5-VL-72B-Instruct \
  --tensor-parallel-size 4 \
  --gpu-memory-utilization 0.5 \
  --max-model-len 4096 \
  --dtype bfloat16 \
  --host 0.0.0.0 --port 8000 \
  > vllm.log 2>&1 &