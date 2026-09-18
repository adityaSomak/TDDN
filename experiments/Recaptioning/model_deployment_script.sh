#!/bin/bash
ENV_NAME="tddn"
JOB_ID=$SLURM_JOB_ID
# Activate environment
source ~/miniconda3/etc/profile.d/conda.sh
conda activate "$ENV_NAME"

# Get node IP
HOSTNAME=$(hostname -s)
IP=$(hostname -I | awk '{print $1}')

echo "Running on $HOSTNAME ($IP)"

context_len=131072
model_port=8084
model_path="./model_checkpoints/hf_hub/google/gemma-4-31B-it"
model_name=${model_path#*/hf_hub/}
nvidia_visible_devices="6,7"
model_dir_name="${model_name//\//--}_port-${model_port}_gpus-${nvidia_visible_devices//,/-}"
api_key="xxx"
hostname -i
tensor_parallel_size=2
dtype="bfloat16"
host="0.0.0.0"
gpu_memory_utilization=0.95
max_log_len=16384
max_num_seqs=32
block_size=32
seed=42
tokenizer_mode="auto"
config_format="auto"
load_format="auto"
tool_call_parser="hermes"


unset NVIDIA_VISIBLE_DEVICES

VLLM_ARGS="/${model_dir_name} --dtype ${dtype}"
VLLM_ARGS+=" --trust-remote-code"
VLLM_ARGS+=" --port ${model_port}"
VLLM_ARGS+=" --host ${host}"
VLLM_ARGS+=" --max-model-len ${context_len}"
VLLM_ARGS+=" --tensor-parallel-size ${tensor_parallel_size}"
VLLM_ARGS+=" --api-key ${api_key}"
VLLM_ARGS+=" --uvicorn-log-level warning"
VLLM_ARGS+=" --seed ${seed}"
VLLM_ARGS+=" --gpu-memory-utilization ${gpu_memory_utilization}"
VLLM_ARGS+=" --max-log-len ${max_log_len}"
VLLM_ARGS+=" --max-num-seqs ${max_num_seqs}"
VLLM_ARGS+=" --block-size ${block_size}"
# VLLM_ARGS+=" --disable-sliding-window"
VLLM_ARGS+=" --served-model-name ${model_name}"
VLLM_ARGS+=" --tokenizer-mode ${tokenizer_mode}"
VLLM_ARGS+=" --config-format ${config_format}"
VLLM_ARGS+=" --load-format ${load_format}"
VLLM_ARGS+=" --tool-call-parser ${tool_call_parser}"
VLLM_ARGS+=" --enable-auto-tool-choice"
VLLM_ARGS+=" --attention-backend FLASH_ATTN"
VLLM_ARGS+=" --reasoning-parser gemma4"

docker rm -f ${model_dir_name} 2>/dev/null || true

docker run --rm --name ${model_dir_name} \
  --runtime nvidia \
  --entrypoint bash \
  --env NVIDIA_VISIBLE_DEVICES=${nvidia_visible_devices} \
  --env HF_DATASET_OFFLINE=1 \
  --env VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 \
  -v "${model_path}:/${model_dir_name}" \
  -p ${model_port}:${model_port} \
  --ipc=host \
  vllm/vllm-openai:v0.29.0 \
  -c "
    vllm serve ${VLLM_ARGS}
  "