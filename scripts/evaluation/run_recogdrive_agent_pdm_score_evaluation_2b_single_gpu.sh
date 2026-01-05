set -x
echo "start single-GPU evaluation with cache"

TRAIN_TEST_SPLIT=navmini

export PYTHONPATH=/D2/NXT/vlm/chenhaiying/recogdrive-main:$PYTHONPATH
export NUPLAN_MAP_VERSION="/D2/NXT/vlm/dataset/navsim/maps/nuplan-maps-v1.0.json"
export NUPLAN_MAPS_ROOT="/D2/NXT/vlm/dataset/navsim/maps"
export NAVSIM_EXP_ROOT="/D2/NXT/vlm/chenhaiying/recogdrive-main/exp"
export NAVSIM_DEVKIT_ROOT="/D2/NXT/vlm/chenhaiying/recogdrive-main"
export OPENSCENE_DATA_ROOT="/D2/NXT/vlm/dataset/navsim"

# 通信相关设置（单卡时 NCCL 依然需要基本配置）
export NCCL_IB_DISABLE=0
export NCCL_P2P_DISABLE=0
export NCCL_SHM_DISABLE=0

MASTER_PORT=${MASTER_PORT:-63701}
PORT=${PORT:-63701}

# 单卡评估
GPUS=1
GPUS_PER_NODE=1
NODES=1

# 明确指定使用单个GPU（避免多GPU冲突）
export CUDA_VISIBLE_DEVICES=0

export MASTER_PORT=${MASTER_PORT}
export PORT=${PORT}

echo "GPUS: ${GPUS}"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES}"
export CUDA_LAUNCH_BLOCKING=1
# 内存优化：减少内存碎片化；避免在当前平台使用 expandable_segments 导致 allocator 断言问题
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128

CHECKPOINT="/D2/NXT/vlm/miaobinqi/models/ReCogDrive/ReCogDrive-2B-RL/ReCogDrive_Diffusion_Planner_2B_RL.ckpt"
# 预先计算好的 cache（含 last_hidden_state）路径，评估时不再跑 VLM
CACHE_PATH="/D2/NXT/vlm/chenhaiying/recogdrive-main/exp/recogdrive_agent_cache_dir_train"

echo "start evaluation (single GPU, using dataset cache)"
torchrun \
    --nproc_per_node=${GPUS} \
    ${NAVSIM_DEVKIT_ROOT}/navsim/planning/script/run_pdm_score_recogdrive.py \
    train_test_split=${TRAIN_TEST_SPLIT} \
    agent=recogdrive_agent \
    agent.checkpoint_path="'${CHECKPOINT}'" \
    agent.vlm_path='/D2/NXT/vlm/miaobinqi/models/ReCogDrive/ReCogDrive-VLM-2B' \
    agent.cam_type='single' \
    agent.grpo=False \
    agent.cache_hidden_state=False \
    agent.vlm_type='internvl' \
    agent.dit_type='small' \
    agent.vlm_size='small' \
    cache_path="${CACHE_PATH}" \
    use_cache_without_dataset=True \
    agent.sampling_method='ddim' \
    experiment_name=recogdrive_agent_eval_single_gpu > eval_2b_chen_single_gpu.txt 2>&1

echo "evaluation finished (single GPU)"


