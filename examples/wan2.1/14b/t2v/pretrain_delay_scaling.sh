#!/bin/bash
# source /usr/local/Ascend/cann/set_env.sh
# 该变量只用于规避megatron对其校验，对npu无效
export CUDA_DEVICE_MAX_CONNECTIONS=1
export ASCEND_SLOG_PRINT_TO_STDOUT=0
export ASCEND_GLOBAL_LOG_LEVEL=3
export TASK_QUEUE_ENABLE=1
export COMBINED_ENABLE=1
export CPU_AFFINITY_CONF=1
export HCCL_CONNECT_TIMEOUT=1200
export HCCL_SOCKET_IFNAME=eth0
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HIF8_DELAY=1

source /home3/bitbrain/gblu2/miniforge3/bin/activate
ENV=wan2.1
conda activate $ENV
export PATH=/home3/bitbrain/gblu2/miniforge3/envs/$ENV/bin:$PATH
export PYTHONPATH=:/home3/bitbrain/gblu2/miniforge3/envs/wan2.1/bin/python:/train28/bitbrain/permanent/gblu2/version_release/wan2.1/decord/python:/train28/bitbrain/permanent/gblu2/version_release/wan2.1/decord/python:/train28/bitbrain/permanent/gblu2/version_release/wan2.1/decord/python:/train28/bitbrain/permanent/gblu2/version_release/wan2.1/decord/python
source /usr/local/Ascend/cann/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
export LD_LIBRARY_PATH=/train28/bitbrain/permanent/gblu2/version_release/wan2.1/MindSpeed-MM-master/hif8/hif8_npu/quant/base/cusrc:/train28/bitbrain/permanent/gblu2/version_release/wan2.1/ffmpeg-4.4/libswscale:/train28/bitbrain/permanent/gblu2/version_release/wan2.1/ffmpeg-4.4/libswresample:/train28/bitbrain/permanent/gblu2/version_release/wan2.1/ffmpeg-4.4/libavutil:/train28/bitbrain/permanent/gblu2/version_release/wan2.1/ffmpeg-4.4/libavcodec:/train28/bitbrain/permanent/gblu2/version_release/wan2.1/ffmpeg-4.4/libavfilter:/train28/bitbrain/permanent/gblu2/version_release/wan2.1/ffmpeg-4.4/libavformat:/train28/bitbrain/permanent/gblu2/version_release/wan2.1/ffmpeg-4.4/libavforma:/train28/bitbrain/permanent/gblu2/version_release/wan2.1/ffmpeg-4.4/libavforma:$LD_LIBRARY_PATH
#/opt/lib_arm/Ascend/8.5.0_release/nnal/atb/latest/atb/cxx_abi_1/lib:/opt/lib_arm/Ascend/8.5.0_release/nnal/atb/latest/atb/cxx_abi_1/examples:/opt/lib_arm/Ascend/8.5.0_release/nnal/atb/latest/atb/cxx_abi_1/tests/atbopstest:/opt/lib_arm/Ascend/8.5.0_release/cann-8.5.0/lib64:/opt/lib_arm/Ascend/8.5.0_release/cann-8.5.0/lib64/plugin/opskernel:/opt/lib_arm/Ascend/8.5.0_release/cann-8.5.0/lib64/plugin/nnengine:/opt/lib_arm/Ascend/8.5.0_release/cann-8.5.0/opp/built-in/op_impl/ai_core/tbe/op_tiling/lib/linux/aarch64:/opt/lib_arm/Ascend/8.5.0_release/cann-8.5.0/tools/aml/lib64:/opt/lib_arm/Ascend/8.5.0_release/cann-8.5.0/tools/aml/lib64/plugin:/usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver:/opt/lib_arm/Ascend/8.3.RC1_251104/nnal/atb/latest/atb/cxx_abi_1/lib:/opt/lib_arm/Ascend/8.3.RC1_251104/nnal/atb/latest/atb/cxx_abi_1/examples:/opt/lib_arm/Ascend/8.3.RC1_251104/nnal/atb/latest/atb/cxx_abi_1/tests/atbopstest:/usr/local/Ascend/ascend-toolkit/latest/tools/aml/lib64:/usr/local/Ascend/ascend-toolkit/latest/tools/aml/lib64/plugin:/usr/local/Ascend/ascend-toolkit/latest/lib64:/usr/local/Ascend/ascend-toolkit/latest/lib64/plugin/opskernel:/usr/local/Ascend/ascend-toolkit/latest/lib64/plugin/nnengine:/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/op_tiling/lib/linux/aarch64:/usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver

NPUS_PER_NODE=8
# MASTER_ADDR=localhost
# MASTER_PORT=6000
# WORLD_SIZE=1
# RANK=0
TOTAL_WORLD_SIZE=$(($NPUS_PER_NODE*$WORLD_SIZE))

TP=1
PP=1
VP=1
CP=1
MBS=1
GRAD_ACC_STEP=1
DP=$(($TOTAL_WORLD_SIZE/$TP/$PP/$CP))
GBS=$(($MBS*$GRAD_ACC_STEP*$DP))

MM_DATA="/train28/bitbrain/permanent/gblu2/version_release/wan2.1/MindSpeed-MM-master/examples/wan2.1/14b/t2v/feature_data.json"
MM_MODEL="/train28/bitbrain/permanent/gblu2/version_release/wan2.1/MindSpeed-MM-master/examples/wan2.1/14b/t2v/pretrain_model.json"
MM_TOOL="/train28/bitbrain/permanent/gblu2/version_release/wan2.1/MindSpeed-MM-master/mindspeed_mm/tools/tools.json"
# LOAD_PATH="./weights/Wan-AI/Wan2.1-T2V-14B-Diffusers/transformer/"  # ensure the wandit weight be converted
# SAVE_PATH="path to save your wandit weight"
# LOAD_PATH="/train28/bitbrain/permanent/gblu2/version_release/wan2.1/Wan2.1-T2V-14B-Diffusers/transformer"
LOAD_PATH="/train28/bitbrain/permanent/gblu2/version_release/wan2.1/Wan2.1-T2V-14B-Diffusers-Convert"
SAVE_PATH="/train28/bitbrain/permanent/gblu2/version_release/wan2.1/MindSpeed-MM-master/examples/wan2.1/14b/t2v/output_delay_scaling"
layerzero_config="/train28/bitbrain/permanent/gblu2/version_release/wan2.1/MindSpeed-MM-master/examples/wan2.1/zero_config.yaml"

DISTRIBUTED_ARGS="
    --nproc_per_node $NPUS_PER_NODE \
    --nnodes $WORLD_SIZE \
    --node_rank $RANK \
    --master_addr $MASTER_ADDR \
    --master_port $MASTER_PORT
"

GPT_ARGS="
    --tensor-model-parallel-size ${TP} \
    --pipeline-model-parallel-size ${PP} \
    --virtual-pipeline-model-parallel-size ${VP} \
    --context-parallel-size ${CP} \
    --context-parallel-algo ulysses_cp_algo \
    --micro-batch-size ${MBS} \
    --global-batch-size ${GBS} \
    --num-workers 8 \
    --lr 1e-5 \
    --min-lr 1e-5 \
    --adam-beta1 0.9 \
    --adam-beta2 0.999 \
    --adam-eps 1e-8 \
    --lr-decay-style constant \
    --weight-decay 1e-2 \
    --lr-warmup-init 0 \
    --lr-warmup-iters 0 \
    --clip-grad 1.0 \
    --train-iters 5000 \
    --no-gradient-accumulation-fusion \
    --no-load-optim \
    --no-load-rng \
    --no-save-optim \
    --no-save-rng \
    --bf16 \
    --recompute-granularity full \
    --recompute-method block \
    --recompute-num-layers 40 \
    --use-distributed-optimizer \
    --overlap-grad-reduce \
    --use-fused-rmsnorm \
    --layerzero \
    --layerzero-config ${layerzero_config} \
    --attention-mask-type general \
"

MM_ARGS="
    --mm-data $MM_DATA \
    --mm-model $MM_MODEL \
    --mm-tool $MM_TOOL
"

OUTPUT_ARGS="
    --log-interval 1 \
    --save-interval 200 \
    --eval-interval 100 \
    --eval-iters 10 \
    --load $LOAD_PATH \
    --save $SAVE_PATH \
    --ckpt-format torch \
"

logfile=$(date +%Y%m%d)_$(date +%H%M%S)
mkdir -p logs
torchrun $DISTRIBUTED_ARGS /train28/bitbrain/permanent/gblu2/version_release/wan2.1/MindSpeed-MM-master/pretrain_sora.py \
    $GPT_ARGS \
    $MM_ARGS \
    $OUTPUT_ARGS \
    --distributed-backend nccl \
    2>&1 | tee logs/train_${logfile}.log

# chmod 440 logs/train_${logfile}.log
# find $SAVE_PATH -type d -exec chmod 750 {} \;
# find $SAVE_PATH -type f -exec chmod 640 {} \;
# STEP_TIME=`grep "elapsed time per iteration" logs/train_${logfile}.log | awk -F ':' '{print$5}' | awk -F '|' '{print$1}' | head -n 200 | tail -n 100 | awk '{sum+=$1} END {if (NR != 0) printf("%.1f",sum/NR)}'`
# SPS=`awk 'BEGIN{printf "%.3f\n", '${GBS}'*1000/'${STEP_TIME}'}'`
# echo "Elapsed Time Per iteration: $STEP_TIME, Average Samples per Second: $SPS"