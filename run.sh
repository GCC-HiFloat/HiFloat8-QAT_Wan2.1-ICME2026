# 特征提取
# bash examples/wan2.1/feature_extract/feature_extraction.sh 2>&1 | tee feature.log

# bash examples/wan2.1/14b/t2v/finetune_lora.sh 2>&1 | tee feature_lora.log  # 去掉lora配置单机会OOM, 不去掉lora可以训

# bash examples/wan2.1/14b/t2v/pretrain_fsdp2.sh 2>&1 | tee pretrain_fsdp2.log  # 单机8卡可以训

bash examples/wan2.1/14b/t2v/inference.sh 2>&1 | tee t2v_output_delay_scaling_iter_0001000_convert.log  # 单卡推理流程正常，多卡异常退出
