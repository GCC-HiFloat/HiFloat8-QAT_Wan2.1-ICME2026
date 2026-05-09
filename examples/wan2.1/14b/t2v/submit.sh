SCRIPT=$1
NODE_NUM=$2
NAME=$3

ROOT_DIR=/train28/bitbrain/permanent/gblu2/version_release/wan2.1/MindSpeed-MM-master/examples/wan2.1/14b/t2v
TASK_NAME=_gblu2_$NAME
OUT_DIR=$ROOT_DIR/$TASK_NAME

mkdir -p $OUT_DIR

ky exp -C ng submit PtJob -a gblu2 -d "hif8_test" \
	--experimentName $NAME -e $SCRIPT \
	-l $OUT_DIR/${TASK_NAME}.log \
	-o $OUT_DIR/${TASK_NAME}\_err.log \
	-m 1900 \
	-c 200 \
	-r ndlp3-bitbrain-cogllm-reserved \
	--img reg.deeplearning.cn/ky/npu-arm:cann8.5.0-ubuntu22.04-20260212-beta \
	--useGpu  -g 8 \
	--useDist -w $NODE_NUM -k Ascend910B \
	--proID 1999 \
	--dataType local \
	--modelName $NAME \
	--modelVersion 0506 \
	--remoteDebug \
	--modelPath /train28/bitbrain/permanent/gblu2/version_release/wan2.1/MindSpeed-MM-master/examples/wan2.1/14b/t2v/ \
	--dataPath /train28/bitbrain/permanent/gblu2/version_release/wan2.1/MindSpeed-MM-master/examples/wan2.1/14b/t2v/ \
        # -x "dlp2-24-206"
        
	#--img reg.deeplearning.cn/ky/npu-arm:cann8.0.RC3-centos7.9-20241030 \
	#--img reg.deeplearning.cn/ky/npu-arm:cann8.0.RC2.2-centos7.9-20240828 \
	#--img reg.deeplearning.cn/ky/npu-arm:cann8.0.RC1.1-centos7.9-20240528 \

	# -s "dlp2-24-212 dlp2-24-208 dlp2-24-140 dlp2-24-213"

        #--img reg.deeplearning.cn/ky/npu-arm:cann7.0.1-centos7.9-20240201-0412 \

        #-r ndlp3-cogllm-public-ng \
	#-r ndlp3-bitbrain-cogllm-reserved \
        #-x "dlp2-19-034 dlp2-24-195"
        #--img reg.deeplearning.cn/ky/npu-arm:cann7.0.1-centos7.9-20240201-0313 \
        #--img reg.deeplearning.cn/ky/npu-arm:cann7.0.1-centos7.9-20240201 \
	#--weChatOnStatus \
        #--faultRetry \
        #--img reg.deeplearning.cn/ky/npu-arm:cann7.0.1-centos7.9-20240201 \
        #--img reg.deeplearning.cn/ky/npu-arm:cann7.0.RC1.3-centos7.9-20231119 \
        #--img reg.deeplearning.cn/ky/npu-arm:cann7.1-centos7.9-torch_npu-1.11.0.post6-cp37-20231228 \
	#--img reg.deeplearning.cn/ky/npu-arm:cann6.3.RC3.1-centos7.9-20230916 \
        #-x "dlp2-18-220 dlp2-18-214 dlp2-19-206 dlp2-19-222 dlp2-19-230 dlp2-18-230 dlp2-20-098 dlp2-20-103"
	#-s "dlp2-20-075 dlp2-20-078 dlp2-20-084 dlp2-20-086 dlp2-20-089 dlp2-20-091 dlp2-20-098 dlp2-20-103"
