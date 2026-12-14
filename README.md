# Media-Cognition-Pipeline
实时流媒体及深度学习推理加速通用处理框架，支持H264、H265、AAC、MP4、FLV、TS、RTSP、RTMP、SRT、YOLO。
* 音视频解封装(MP4、FLV、TS、RTSP、RTMP、SRT(TODO))、重采样、编解码(H264、H265、AAC；英伟达NVIDIA、昇腾Ascend、瑞芯微Rockchip)、封装(MP4、FLV、TS、RTMP、SRT)，视觉感知(YOLO目标检测 + ByteTrack多目标跟踪；英伟达NVIDIA、昇腾Ascend、海光Hygon、瑞芯微Rockchip)pipeline, 采用模块化、节点化和接口化管理。

# 解封装
* mp4
  * Media/FileReader
  * 使用ffmpeg实现
* flv/rtmp
  * Media/RtmpClient
  * libflv (https://github.com/BreakingY/libflv) + librtmp (https://git.ffmpeg.org/rtmpdump.git)
* ts/srt
  * Media/TsTransport
  * libmpeg2 (https://github.com/BreakingY/libmpeg2core)
  * TS：默认支持；SRT：需要添加cmake选项，`-DENABLE_SRT=ON`，并且需要安装libsrt。
  * libsrt安装
    * git clone https://github.com/Haivision/srt.git
    * cd srt && ./configure
    * make && make install
* rtsp
  * Media/RtspReader
  * simple-rtsp-client (https://github.com/BreakingY/simple-rtsp-client)

# 编解码(只能开启其中的一种)
* 音频编解码使用纯软方案。
* 视频编解码有以下实现：
  * FFmpeg硬编解码(FFHardDecoder.cpp、H264FFHardEncoder.cpp)
    * `cmake -DFFMPEG_NVIDIA=ON ..`
    * 仅支持英伟达显卡，支持软硬编解码自动切换(优先使用硬编解码-不是所有nvidia显卡都支持编解码、不支持则自动切换到软编解码，ffmpeg需要在编译安装的时候添加Nvidia硬编解码功能)。 博客地址：https://blog.csdn.net/weixin_43147845/article/details/136812735
  * FFmpeg纯软编解码(FFSoftDecoder.cpp、H264FFSoftEncoder.cpp)
    * `cmake -DFFMPEG_SOFT=ON ..`
    * 此时代码可以在任何Linux/Windows环境下运行,只需要安装ffmpeg即可
  * 昇腾DVPP V2版本编解码(DVPPDecoder.cpp、H264DVPPEncoder.cpp、DVPP_utils)
    * `cmake -DDVPP_MPI=ON ..`(先执行`source /usr/local/Ascend/ascend-toolkit/set_env.sh`)
    * 默认使用第0号NPU(MediaWrapper.h-->device_id_)
    * 考虑是实时性，不支持解码B帧，如果要支持B帧，请修改`DVPPDecoder.cpp-->HardVideoDecoder::Init`，把`chn_attr_.video_attr.ref_frame_num`增大即可
  * NVIDIA x86编解码(NVIDIADecoder.cpp、H264NVIDIAEncoder.cpp、Nvcodec_utils)
    * `cmake -DNVIDIA_SDK_X86=ON ..`(先导入环境变量`export PATH=$PATH:/usr/local/cuda/bin`和`export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/usr/local/cuda/lib64`)
    * 使用NVIDIA x86原生SDK(https://developer.nvidia.com/video_codec_sdk/downloads/v11), 项目使用Video_Codec_SDK_11.0.10版本，测试驱动版本为550.163.01, Nvcodec_utils目录里的文件都是从Video_Codec_SDK_11.0.10中提取的，因为Video_Codec_SDK_11.0.10中文件很多，实际使用过程中并不是所有的都需要，Nvcodec_utils里面只提取出来本项目使用的文件，并进行分类。使用前需要设置编码方式(不是所有的显卡都支持硬编码,默认使用软编码, MediaWrapper.h-->use_nv_enc_flag_)，默认使用第0号GPU(MediaWrapper.h-->device_id_), 需要安装cuda(版本无要求)
  * NVIDIA arm(Jetson)编解码(JetsonDecoder.cpp、H264JetsonEncoder.cpp、Jetson_utils)
    * include和common(来自/usr/src/jetson_multimedia_api/)两个文件夹在windows上打开有问题，所以以压缩包的形式传上来的，需要在linux下解压。
    * `cd HardCodec/Jetson_utils`
    * `tar -zxvf include.tar.gz`  
    * `tar -zxvf common.tar.gz`
    * `cmake -DNVIDIA_SDK_ARM=ON ..`(先导入环境变量`export PATH=$PATH:/usr/local/cuda/bin`和`export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/usr/local/cuda/lib64`)
    * Jetpack版本： 5.0.2，Jetpack 5.x编解码是通用的，但是5.0.2编译出来的库不能直接在其他5.x版本上使用，把代码放到目标机器上重新编译即可(不需要替换jetson_multimedia_api头文件)
    * 实现参考：jetson_multimedia_api/samples/02_video_dec_cuda、jetson_multimedia_api/samples/01_video_encode
    * 考虑到Jetson一般作为边缘设备，为了降低时延，Jetson默认不支持解码B帧，解码B帧会出现画面倒退的情况，如果要支持B帧请修改`Jetson_utils-->JetsonDec.cpp`，注释掉`JetsonDec::decode_pro`中的`ret = ctx.dec->disableDPB();`
  * MPP-瑞芯微(MPPDecoder.cpp、H264MPPEncoder.cpp)
    * 把`https://github.com/airockchip/librga`里面的`include`和`libs`拷贝到`third_party/rockchip/librga`里面
    * `export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:{PATH}/third_party/rockchip/librga/libs/Linux/gcc-aarch64`
    * `cmake -DMPP=ON ..`
    * 解码器内存分配模式: 半内部分配模式
    

# 封装
* mp4
  * Media/MediaMuxer
  * 使用ffmpeg实现
* flv/rtmp
  * Media/RtmpClient
  * libflv (https://github.com/BreakingY/libflv) + librtmp (https://git.ffmpeg.org/rtmpdump.git)
* ts/srt
  * Media/TsTransport
  * libmpeg2 (https://github.com/BreakingY/libmpeg2core)
  * TS：默认支持；SRT：需要添加cmake选项，`-DENABLE_SRT=ON`
  * 需要安装libsrt(https://github.com/Haivision/srt)
    * git clone https://github.com/Haivision/srt.git
    * cd srt && ./configure
    * make && make install

# 视觉感知(YOLO + ByteTrack)
* NVIDIA TensorRT
  * 先导入环境变量`export PATH=$PATH:/usr/local/cuda/bin`和`export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/usr/local/cuda/lib64`
  * `-D<NVIDIA_SDK_X86/NVIDIA_SDK_ARM>=ON -DDETECTION_NVIDIA=ON`
  * TensorRT-10.4.0.26
  * `trtexec --onnx=yolo26s.onnx --minShapes=images:1x3x640x640 --optShapes=images:4x3x640x640 --maxShapes=images:4x3x640x640 --saveEngine=yolo26s.engine --fp16`
* Ascend CANN
  * `-DDVPP_MPI=ON -DDETECTION_ASCEND=ON`
  * CANN 8.2.RC1
  * `atc --model=yolo26s.onnx --framework=5 --input_shape=images:-1,3,640,640 --dynamic_batch_size="1,2,3,4" --insert_op_conf=script/insert_op.cfg --output=yolo26s --soc_version=Ascend310P3  --precision_mode_v2=mixed_float16`
* Hygon MIGraphX
  * `-DFFMPEG_SOFT=ON -DDETECTION_HYGON=ON`
  * `source /etc/profile.d/dtk.sh`
  * `source /etc/profile.d/migraphx.sh`
  * `source /opt/dtk/cuda/env.sh`
  * dtk26.04/migraphx5.2.0
  * 动态batch(migraphx暂不支持yolo26)
    * `migraphx-driver compile --onnx yolo26s.onnx --dyn-input-dim @images "[{min:1,max:8,optimals:[1,4,8]},3,640,640]" --binary -o yolo26s.mxr --fp16 --gpu`
  * 静态batch
    * `migraphx-driver compile --onnx yolo26s.onnx --input-dim @images 4 3 640 640 --binary -o yolo26s.mxr --fp16 --gpu`
* Rockchip RKNN
  * 把`https://github.com/airockchip/rknn-toolkit2`里面的`rknpu2/runtime`拷贝到`third_party/rockchip/rknn`里面
  * `export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:{PATH}/third_party/rockchip/rknn/runtime/Linux/librknn_api/aarch64`
  * 把`https://github.com/airockchip/librga`里面的`include`和`libs`拷贝到`third_party/rockchip/librga`里面
  * `export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:{PATH}/third_party/rockchip/librga/libs/Linux/gcc-aarch64`
  * `-DMPP=ON -DDETECTION_ROCKCHIP=ON`
  * 固定batch: `yolo export model=yolo26s.pt format=onnx imgsz=640` && `pip3 install rknn-toolkit2` && `cd script` && `python3 rknn_convert.py yolo26s.onnx rk3588 <i8/fp> yolo26s.rknn <batch:1/2/3/4>`
  * 输出有两个版本(1个yolo原始输出；2个截断的输出-默认)，通过TWO_OUTPUTS控制，1个yolo原始输出的时候时延也比2个截断的输出的时延高，动态batch存在问题，无法支持
* YOLO26: 动态batch, 80个类别
* ultralytics版本要求>=8.4.10
* 导出onnx: `pip install ultralytics` && `yolo export model=yolo26s.pt format=onnx imgsz=640 dynamic=True simplify=True`
  * 注意：YOLO26为端到端(NMS-free)模型，导出输出固定为`[N,300,6]`(x1,y1,x2,y2,score,class)，图内已完成NMS，`nms`参数无效。本项目后处理已按该格式实现；若换回YOLO11等输出`[N,4+nc,8400]`(需本地NMS)的模型，把各平台`YoloDetection*Node.cpp`中的`YOLO_E2E_OUTPUT`开关由1改为0即可。
* 目标跟踪：支持ByteTrack和OC-SORT两种跟踪算法(子模块`third_party/ByteTrack-cpp`、`third_party/OC_SORT_CPP`)，默认OC-SORT。
  * 切换：修改`Cognition/Detection/TrackerNode.h`中`TRACKER_TYPE`(改为`TRACKER_ALGO_BYTE`即ByteTrack)，重新编译。

# 框架搭建
* Warpper
* 基于解封装、编解码、封装、视觉感知模块搭建通用媒体处理及感知框架。
* 因为mp4需要在程序结束的时候写入尾数据，对于rtsp/rtmp实时流不适用，实时流写文件推荐使用flv和ts。
* MediaWrapper构造函数的output可为nullptr，此时不创建编码器和输出(文件/推流)，解封装、解码、感知推理及回调流程照常运行，适用于只需取解码帧数据或运行感知推理、不需要落盘/推流的场景。

# 说明
* 支持格式，视频：H264/H265，音频：AAC。
* 测试版本：
  * ffmpeg 4.0.5(ffmpeg==4.x，音频使用fdk-aac编码，确保安装的ffmpeg包含fdk-aac)
  * opencv 4.5.1
  * Ascend: CANN 8.2.RC1
  * NVIDIA: 
    * TensorRT: 10.4.0.26
    * X86: cuda 12.4; 驱动 550.163.01; Video_Codec_SDK 11.0.10
    * ARM: Jetson 5.0.2
  * Hygon DCU: DTK 26.04; migraphx 5.2.0
  * 瑞芯微: RK3588; MPP: 1.5.0-1(查看命令`dpkg-query -W | grep mpp`); RGA: `https://github.com/airockchip/librga`; rknn: `https://github.com/airockchip/rknn-toolkit2`
* ByteTrack依赖: `apt install libeigen3-dev`
* Jetson依赖：v4l2
* librtmp依赖：openssl
* Windows 软件安装参考：
  * https://sunkx.blog.csdn.net/article/details/146064215
* 代码模块划分如下图：
![MCP](https://github.com/user-attachments/assets/6a9cbe6a-8a61-47de-bdac-81dc5865e182)

# 感谢以下作者(.gitmodules子模块)
* spdlog: https://github.com/gabime/spdlog
* Bitstream: https://github.com/ireader/avcodec
* ByteTrack: https://github.com/Vertical-Beach/ByteTrack-cpp
* OC-SORT: https://github.com/Postroggy/OC_SORT_CPP
* librtmp: https://git.ffmpeg.org/rtmpdump
* pybind11: https://github.com/pybind/pybind11 v2.12.0
* libflv: https://github.com/BreakingY/libflv
* simple-rtsp-client: https://github.com/BreakingY/simple-rtsp-client
* libmpeg2core: https://github.com/BreakingY/libmpeg2core

# 编译
* `git clone --recursive https://github.com/BreakingY/Media-Cognition-Pipeline.git`
* 注意：rtmpdump官方仓库(git.ffmpeg.org)存在损坏的全零ref，`git clone --recursive`可能报`upload-pack: not our ref 0000...`而中止，并连带中断其余子模块的检出(表现为`src/third_party/`下目录为空或只剩`.git`、编译时报`spdlog/spdlog.h`等找不到)。遇此后在仓库根目录按下面顺序完整恢复:
  ```
  git submodule deinit -f --all              # 清理中断残留的半初始化状态
  cd src/third_party
  git init rtmpdump && cd rtmpdump           # 按名拉取rtmpdump，绕开损坏ref(不能整仓clone)
  git remote add origin https://git.ffmpeg.org/rtmpdump.git
  git fetch origin master tags/v2.6
  git checkout 138fdb258d9fc26f1843fd1b891180416c9dc575
  cd ../../..
  git submodule update --init --recursive --force  # 补齐其余7个子模块并强制铺开工作区
  git submodule status                       # 8行全部以空格开头即恢复完成
  ```
* 注意：源码位于`src`目录，构建需先进入`src`再创建build目录(`cd src`)，下文`cmake ..`等命令均在`src/build`下执行
1. Linux
   * `cd src`
   * `mkdir build`
   * `cd build`
   * `cmake -DFFMPEG_SOFT=ON ..`
   * `make -j`
2. Windows(MinGW + cmake)
   * `cd src`
   * `mkdir build`
   * `cd build`
   * `cmake -G "MinGW Makefiles" -DFFMPEG_SOFT=ON ..`
   * `mingw32-make -j`
3. 视觉感知
   * NVIDIA: `cmake -D<FFMPEG_SOFT/FFMPEG_NVIDIA/NVIDIA_SDK_X86/NVIDIA_SDK_ARM>=ON -DDETECTION_NVIDIA=ON ..`
   * ASCEND: `cmake -D<FFMPEG_SOFT/DVPP_MPI>=ON -DDETECTION_ASCEND=ON ..`
   * Hygon : `cmake -DFFMPEG_SOFT=ON -DDETECTION_HYGON=ON ..`
   * Rockchip: `cmake -DMPP=ON -DDETECTION_ROCKCHIP=ON ..`
# 测试：
1. pipeline测试：
   * `./MediaCodec <mp4(../Test/test*.mp4)>/<flv(../third_party/libflv/test/test_1280x720_h264_aac.flv)/ts(../third_party/libmpeg2core/media/h264_aac.ts)>/<srt url>/<rtsp url>/<rtmp url> <mp4>/<flv>/<ts>/<srt url>/<rtmp url>`
2. AI推理：
   * `./MediaCodec ../Test/test2.mp4 <mp4>/<flv>/<ts>/<srt url>/<rtmp url> <模型文件>`

# python接口
* 面向Python的实时流媒体+视觉感知加速库：C++负责采集、解封装、编解码加速、检测跟踪与输出(输入/输出支持文件mp4/flv/ts、RTSP、RTMP、SRT)，Python负责业务算法。

## 编译
1. 源码编译python需`./configure --enable-shared`；指定版本加`-DPython3_LIBRARY/-DPython3_INCLUDE_DIR/-DPython3_EXECUTABLE`，例如python3.12：`-DPython3_LIBRARY=/usr/local/lib/libpython3.12.so -DPython3_INCLUDE_DIR=/usr/local/include/python3.12 -DPython3_EXECUTABLE=/usr/local/bin/python3.12`，python3.7同理换成`libpython3.7m.so`/`include/python3.7m`/`bin/python3.7`。
2. `cd build && cmake -D<编解码方案>=ON -DMCP_PYBIND=ON <-DENABLE_SRT=ON> <-DDETECTION_*>=ON .. && make -j`：编解码方案(`FFMPEG_SOFT/FFMPEG_NVIDIA/NVIDIA_SDK_X86/NVIDIA_SDK_ARM/DVPP_MPI/MPP`)必开且仅开一种；视觉感知(`DETECTION_NVIDIA/DETECTION_ASCEND/DETECTION_HYGON/DETECTION_ROCKCHIP`)可不开，开启时也只能开一种。
3. 运行：`mcp_module.so`与`demo*.py`同目录；程序启动时日志打印本包的编译配置(codec/detection/pybind/srt)。

## 用法(模式与编译包绑定，运行时不能跨界)
* 媒体库模式(未开`DETECTION_*`的包)：`createMcpObject(输入, 输出)`不传模型，`registerImgcallback`注册回调收解码帧/PCM，Python处理后`addVideoFrame`/`addAudioFrame`送回编码输出；输出也可传None(只取帧做算法、不编码不输出，此时`addVideoFrame`/`addAudioFrame`无效果)；示例`demo.py`(多路压测`demo_test.py`)：`python demo.py <输入>`(不输出，只回调取帧) / `python demo.py <输入> <输出>`(回调+送回编码输出)。
* 推理回调模式(开`DETECTION_*`的包，模型必传，不传抛异常)：`createMcpObject(输入, output, device_id, 模型文件)`传入模型并`registerDetcallback`注册回调，C++完成解码->检测+跟踪，把解码帧、检测目标列表`(track_id, class_id, class_name, score, x1, y1, x2, y2)`和帧时间戳(ms，unix时间戳)回调给Python，由Python处理业务逻辑；不传output只回调，传output则C++把检测目标画在图像上后编码写入输出文件或实时流(此时回调收到的是原始帧拷贝)；示例`demo_pipeline.py`：`python demo_pipeline.py <输入> <模型文件>`(只回调) / `python demo_pipeline.py <输入> <输出> <模型文件>`(回调+带框输出)。

## API
* `initialization()`/`cleanUp()`：进程级初始化/退出。
* `createMcpObject(input, output=None, device_id=0, model=None)`：output传None(或省略)则不创建编码器和输出，`addVideoFrame`/`addAudioFrame`无效果(不报错)，回调不受影响；input/output均支持文件(mp4/flv/ts)/RTSP/RTMP/SRT。
* `registerImgcallback(obj, video_cb(img), audio_cb(pcm, data_len, spb, channels))`：媒体库模式；pcm为packed格式，`data_len`每通道sample数、`spb`每样本字节数、`channels`通道数。
* `registerDetcallback(obj, det_cb(img, dets, timestamp), audio_cb(同上))`：推理回调模式(检测包)；`timestamp`为解码前原始数据时间戳(ms，unix时间戳，可换算年月日)。
* `overHandle(obj)`：读尽返回True；`destoryMcpObject(obj)`：销毁对象。
* `addVideoFrame(obj, img)`/`addAudioFrame(obj, pcm, data_len, spb, channels)`：媒体库模式送回编码输出。

## 注意
* 回调收到的img是解码缓冲的视图，仅回调期间有效，需保留请`.copy()`。
* 回调在C++投递线程内同步执行且受GIL串行，重算法请在回调内只取数据、自行异步处理，避免阻塞后续帧(队列满丢帧)。

# 技术交流
* kxsun617@163.com
