#include "MediaWrapper.h"
#include <stdexcept>
static int64_t GetCurrentTimeMs()
{
    auto now = std::chrono::steady_clock::now();
    auto time_ms = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count();
    return static_cast<int64_t>(time_ms);
}
static constexpr AVSampleFormat kPcmFmt = AV_SAMPLE_FMT_S16;
static constexpr int kPcmChannels = 2;
static constexpr int kPcmRate = 44100;
static const char *CodecBuildName()
{
#if defined(USE_NVIDIA_X86)
    return "NVIDIA_SDK_X86";
#elif defined(USE_NVIDIA_ARM)
    return "NVIDIA_SDK_ARM";
#elif defined(USE_DVPP_MPI)
    return "DVPP_MPI";
#elif defined(USE_MPP)
    return "MPP";
#elif defined(USE_FFMPEG_NVIDIA)
    return "FFMPEG_NVIDIA";
#elif defined(USE_FFMPEG_SOFT)
    return "FFMPEG_SOFT";
#else
    return "NONE";
#endif
}
static const char *DetectBuildName()
{
#if defined(DETECTION_NVIDIA)
    return "NVIDIA";
#elif defined(DETECTION_ASCEND)
    return "ASCEND";
#elif defined(DETECTION_HYGON)
    return "HYGON";
#elif defined(DETECTION_ROCKCHIP)
    return "ROCKCHIP";
#else
    return "OFF";
#endif
}
void MediaWrapper::LogBuildConfig()
{
#if defined(MCP_PYBIND)
    static const char *pybind_name = "ON";
#else
    static const char *pybind_name = "OFF";
#endif
#if defined(ENABLE_LIBSRT)
    static const char *srt_name = "ON";
#else
    static const char *srt_name = "OFF";
#endif
    log_info("build config: codec:{} detection:{} pybind:{} srt:{}", CodecBuildName(), DetectBuildName(), pybind_name, srt_name);
    return;
}
MediaWrapper::MediaWrapper(const char *input, const char *output, const char *eng_path, int device_id)
{
    device_id_ = device_id;
#ifdef MCP_DETECTION
    if(eng_path == nullptr){
        log_error("eng_path is required in detection build");
        throw std::invalid_argument("eng_path is required when detection is enabled");
    }
    eng_path_ = eng_path;
    DetectModelInit(eng_path_, device_id_);
#endif
    has_output_ = (output != nullptr);
    if(has_output_){
        size_t len = strlen(output);
        if( strncmp(output, "rtmp://", 7) == 0 ){
            rtmp_push_client_ = new RtmpPushClient(output, FLV_RTMP);
        }
        else if( len >= 4 && memcmp(output + len - 4, ".flv", 4) == 0 ){
            rtmp_push_client_ = new RtmpPushClient(output, FLV_FILE);
        }
        else if( len >= 4 && memcmp(output + len - 4, ".mp4", 4) == 0 ){
            mp4_muxer_ = new Muxer(output);
        }
        else if( len >= 3 && memcmp(output + len - 3, ".ts", 3) == 0 ){
            ts_muxer_client_ = new TsMuxerClient(output, TS_FILE);
        }
        else if( strncmp(output, "srt://", 6) == 0 ){
            ts_muxer_client_ = new TsMuxerClient(output, TS_SRT);
        }
        else{
            log_error("unsupported output:%s", output);
            throw std::invalid_argument("unsupported output format");
        }
    }

    size_t len = strlen(input);
    if( strncmp(input, "rtsp://", 7) == 0 ){
        rtsp_client_proxy_ = new RtspClientProxy(input);
        BindSource(rtsp_client_proxy_);
    }
    else if( strncmp(input, "rtmp://", 7) == 0 ){
        rtmp_pull_client_ = new RtmpPullClient(input, FLV_RTMP);
        BindSource(rtmp_pull_client_);
    }
    else if( len >= 4 && memcmp(input + len - 4, ".flv", 4) == 0 ){
        rtmp_pull_client_ = new RtmpPullClient(input, FLV_FILE);
        BindSource(rtmp_pull_client_);
    }
    else if( strncmp(input, "srt://", 6) == 0 ){
        ts_demuxer_client_ = new TsDemuxerClient(input, TS_SRT);
        BindSource(ts_demuxer_client_);
    }
    else if( len >= 3 && memcmp(input + len - 3, ".ts", 3) == 0 ){
        ts_demuxer_client_ = new TsDemuxerClient(input, TS_FILE);
        BindSource(ts_demuxer_client_);
    }
    else if( len >= 4 && memcmp(input + len - 4, ".mp4", 4) == 0 ){
        reader_ = new MediaReader(input);
        BindSource(reader_);
    }
    else{
        log_error("unsupported input:%s", input);
        throw std::invalid_argument("unsupported input format");
    }
}
void MediaWrapper::MediaOverhandle()
{
    over_flag_ = true;
    return;
}
void MediaWrapper::InitEncoder(const cv::Mat& init_frame)
{
    if (hard_encoder_) {
        return;
    }
#if defined(USE_NVIDIA_X86)
    if(use_nv_enc_flag_){
        hard_encoder_ = new NVHardVideoEncoder();
    }
    else{
        hard_encoder_ =  new NVSoftVideoEncoder();
    }
#else // USE_NVIDIA_ARM / USE_DVPP_MPI / USE_MPP / USE_FFMPEG_SOFT / USE_FFMPEG_NVIDIA
    hard_encoder_ = new HardVideoEncoder();
#endif
#if defined(USE_NVIDIA_X86) || defined(USE_NVIDIA_ARM) || defined(USE_DVPP_MPI) || defined(USE_MPP)
    hard_encoder_->SetDevice(device_id_);
#endif
    hard_encoder_->Init(init_frame, fps_);
    hard_encoder_->SetDataCallback(static_cast<EncDataCallListner *>(this));
    return;
}
/**
 * 音视频解封装、解码
 */
// with startcode
void MediaWrapper::OnVideoData(VideoData data)
{
    if(rtsp_client_proxy_){ // rtsp
        FetchVideoCon(rtsp_client_proxy_);
    }
    else if(rtmp_pull_client_){ // rtmp flv
        FetchVideoCon(rtmp_pull_client_);
    }
    else if(ts_demuxer_client_){ // srt ts
        FetchVideoCon(ts_demuxer_client_);
    }
    else if(reader_){ // mp4 
        FetchVideoCon(reader_);
    }
    if (!hard_decoder_) {
        log_debug("video_type:{} width:{} height:{} fps_:{}", video_type_ == VIDEO_H264 ? "VIDEO_H264" : "VIDEO_H265", width_, height_, fps_);
        CODEC_TYPE type = CODEC_NONE;
        if(video_type_ == VIDEO_H264){
            type = CODEC_H264;
        }
        else if(video_type_ == VIDEO_H265){
            type = CODEC_H265;
        }
        hard_decoder_ = new HardVideoDecoder(type);
        hard_decoder_->SetFrameFetchCallback(static_cast<DecDataCallListner *>(this));
#if defined(USE_NVIDIA_X86) || defined(USE_NVIDIA_ARM) || defined(USE_DVPP_MPI) || defined(USE_MPP)
        hard_decoder_->Init(device_id_, width_, height_); // dvpp nvidia mpp
#if defined(DETECTION_NVIDIA) || defined(DETECTION_ASCEND) || defined(DETECTION_ROCKCHIP) // || defined(DETECTION_HYGON) 海光没有视频编解码(使用软件编解码)
        hard_decoder_->SetDeviceFlag(); // 设备指针零拷贝给推理
        log_debug("use device image ptr");
#endif
#endif
    }
    // int type;
    // if(video_type_ == VIDEO_H264){
    //     type = data.data[4] & 0x1f;
    // }
    // else{
    //     type = (data.data[4] >> 1) & 0x3f;
    // }
    hard_decoder_->InputVideoData(data.data, data.data_len, 0, 0); // 实时解码，不需要传递pts
    return;
}
// width adts
void MediaWrapper::OnAudioData(AudioData data)
{
    if(rtsp_client_proxy_){ // rtsp
        FetchAudioType(rtsp_client_proxy_);
    }
    else if(rtmp_pull_client_){ // rtmp flv
        FetchAudioType(rtmp_pull_client_);
    }
    else if(ts_demuxer_client_){ // srt ts
        FetchAudioType(ts_demuxer_client_);
    }
    else if(reader_){ // mp4
        FetchAudioType(reader_);
    }
    if (aac_decoder_ == nullptr) {
        log_debug("audio_type:AAC profile:{} samplerate:{} channels:{}", data.profile, data.samplerate, data.channels);
        aac_decoder_ = new AACDecoder();
        aac_decoder_->SetResampleArg(kPcmFmt, kPcmChannels, kPcmRate); // 重采样输出格式，解码器会把解码后的PCM数据重采样成设定的格式
        aac_decoder_->SetCallback(static_cast<DecDataCallListner *>(this));
    }
    aac_decoder_->InputAACData(data.data, data.data_len); // 实时解码，不需要传递pts
    return;
}

/**
 * 解码后音视频数据
 */
// 媒体库模式：解码帧零拷贝投递给Python，命中返回true
bool MediaWrapper::DeliverDecodedToPy(VideoFrame& frame)
{
#if defined(MCP_PYBIND)
    if (video_cb_ == nullptr){
        return false;
    }
    py::gil_scoped_acquire acquire;  // 获取 Python GIL
    py::array_t<unsigned char> arr(
        {frame.frame.rows, frame.frame.cols, frame.frame.channels()},  // shape
        frame.frame.data                                   // data pointer
    );

    video_cb_(arr);
    return true;
#else
    return false;
#endif
}
void MediaWrapper::OnRGBData(VideoFrame frame)
{
    // 拿到解码后的图像就可以根据自己的业务需求进行处理，例如：AI识别、opencv检测、图像渲染等。
    if (DeliverDecodedToPy(frame)) { // 媒体库模式：帧数据由Python接管，编码内容以addVideoFrame送回为准，不再向下流转
        return;
    }
#ifdef MCP_DETECTION
    if(context_ == nullptr){
        context_ = AddStream(static_cast<InferDataListner *>(this), width_, height_, fps_);
    }
    if(!frame.data_flag){
        StreamPushData(frame.frame, frame.timestamp, context_);
    }
    else{
        StreamPushData(frame.device_ptr, frame.timestamp, context_);
    }
    return;
#endif
    // 之后再把处理后的图像进行编码
    if(has_output_){
        InitEncoder(frame.frame);
        hard_encoder_->AddVideoFrame(frame.frame);
    }
    return;
}
#if defined(MCP_PYBIND)
void MediaWrapper::PyAddVideoFrame(cv::Mat frame){
    if(!has_output_){
        return;
    }
    InitEncoder(frame);
    hard_encoder_->AddVideoFrame(frame);
    return;
}
#endif
#ifdef MCP_DETECTION
static void DetectDraw(cv::Mat& img, DetectionInfo& info) {
    for (const auto& det : info.dets) {
        std::string label = "id:" + std::to_string(det.track_id);
        if (det.class_id >= 0 && det.class_id < info.class_names.size()) {
            label = info.class_names[det.class_id] + " " + label;
        }
        cv::rectangle(img, det.box, cv::Scalar(0, 255, 0), 2);
        int baseline = 0;
        cv::Size textSize = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, 0.8, 2, &baseline);
        cv::Point text(det.box.x, std::max(0.0f, det.box.y - 5));

        cv::putText(img, label, text, cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(0, 0, 255), 2);
    }
}
// 推理回调模式：原始帧+检测目标投递给Python；无输出时零拷贝包原指针，有输出时投递拷贝(原帧随后要被画框，避免与Python读写竞争)
void MediaWrapper::DeliverInferToPy(cv::Mat& img, DetectionInfo& info)
{
#if defined(MCP_PYBIND)
    if (det_cb_ == nullptr){
        return;
    }
    py::gil_scoped_acquire acquire;  // 获取 Python GIL
    py::array_t<unsigned char> arr;
    if(has_output_){
        arr = py::array_t<unsigned char>({img.rows, img.cols, img.channels()});
        memcpy(arr.mutable_data(), img.data, img.total()*img.elemSize());
    }
    else{
        arr = py::array_t<unsigned char>(
            {img.rows, img.cols, img.channels()},  // shape
            img.data                               // data pointer
        );
    }
    py::list dets;
    for (const auto& det : info.dets) {
        std::string label;
        if (det.class_id >= 0 && det.class_id < (int)info.class_names.size()) {
            label = info.class_names[det.class_id];
        }
        dets.append(py::make_tuple(det.track_id, det.class_id, label, det.score,
                                   det.box.x, det.box.y, det.box.x + det.box.width, det.box.y + det.box.height));
    }
    det_cb_(arr, dets);
#endif
}
void MediaWrapper::OnInferData(cv::Mat& img, DetectionInfo& info, int64_t timestamp){
    if(time_for_log_.stopTimer() >= 1000) {
        time_for_log_.startTimer();
        log_debug("pipeline delay:{}", GetCurrentTimeMs() - timestamp);
    }
    DeliverInferToPy(img, info); // 注册了检测回调则投递
    if(!has_output_){
        return;
    }
    DetectDraw(img, info);
    InitEncoder(img);
    hard_encoder_->AddVideoFrame(img);
    return;
}
#endif
// 解码PCM投递给已注册的音频回调(拷贝语义)，命中返回true
bool MediaWrapper::DeliverAudioToPy(unsigned char* packed, int buf_len, int data_len, int spb, int channels)
{
#if defined(MCP_PYBIND)
    if (audio_cb_ == nullptr){
        return false;
    }
    py::gil_scoped_acquire acquire;  // 获取 Python GIL
    py::array_t<unsigned char> arr(buf_len);
    memcpy(arr.mutable_data(), packed, buf_len);
    audio_cb_(arr, data_len, spb, channels);
    return true;
#else
    return false;
#endif
}
// FILE *fp_file = nullptr;
// data_len是单通道当本个数 LC-AAC:1024 HE-AAC:2048
void MediaWrapper::OnPCMData(AudioFrame frame)
{
    unsigned char **data = frame.data;
    int data_len = frame.data_len;
    int64_t timestamp = frame.timestamp;
    // 拿到解码后的PCM音频根据自己的业务需求进行处理，例如语音识别、语音合成等。
    // 之后再把处理后的音频进行编码
    if (has_output_ && aac_encoder_ == nullptr) {
        aac_encoder_ = new AACEncoder();
        // aac编码模块只接受packed模式的pcm数据
        // 和 aac_decoder_->SetResampleArg(AV_SAMPLE_FMT_S16,2,44100)保持一致即可，但如果aac_decoder_->SetResampleArg中指定了AV_SAMPLE_FMT_S16P,这里使用AV_SAMPLE_FMT_S16，数据就要转换成packed模型在送入队列
        aac_encoder_->Init(kPcmFmt, kPcmChannels, kPcmRate, data_len); // 输入格式，编码器会把PCM数据重采样成AAC编码器需要的格式然后进行编码
        aac_encoder_->SetCallback(static_cast<EncDataCallListner *>(this));
    }
    
    // 转换成packed在传送给aac编码模块
    enum AVSampleFormat dst_sample_fmt = kPcmFmt;
    int dst_nb_channels = kPcmChannels;
    int out_spb = av_get_bytes_per_sample(dst_sample_fmt);
    int buf_len = data_len * out_spb * dst_nb_channels;
    if (buffer_pcm_ == nullptr || (buffer_pcm_len_ < buf_len)) {
        buffer_pcm_ = (unsigned char *)realloc(buffer_pcm_, buf_len);
        buffer_pcm_len_ = buf_len;
    }
    int pos = 0;
    if (av_sample_fmt_is_planar(dst_sample_fmt)) { // plannar,dst_linesize=data_len*out_spb
        for (int i = 0; i < data_len; i++) {
            for (int c = 0; c < dst_nb_channels; c++)
                memcpy(buffer_pcm_ + pos, data[c] + i * out_spb, out_spb);
            pos += out_spb;
        }
    } else { // packed,dst_linesize=data_len*out_spb*out_channels
        memcpy(buffer_pcm_, data[0], data_len * out_spb * dst_nb_channels);
    }
    // 开启python接口的时候，媒体模式和检测模式公用一个音频回调接口，媒体模式pcm要通过addAudioFrame送回；检测模式下python什么都不管由这里直接进行编码输出
    if (DeliverAudioToPy(buffer_pcm_, buf_len, data_len, out_spb, dst_nb_channels)){
#if !defined(MCP_DETECTION)
        return;
#endif
    }
    if(has_output_){
        aac_encoder_->AddPCMFrame(buffer_pcm_, buf_len);
    }
    // if (fp_file == nullptr) {
    //     fp_file = fopen("test.pcm", "wb+");
    // }
    // fwrite(buffer_pcm_, 1, buf_len, fp_file); // ffplay -ar 44100 -ac 2 -f s16le -i test.pcm
    return;
}
#if defined(MCP_PYBIND)
void MediaWrapper::PyAddAudioFrame(uint8_t* data, int data_len, int spb, int channels){
    if(aac_encoder_){
        int buf_len = data_len * spb * channels;
        aac_encoder_->AddPCMFrame(data, buf_len);
    }
}
#endif
// static const char *enc_h264_filename = "out.h264";
// static FILE *enc_h264_fd = nullptr;
bool MediaWrapper::SetMediaInfo(){
    std::unique_lock<std::mutex> unique(media_info_mtx_);
    if((video_type_ == VIDEO_H264 || video_type_ == VIDEO_H265) && audio_type_ == AUDIO_AAC){
        if(mp4_muxer_){
            mp4_muxer_->SetMediaInfo(VideoType::VIDEO_H264, AudioType::AUDIO_AAC);
        }
        else if(ts_muxer_client_){
            ts_muxer_client_->SetVideoInfo(VideoType::VIDEO_H264);
            ts_muxer_client_->SetAudioInfo(AudioType::AUDIO_AAC);

        }
        return true;
    }
    bool have_video = false;
    bool have_audio = false;
    bool set_flag = false;
    if(reader_){
        // for file
        if(reader_->GetVideoType() == VIDEO_H264 || reader_->GetVideoType() == VIDEO_H265){
            have_video = true;
        }
        if(reader_->GetAudioType() == AUDIO_AAC){
            have_audio = true;
        }
        set_flag = true;
    }
    else if(rtsp_client_proxy_){
        // for sdp
        if(rtsp_client_proxy_->GetVideoType() == VIDEO_H264 || rtsp_client_proxy_->GetVideoType() == VIDEO_H265){
            have_video = true;
        }
        if(rtsp_client_proxy_->GetAudioType() == AUDIO_AAC){
            have_audio = true;
        }
        set_flag = true;
    }
    else if(rtmp_pull_client_){
        // need to probe
        time_now_ = std::chrono::steady_clock::now();
        nframe_counter_++;
        if (nframe_counter_ == 1) {
            time_pre_ = time_now_;
        }
        int64_t duration_t = std::chrono::duration_cast<std::chrono::seconds>(time_now_ - time_pre_).count();
        if(duration_t > 2){
            if(rtmp_pull_client_->GetVideoType() == VIDEO_H264 || rtmp_pull_client_->GetVideoType() == VIDEO_H265){
                have_video = true;
            }
            if(rtmp_pull_client_->GetAudioType() == AUDIO_AAC){
                have_audio = true;
            }
            set_flag = true;
        }
    }
    else if(ts_demuxer_client_){
        // need to probe
        time_now_ = std::chrono::steady_clock::now();
        nframe_counter_++;
        if (nframe_counter_ == 1) {
            time_pre_ = time_now_;
        }
        int64_t duration_t = std::chrono::duration_cast<std::chrono::seconds>(time_now_ - time_pre_).count();
        if(duration_t > 2){
            if(ts_demuxer_client_->GetVideoType() == VIDEO_H264 || ts_demuxer_client_->GetVideoType() == VIDEO_H265){
                have_video = true;
            }
            if(ts_demuxer_client_->GetAudioType() == AUDIO_AAC){
                have_audio = true;
            }
            set_flag = true;
        }
    }
    if(have_video && have_audio){
        if(mp4_muxer_){
            mp4_muxer_->SetMediaInfo(VideoType::VIDEO_H264, AudioType::AUDIO_AAC);
        }
        else if(ts_muxer_client_){
            ts_muxer_client_->SetVideoInfo(VideoType::VIDEO_H264);
            ts_muxer_client_->SetAudioInfo(AudioType::AUDIO_AAC);

        }
    }
    else if(have_video && !have_audio){
        if(mp4_muxer_){
            mp4_muxer_->SetMediaInfo(VideoType::VIDEO_H264, AudioType::AUDIO_NONE);
        }
        else if(ts_muxer_client_){
            ts_muxer_client_->SetVideoInfo(VideoType::VIDEO_H264);

        }
    }
    else if(!have_video && have_audio){
        if(mp4_muxer_){
            mp4_muxer_->SetMediaInfo(VideoType::VIDEO_NONE, AudioType::AUDIO_AAC);
        }
        else if(ts_muxer_client_){
            ts_muxer_client_->SetAudioInfo(AudioType::AUDIO_AAC);

        }
    }
    return set_flag;
}
void MediaWrapper::OnVideoEncData(unsigned char *data, int data_len, int64_t pts)
{
    // if (enc_h264_fd == nullptr) {
    //     enc_h264_fd = fopen(enc_h264_filename, "wb");
    // }
    // fwrite(data, 1, data_len, enc_h264_fd);
    if(rtmp_push_client_){
        rtmp_push_client_->SetVideoInfo(VideoType::VIDEO_H264);
        rtmp_push_client_->InputVideoData(data, data_len, pts);
        return;
    }

    if(!set_media_info_over_){
        if(!SetMediaInfo()){
            return;
        }
        set_media_info_over_ = true;
    }
    if(mp4_muxer_){
        mp4_muxer_->WriteVideo2File(data, data_len);
    }
    if(ts_muxer_client_){
        ts_muxer_client_->InputVideoData(data, data_len, pts);
    }
    return;
}
// static const char *enc_aac_filename = "out.aac";
// static FILE *enc_aac_fd = nullptr;
void MediaWrapper::OnAudioEncData(unsigned char *data, int data_len, int64_t pts)
{
    // if (enc_aac_fd == nullptr) {
    //     enc_aac_fd = fopen(enc_aac_filename, "wb");
    // }
    // fwrite(data, 1, data_len, enc_aac_fd);
    if(rtmp_push_client_){
        rtmp_push_client_->SetAudioInfo(AudioType::AUDIO_AAC);
        rtmp_push_client_->InputAudioData(data, data_len, pts);
        return;
    }

    if(!set_media_info_over_){
        if(!SetMediaInfo()){
            return;
        }
        set_media_info_over_ = true;
    }
    if(mp4_muxer_){
        mp4_muxer_->WriteAudio2File(data, data_len);
    }
    
    if(ts_muxer_client_){
        ts_muxer_client_->InputAudioData(data, data_len, pts);
    }
    return;
}
MediaWrapper::~MediaWrapper()
{

    if (reader_) {
        delete reader_;
        reader_ = nullptr;
    }
    if(rtsp_client_proxy_){
        delete rtsp_client_proxy_;
        rtsp_client_proxy_ = nullptr;
    }
    if(rtmp_pull_client_){
        delete rtmp_pull_client_;
        rtmp_pull_client_ = nullptr;
    }
    if(ts_demuxer_client_){
        delete ts_demuxer_client_;
        ts_demuxer_client_ = nullptr;
    }
    if (hard_decoder_) {
        delete hard_decoder_;
        hard_decoder_ = nullptr;
    }
#ifdef MCP_DETECTION
    EndStream(context_); // 先停推理线程(其回调使用编码器)，再删编码器
#endif
    if (hard_encoder_) {
        delete hard_encoder_;
        hard_encoder_ = nullptr;
    }
    if (aac_decoder_) {
        delete aac_decoder_;
        aac_decoder_ = nullptr;
    }
    if (aac_encoder_) {
        delete aac_encoder_;
        aac_encoder_ = nullptr;
    }
    if (mp4_muxer_) {
        delete mp4_muxer_;
        mp4_muxer_ = nullptr;
    }
    if(rtmp_push_client_){
        delete rtmp_push_client_;
        rtmp_push_client_ = nullptr;
    }
    if(ts_muxer_client_){
        delete ts_muxer_client_;
        ts_muxer_client_ = nullptr;
    }
    if (buffer_pcm_) {
        free(buffer_pcm_);
        buffer_pcm_ = nullptr;
    }
    log_debug("~MediaWrapper");
}