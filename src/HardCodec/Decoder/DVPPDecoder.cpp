#ifdef USE_DVPP_MPI
#include "HardDecoder.h"
#include "time_util.h"
#include "dvpp_common.h"
#include <atomic>
#include <bitset>
static const uint64_t NANO_SECOND = UINT64_C(1000000000);
static std::mutex channel_id_mutex_;
static std::bitset<VDEC_MAX_CHN_NUM> channel_in_use;
static int32_t GetChannedId(){ // 互斥分配空闲通道号，防并发重号
    std::lock_guard<std::mutex> guard(channel_id_mutex_);
    for(int32_t i = 0; i < VDEC_MAX_CHN_NUM; ++i){
        if(!channel_in_use.test(i)){
            channel_in_use.set(i);
            return i;
        }
    }
    return -1;
}
static void ReleaseChannedId(int32_t id){ // 关闭时归还，槽位可复用
    if(id < 0 || id >= VDEC_MAX_CHN_NUM){
        return;
    }
    std::lock_guard<std::mutex> guard(channel_id_mutex_);
    channel_in_use.reset(id);
}
HardVideoDecoder::HardVideoDecoder(CODEC_TYPE codec_type)
{
    codec_type_ = codec_type;
    if(codec_type_ == CODEC_TYPE::CODEC_H264){
        chn_attr_.type = HI_PT_H264;
    }
    else if (codec_type_ == CODEC_TYPE::CODEC_H265){
        chn_attr_.type = HI_PT_H265;
    }
    else{
        log_error("codec type error");
        exit(1);
    }
    callback_ = NULL;
    time_inited_ = 0;
    now_frames_ = pre_frames_ = 0;
}
HardVideoDecoder::~HardVideoDecoder()
{
    Stop();
    for (std::list<HardDataNode *>::iterator it = es_packets_.begin(); it != es_packets_.end(); ++it){
        HardDataNode *packet = *it;
        delete packet;
    }
    es_packets_.clear();
    log_debug("~HardVideoDecoder");
}
void HardVideoDecoder::Stop(){
    CHECK_ACL(aclrtSetDevice(device_id_));
    abort_ = true;
    hi_mpi_vdec_stop_recv_stream(channel_id_); // 先打断阻塞在send_stream/get_frame中的线程，避免join死锁
    send_stream_thread_id_.join();
    get_pic_thread_id_.join();
    CHECK_DVPP_MPI(hi_mpi_vdec_destroy_chn(channel_id_));
    ReleaseChannedId(channel_id_);
    while (!out_buffer_pool_.empty()) {
        void* out_buffer = out_buffer_pool_.front();
        out_buffer_pool_.pop_front();
        CHECK_DVPP_MPI(hi_mpi_dvpp_free(out_buffer));
    }
    out_buffer_pool_.clear();
    if(in_es_buffer_){
        CHECK_DVPP_MPI(hi_mpi_dvpp_free(in_es_buffer_));
        in_es_buffer_ = NULL;
    }
    CHECK_DVPP_MPI(hi_mpi_vpc_destroy_chn(channel_id_color_));
    if(output_pic_.picture_address){
        CHECK_DVPP_MPI(hi_mpi_dvpp_free(output_pic_.picture_address));
        output_pic_.picture_address = NULL;
    }
    if(input_pic_.picture_address){
        CHECK_DVPP_MPI(hi_mpi_dvpp_free(input_pic_.picture_address));
        input_pic_.picture_address = NULL;
    }
    if(device_ptr_){
        CHECK_DVPP_MPI(hi_mpi_dvpp_free(device_ptr_));
        device_ptr_ = NULL;
    }
    if(image_ptr_){
        free(image_ptr_);
        image_ptr_ = NULL;
    }
    return;

}
void HardVideoDecoder::Init(int32_t device_id, int width, int height){
    device_id_ = device_id;
    width_ = width;
    height_ = height;
    // YUV420p stride
    width_stride_ = ALIGN_UP16(width);
    height_stride_ = ALIGN_UP2(height);
    CHECK_ACL(aclrtSetDevice(device_id_));
    CHECK_DVPP_MPI(hi_mpi_sys_init()); // hi_mpi_sys_init 必须在aclrtSetDevice之后
    chn_attr_.mode = HI_VDEC_SEND_MODE_FRAME; // Only support frame mode
    chn_attr_.pic_width = width;
    chn_attr_.pic_height = height;
    chn_attr_.stream_buf_size = width * height * 3 / 2;
    chn_attr_.frame_buf_cnt = 1;
    hi_pic_buf_attr buf_attr{(hi_u32)width, (hi_u32)height, 0, bit_width_, out_format_, HI_COMPRESS_MODE_NONE};
    chn_attr_.frame_buf_size = hi_vdec_get_pic_buf_size(chn_attr_.type, &buf_attr);
    if(chn_attr_.type == HI_PT_H265){
        chn_attr_.video_attr.ref_frame_num = 4;
    } 
    else{
        chn_attr_.video_attr.ref_frame_num = 3;
    }
    chn_attr_.video_attr.temporal_mvp_en = HI_TRUE;
    chn_attr_.video_attr.tmv_buf_size = hi_vdec_get_tmv_buf_size(chn_attr_.type, width, height);
    channel_id_ = GetChannedId();
    if(channel_id_ < 0){ // 256路全部在用
        log_error("no free vdec channel");
        exit(1);
    }
    CHECK_DVPP_MPI(hi_mpi_vdec_create_chn(channel_id_, &chn_attr_));

    hi_vdec_chn_param chn_param;
    CHECK_DVPP_MPI(hi_mpi_vdec_get_chn_param(channel_id_, &chn_param));
    chn_param.video_param.dec_mode = HI_VIDEO_DEC_MODE_IPB;
    chn_param.video_param.compress_mode = HI_COMPRESS_MODE_HFBC;
    chn_param.video_param.video_format = HI_VIDEO_FORMAT_TILE_64x16;
    chn_param.display_frame_num = 1; 
    chn_param.video_param.out_order = HI_VIDEO_OUT_ORDER_DISPLAY; // Display sequence
    CHECK_DVPP_MPI(hi_mpi_vdec_set_chn_param(channel_id_, &chn_param));
    CHECK_DVPP_MPI(hi_mpi_vdec_start_recv_stream(channel_id_));

    out_buffer_size_ = width_stride_ * height_stride_ * 3 / 2; // YUV420P
    for (uint32_t i = 0; i < pool_num_; i++) {
        void* out_buffer = NULL;
        CHECK_DVPP_MPI(hi_mpi_dvpp_malloc(device_id_, &out_buffer, out_buffer_size_));
        out_buffer_pool_.push_back(out_buffer);
    }

    // color convert
    hi_vpc_chn_attr st_chn_attr {};
    st_chn_attr.attr = 0;
    CHECK_DVPP_MPI(hi_mpi_vpc_sys_create_chn(&channel_id_color_, &st_chn_attr));
    input_pic_.picture_width = width_;
    input_pic_.picture_height = height_;
    input_pic_.picture_format = out_format_;
    /*
    input_pic_.picture_width_stride = width_;
    input_pic_.picture_height_stride = height_;
    input_pic_.picture_buffer_size = width_ * height_ * 3 / 2;
    */
    configure_stride_and_buffer_size(input_pic_);
    CHECK_DVPP_MPI(hi_mpi_dvpp_malloc(device_id_, &input_pic_.picture_address, input_pic_.picture_buffer_size));

    output_pic_.picture_width = width_;
    output_pic_.picture_height = height_;
    output_pic_.picture_format = out_format_color_;
    /*
    output_pic_.picture_width_stride = width_ * 3;
    output_pic_.picture_height_stride = height_;
    output_pic_.picture_buffer_size = width_ * height_ * 3;
    */
    configure_stride_and_buffer_size(output_pic_);
    CHECK_DVPP_MPI(hi_mpi_dvpp_malloc(device_id_, &output_pic_.picture_address, output_pic_.picture_buffer_size));

    
    CHECK_DVPP_MPI(hi_mpi_dvpp_malloc(device_id_, &in_es_buffer_, in_es_buffer_size_));

    CHECK_DVPP_MPI(hi_mpi_dvpp_malloc(device_id_, &device_ptr_, width_ * 3 * height_));
    send_stream_thread_id_ = std::thread(HardVideoDecoder::SendStream, this);
    get_pic_thread_id_ = std::thread(HardVideoDecoder::GetPic, this);
    return;
}
void *HardVideoDecoder::GetOutAddr(){
    while(!abort_){
        std::unique_lock<std::mutex> guard(out_buffer_pool_mutex_);
        if (!out_buffer_pool_.empty()) {
            void *addr = out_buffer_pool_.front();
            out_buffer_pool_.pop_front();
            guard.unlock();
            return addr;
        } else {
            auto now = std::chrono::system_clock::now();
            out_buffer_pool_cond_.wait_until(guard, now + std::chrono::milliseconds(100));
            guard.unlock();
            continue;
        }
    }
    return NULL;
}
void HardVideoDecoder::PutOutAddr(void *addr){
    if(!addr){
        return;
    }
    std::unique_lock<std::mutex> guard(out_buffer_pool_mutex_);
    out_buffer_pool_.push_back(addr);
    guard.unlock();
    out_buffer_pool_cond_.notify_one();
    return;
}
void HardVideoDecoder::VdecResetChn(){
    CHECK_DVPP_MPI(hi_mpi_vdec_stop_recv_stream(channel_id_));
    CHECK_DVPP_MPI(hi_mpi_vdec_reset_chn(channel_id_));
    CHECK_DVPP_MPI(hi_mpi_vdec_start_recv_stream(channel_id_));
    return;
}
void HardVideoDecoder::SetFrameFetchCallback(DecDataCallListner *call_func)
{
    callback_ = call_func;
    return;
}

void HardVideoDecoder::InputVideoData(unsigned char *data, int data_len, int64_t duration, int64_t pts)
{
    HardDataNode *node = new HardDataNode();
    node->es_data = (unsigned char *)malloc(data_len);
    memcpy(node->es_data, data, data_len);
    node->es_data_len = data_len;
    node->pts = pts;

    std::unique_lock<std::mutex> guard(packet_mutex_);
    es_packets_.push_back(node);
    guard.unlock();
    packet_cond_.notify_one();
    return;
}


void HardVideoDecoder::DecodeVideo(HardDataNode *data){
    hi_vdec_stream stream;
    hi_vdec_pic_info out_pic_info;
    if(data->es_data == NULL){
        stream.addr = NULL;
        stream.len = 0;
        stream.end_of_frame = HI_FALSE;
        stream.end_of_stream = HI_TRUE; // Stream end flage
        out_pic_info.vir_addr = 0;
        out_pic_info.buffer_size = 0;
        hi_mpi_vdec_send_stream(channel_id_, &stream, &out_pic_info, -1);
        return;
    }
    stream.pts = data->pts ? data->pts : GetCurrentTimeMs();
    stream.addr = (hi_u8*)in_es_buffer_; // Configure input stream address
    CHECK_ACL(aclrtMemcpy(stream.addr, in_es_buffer_size_, data->es_data, data->es_data_len, ACL_MEMCPY_HOST_TO_DEVICE));
    stream.len = data->es_data_len; // Configure input stream size
    stream.end_of_frame = HI_TRUE; // Configure flage of frame end
    stream.end_of_stream = HI_FALSE; // Configure flage of stream end

    out_pic_info.width = width_; // Output image width, supports resize, set 0 means no resize
    out_pic_info.height = height_; // Output image height, supports resize, set 0 means no resize
    out_pic_info.width_stride = width_stride_; // Output memory width stride
    out_pic_info.height_stride = height_stride_; // Output memory height stride
    out_pic_info.pixel_format = out_format_; // Configure output format

    stream.need_display = HI_TRUE;
    out_pic_info.vir_addr = (hi_u64)GetOutAddr();
    out_pic_info.buffer_size = out_buffer_size_;
    int ret = hi_mpi_vdec_send_stream(channel_id_, &stream, &out_pic_info, -1);
    if(ret != HI_SUCCESS){
        log_error("hi_mpi_vdec_send_stream error");
        PutOutAddr((void *)out_pic_info.vir_addr); // 发送失败归还输出buffer，防池耗尽停摆
    }
    return;
}
void *HardVideoDecoder::SendStream(void *arg){
    HardVideoDecoder *self = (HardVideoDecoder*)arg;
    CHECK_ACL(aclrtSetDevice(self->device_id_));
    while (!self->abort_) {
        std::unique_lock<std::mutex> guard(self->packet_mutex_);
        if (!self->es_packets_.empty()) {
            HardDataNode *pVideoPacket = self->es_packets_.front();
            self->es_packets_.pop_front();
            guard.unlock();
            self->DecodeVideo(pVideoPacket);

            delete pVideoPacket;
        } else {
            auto now = std::chrono::system_clock::now();
            self->packet_cond_.wait_until(guard, now + std::chrono::milliseconds(100));
            guard.unlock();
            continue;
        }
    }
    log_debug("SendStream Finished");
    return NULL;
}
void *HardVideoDecoder::GetPic(void *arg){
    HardVideoDecoder *self = (HardVideoDecoder*)arg;
    CHECK_ACL(aclrtSetDevice(self->device_id_));
    hi_video_frame_info frame;
    hi_vdec_stream stream;
    hi_vdec_supplement_info st_supplement{};
    int ret;
    while (!self->abort_) {
        ret = hi_mpi_vdec_get_frame(self->channel_id_, &frame, &st_supplement, &stream, 1000);
        void *output_buffer = NULL;
        if(ret == HI_SUCCESS){       
            output_buffer = (void*)frame.v_frame.virt_addr[0];
            int32_t dec_result = frame.v_frame.frame_flag;
            if((dec_result == 0) && (output_buffer != NULL)){ // get frame
                uint64_t pts = frame.v_frame.pts; // stream.pts
                // color convert
                uint64_t t1 = GetCurrentTimeMs();
                void *ptr_backup = self->input_pic_.picture_address;
                if(self->width_stride_ == self->input_pic_.picture_width_stride && self->height_stride_ == self->input_pic_.picture_height_stride){
                    self->input_pic_.picture_address = output_buffer;
                }
                else{
                    ret = prepare_input_data_from_device(self->input_pic_, (const char *)output_buffer, self->width_stride_, self->height_stride_);
                    if(ret < 0){
                        log_error("prepare_input_data_from_device {} ", ret);
                    }
                }
                uint32_t task_id;
                CHECK_DVPP_MPI(hi_mpi_vpc_convert_color(self->channel_id_color_, &self->input_pic_, &self->output_pic_, &task_id, -1));
                CHECK_DVPP_MPI(hi_mpi_vpc_get_process_result(self->channel_id_color_, task_id, -1));
                self->input_pic_.picture_address = ptr_backup;

                VideoFrame frame;
                frame.timestamp = static_cast<int64_t>(pts);
                if(!self->use_device_ptr_){
                    int size = self->width_ * self->height_ * 3;
                    if(!self->image_ptr_){
                        self->image_ptr_ = (unsigned char *)malloc(size);
                    }
                    // CHECK_ACL(aclrtMemcpy(self->image_ptr_ , size, self->output_pic_.picture_address, size, ACL_MEMCPY_DEVICE_TO_HOST));
                    ret = handle_output_data_from_device_to_host((const char *)self->image_ptr_, self->width_ * 3,  self->height_, self->output_pic_);
                    if(ret < 0){
                        log_error("handle_output_data_from_device_to_host {} ", ret);
                    }
                    cv::Mat frame_mat(self->height_, self->width_, CV_8UC3, self->image_ptr_);
                    cv::Mat frame_ret = frame_mat.clone();
                    frame.frame = frame_ret;
                    frame.device_ptr = nullptr;
                    frame.data_flag = 0;
                }
                else{
                    void *ptr;
                    if(self->output_pic_.picture_width_stride == self->width_ * 3 && self->output_pic_.picture_height_stride == self->height_){
                        ptr = self->output_pic_.picture_address;
                    }
                    else{
                        ret = handle_output_data_from_device_to_device((const char *)self->device_ptr_, self->width_ * 3,  self->height_, self->output_pic_);
                        if(ret < 0){
                            log_error("handle_output_data_from_device_to_host {} ", ret);
                        }
                        ptr = self->device_ptr_;
                    }
                    frame.device_ptr = ptr;
                    frame.data_flag = 1;
                }
                uint64_t t2 = GetCurrentTimeMs();
                if (self->callback_ != NULL) {
                    self->now_frames_++;
                    if (!self->time_inited_) {
                        self->time_inited_ = 1;
                        self->time_now_ = std::chrono::steady_clock::now();
                        self->time_pre_ = self->time_now_;
                    } else {
                        self->time_now_ = std::chrono::steady_clock::now();
                        long tmp_time = std::chrono::duration_cast<std::chrono::milliseconds>(self->time_now_ - self->time_pre_).count();
                        if (tmp_time > 1000) { // 1s
                            int tmp_frame_rate = (self->now_frames_ - self->pre_frames_ + 1) * 1000 / tmp_time;
                            log_debug("input frame rate {} fps, image processing latency {} ms", tmp_frame_rate, t2 - t1);
                            self->time_pre_ = self->time_now_;
                            self->pre_frames_ = self->now_frames_;
                        }
                    }
                    
                    self->callback_->OnRGBData(frame);
                }
            }
            else{
                // 0: Decode success
                // 1: Decode fail
                // 2: This result is returned for the second field of the interlaced field stream, which is normal.
                // 3: Reference frame number set error
                // 4: Reference frame size set error
                switch(dec_result){
                    case 1:
                        // log_error("Decode fail"); // Maybe haven't received a complete frame yet
                        break;
                    case 2:
                        // log_error("This result is returned for the second field of the interlaced field stream, which is normal.");
                        break;
                    case 3:
                        log_error("Reference frame number set error");
                        break;
                    case 4:
                        log_error("Reference frame size set error");
                        break;
                    default:
                        break;
                }
                
            }
            if(output_buffer != NULL){
                self->PutOutAddr(output_buffer);
            }
            CHECK_DVPP_MPI(hi_mpi_vdec_release_frame(self->channel_id_, &frame));
        }
    }
    log_debug("GetPic Finished");
    return NULL;
}
#endif
