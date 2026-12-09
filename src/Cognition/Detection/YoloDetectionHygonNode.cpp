#if defined(DETECTION_HYGON)
#include "YoloDetectionNode.h"
#include "YoloPostprocess.hpp"
#include "dataProcess.h"
#define MY_ASSERT(x)                     \
    do {                                \
        if (!(x)) {                     \
            std::abort();               \
        }                               \
    } while (0)

static float GetUnpadSize(int new_w, int new_h, int orig_w, int orig_h, int &new_unpad_w, int &new_unpad_h){
    float r = std::min(static_cast<float>(new_h) / orig_h, static_cast<float>(new_w) / orig_w);
    new_unpad_w = static_cast<int>(std::round(orig_w * r));
    new_unpad_h = static_cast<int>(std::round(orig_h * r));
    return r;
}
static std::tuple<float, float, float>  PreprocessImage_GPU(cv::Mat &img, void *img_buffer, void *buffer, int input_h, int input_w, cudaStream_t stream)
{
    TimeMetrics t;
    t.startTimer();
    int orig_h = img.rows;
    int orig_w = img.cols;
    void *img_ptr = img.data;
    CHECK_CUDA(cudaMemcpyAsync(img_buffer, img_ptr, orig_h * orig_w * 3, cudaMemcpyHostToDevice, stream));

    preprocess_letter_bbox_resize((unsigned char *)img_buffer, nullptr, (float *)buffer, orig_w, orig_h, input_w, input_h, stream);
    // test
#if 0
    void *addr;
    CHECK_CUDA(cudaMalloc(&addr, input_w * input_h * 3));
    preprocess_letter_bbox_resize((unsigned char *)img_buffer, (unsigned char *)addr, nullptr, orig_w, orig_h, input_w, input_h);
    cv::Mat img_cpu(input_h, input_w, CV_8UC3);
    size_t bytes = input_w * input_h * 3;
    CHECK_CUDA(cudaMemcpy(img_cpu.data, addr, bytes, cudaMemcpyDeviceToHost));
    if(!cv::imwrite("output.jpg", img_cpu)){
        log_error("Failed to save image");
    } 
    CHECK_CUDA(cudaFree(addr));
    exit(0);
#endif

    int new_unpad_w, new_unpad_h;
    float r = GetUnpadSize(input_w, input_h, orig_w, orig_h, new_unpad_w, new_unpad_h);
    float dw = input_w - new_unpad_w;
    float dh = input_h - new_unpad_h;
    dw /= 2.0f;
    dh /= 2.0f;
    return std::make_tuple(r, dw, dh);
}
YoloDetectionNode::YoloDetectionNode(std::string eng_path, int device_id){
    eng_path_ = eng_path;
    device_id_ = device_id;
    CHECK_CUDA(cudaSetDevice(device_id));
    CHECK_CUDA(cudaStreamCreate(&stream_));
}
YoloDetectionNode::~YoloDetectionNode(){
    abort_ = true;
    // if(thread_run_flag_)
    //     worker_.join();
    if(worker_.joinable()) {
        worker_.join();
    }
    CHECK_CUDA(cudaStreamDestroy(stream_));
    log_debug("~YoloDetectionNode");
}
// 不同线程不能共用同一个program对象
void YoloDetectionNode::Init(){
#if 0
    // onnx
    migraphx::onnx_options onnx_options;
    onnx_options.map_input_dims["images"] = {(long unsigned int)batch_size_, 3, 640, 640};
    net_ = migraphx::parse_onnx(eng_path_, onnx_options);
#endif
    // mxr
    migraphx::file_options options;
    // options.device_id = device_id_;
    net_ = migraphx::load(eng_path_, options);

    log_debug("inputs:");
    std::unordered_map<std::string, migraphx::shape> inputs = net_.get_inputs();
    for (auto i : inputs){
        log_debug("  {}", i.first);
    }
    log_debug("outputs:");
    std::unordered_map<std::string, migraphx::shape> outputs = net_.get_outputs();
    for (auto i : outputs){
        log_debug("  {}", i.first);
    }
    input_name_ = inputs.begin()->first;
    input_shape_ = inputs.begin()->second;
    int N = input_shape_.lens()[0];
    int C = input_shape_.lens()[1];
    int H = input_shape_.lens()[2];
    int W = input_shape_.lens()[3];
    input_h_ = H;
    input_w_ = W;
    log_debug("batch size:{} channels:{} input_h:{} input_w:{}", N, C, H, W);
    output_name_ = outputs.begin()->first;
    output_shape_ = outputs.begin()->second;
    // int N = output_shape_.lens()[0];
    output_pred_ = output_shape_.lens()[1];
	anchors_ = output_shape_.lens()[2];
    log_debug("output_pred_:{} anchors_:{}", output_pred_, anchors_);
#if 0
    // onnx
    migraphx::target gpu_target = migraphx::gpu::target{};
    migraphx::quantize_fp16(net_);
    migraphx::compile_options options;
    options.device_id = device_id_;
    options.offload_copy = false;
    net_.compile(gpu_target, options);
    log_debug("{} compile success", eng_path_);
#endif

    for (auto x : net_.get_parameter_shapes()){
        parameter_map_[x.first] = migraphx::gpu::to_gpu(migraphx::generate_argument(x.second));
    } 

    // warm up
    net_.eval(parameter_map_);

    size_t input_len = batch_size_ * input_h_ * input_w_ * 3 * sizeof(float);
    CHECK_CUDA(cudaMalloc(&buffers_[0], input_len));
    size_t output_len = batch_size_ * output_pred_ * anchors_ * sizeof(float);
	CHECK_CUDA(cudaMalloc(&buffers_[1], output_len));
    output_ = new float[output_len];
}
void YoloDetectionNode::UnInit(){
    CHECK_CUDA(cudaFree(buffers_[0]));
    CHECK_CUDA(cudaFree(buffers_[1]));
    delete []output_;
}
int YoloDetectionNode::Inference(const int batch_size){
    // migraphx::shape infer_shape = migraphx::shape(input_shape_.type(), {(long unsigned int)batch_size, 3, (long unsigned int)input_h_, (long unsigned int)input_w_});
    migraphx::shape infer_shape = migraphx::shape(input_shape_.type(), {4, 3, (long unsigned int)input_h_, (long unsigned int)input_w_});
    parameter_map_[input_name_] = migraphx::argument{infer_shape, (float*)buffers_[0]};
    std::vector<migraphx::argument> results = net_.eval(parameter_map_);

    migraphx::argument result  = migraphx::gpu::from_gpu(results[0]);
    memcpy(output_, result.data(), batch_size * output_pred_ * anchors_ * sizeof(float));

    return 0;
}
void YoloDetectionNode::SetDataNode(std::shared_ptr<CollectorNode> collector, std::shared_ptr<RelayNode> relayer,std::shared_ptr<DistributorNode> distributor){
    collector_ = collector; 
    relayer_ = relayer; 
    distributor_ = distributor;
    worker_ = std::thread(&YoloDetectionNode::DetectThreadLoop, this);
    std::unique_lock<std::mutex> guard(mutex_init_);
    cond_init_.wait(guard);
}
void YoloDetectionNode::DetectThreadLoop(){
    thread_run_flag_ = true;
    CHECK_CUDA(cudaSetDevice(device_id_));
    Init();
    cond_init_.notify_one();
    TimeMetrics time_for_log;
    time_for_log.startTimer();
    while (!abort_) {
        if(!collector_){
            log_error("No data source available");
            return;
        }
        TimeMetrics t_detect;
        int list_size;
        std::vector<ImgPacket*> packets= collector_->GetBatch(batch_size_, list_size);
        if(packets.empty()){
            continue;
        }
        std::vector<std::tuple<float, float, float>> res_pre;
        int buffer_idx = 0;
        char* input_ptr = static_cast<char*>(buffers_[0]);
        TimeMetrics t;
        t.startTimer();
        for(int i = 0; i < packets.size(); i++){  
            ImgPacket* packet = packets[i];
            int new_unpad_w, new_unpad_h;
            GetUnpadSize(input_w_, input_h_, packet->context->width, packet->context->height, new_unpad_w, new_unpad_h);
            MemAllocate(packet->context, new_unpad_w, new_unpad_h, 3);
            void *img_buffer = packet->context->img_buffer;
            std::tuple<float, float, float> res = PreprocessImage_GPU(packet->img, img_buffer, input_ptr + buffer_idx, input_h_, input_w_, stream_);
            buffer_idx += input_h_ * input_w_ * 3 * sizeof(float);
            res_pre.push_back(res);
        }
        CHECK_CUDA(cudaStreamSynchronize(stream_));
        int pre_time = t.stopTimer();

        MY_ASSERT(packets.size() == res_pre.size());

        t.startTimer();
        if(Inference(packets.size()) < 0){
            log_error("Inference error");
        }
        int infer_time = t.stopTimer();

        t.startTimer();
        int one_output_len = output_pred_ * anchors_;
        for (int b = 0; b < res_pre.size(); ++b) {
            ImgPacket* packet = packets[b];
            auto [r, dw, dh] = res_pre[b];
            float* feat_b = output_ + b * one_output_len;
            int orig_h = packet->img.rows;
            int orig_w = packet->img.cols;
            DetectionInfo info;
            int num_classes = (int)(sizeof(class_names_)/sizeof(class_names_[0]));
            info.dets = PostprocessDetections(feat_b, output_pred_, anchors_, r, dw, dh, orig_w, orig_h, num_classes, /*conf*/0.5f, /*iou*/0.5f);
            info.class_names = std::vector<std::string>(std::begin(class_names_),std::end(class_names_));
            packet->info = info;
            if(relayer_){
                relayer_->Push(packet);
            }
            if(distributor_){
                distributor_->Push(packet);
            }
        }
        int after_time = t.stopTimer();
        int detect_all_time = t_detect.stopTimer();
        if(time_for_log.stopTimer() >= 1000) {
            time_for_log.startTimer();
            log_debug("detect_all_time:{} pre_time:{} infer_time:{} after_time:{} list_size:{}", detect_all_time, pre_time, infer_time, after_time, list_size);
        }
    }
    UnInit();
    log_debug("DetectThreadLoop finished");
}
#endif // DETECTION_HYGON