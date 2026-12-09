#if defined(DETECTION_ROCKCHIP)
#include "YoloDetectionNode.h"
#define TWO_OUTPUTS
typedef struct {
    int left;
    int top;
    int right;
    int bottom;
} image_rect_t;
typedef struct {
    int x_pad;
    int y_pad;
    float scale;
} letterbox_t;
#define MY_ASSERT(x)                     \
    do {                                \
        if (!(x)) {                     \
            std::abort();               \
        }                               \
    } while (0)
static char* ReadFromPath(std::string eng_path,int &model_size){
    std::ifstream file(eng_path, std::ios::binary);
    if (!file.good()) {
        std::cerr << "read " << eng_path << " error!" << std::endl;
        return nullptr;
    }
    char *trt_model_stream = nullptr;
    size_t size = 0;
    file.seekg(0, file.end);
    size = file.tellg();
    file.seekg(0, file.beg);
    trt_model_stream = new char[size];
    if(!trt_model_stream){
        return nullptr;
    }
    file.read(trt_model_stream, size);
    file.close();
    model_size = size;
    return trt_model_stream;
}
static void dump_tensor_attr(rknn_tensor_attr *attr)
{
    log_debug("  index={}, name={}, n_dims={}, dims=[{}, {}, {}, {}], n_elems={}, size={}, fmt={}, type={}, qnt_type={}, "
           "zp={}, scale={}",
           attr->index, attr->name, attr->n_dims, attr->dims[0], attr->dims[1], attr->dims[2], attr->dims[3],
           attr->n_elems, attr->size, get_format_string(attr->fmt), get_type_string(attr->type),
           get_qnt_type_string(attr->qnt_type), attr->zp, attr->scale);
}
YoloDetectionNode::YoloDetectionNode(std::string eng_path, int device_id){
    eng_path_ = eng_path;
    device_id_ = device_id;
    int model_size = 0;
    char *model_stream = ReadFromPath(eng_path, model_size);
    MY_ASSERT(model_stream != nullptr);

    int ret = rknn_init(&ctx_, model_stream, model_size, 0, NULL);
    if(ret < 0){
        log_error("rknn_init fail! ret={}", ret);
        MY_ASSERT(0);
    }
    delete []model_stream;

    rknn_input_output_num io_num;
    ret = rknn_query(ctx_, RKNN_QUERY_IN_OUT_NUM, &io_num, sizeof(io_num));
    if(ret != RKNN_SUCC){
        log_error("rknn_query fail! ret={]}", ret);
        MY_ASSERT(0);
    }
    log_debug("model input num: {}, output num: {}", io_num.n_input, io_num.n_output);
    log_debug("input tensors:");
    input_attrs_.resize(io_num.n_input);
    inputs_.resize(io_num.n_input);
    memset(input_attrs_.data(), 0, input_attrs_.size() * sizeof(rknn_tensor_attr));
    for(int i = 0; i < io_num.n_input; i++){
        input_attrs_[i].index = i;
        ret = rknn_query(ctx_, RKNN_QUERY_INPUT_ATTR, &(input_attrs_[i]), sizeof(rknn_tensor_attr));
        if(ret != RKNN_SUCC){
            log_error("rknn_query fail! ret={}", ret);
            MY_ASSERT(0);
        }
        dump_tensor_attr(&(input_attrs_[i]));
    }
    log_debug("output tensors:");
    output_attrs_.resize(io_num.n_output);
    outputs_.resize(io_num.n_output);
    memset(output_attrs_.data(), 0, output_attrs_.size() * sizeof(rknn_tensor_attr));
    for(int i = 0; i < io_num.n_output; i++){
        output_attrs_[i].index = i;
        ret = rknn_query(ctx_, RKNN_QUERY_OUTPUT_ATTR, &(output_attrs_[i]), sizeof(rknn_tensor_attr));
        if(ret != RKNN_SUCC){
            log_error("rknn_query fail! ret={}", ret);
            MY_ASSERT(0);
        }
        dump_tensor_attr(&(output_attrs_[i]));
    }
    // Check quantization type
    bool is_quant;
    if (output_attrs_[0].qnt_type == RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC && output_attrs_[0].type == RKNN_TENSOR_INT8){
        is_quant = true;
    }
    else{
        is_quant = false;
    }
    if (input_attrs_[0].fmt == RKNN_TENSOR_NCHW)
    {
        log_debug("model is NCHW input fmt");
        channel_ = input_attrs_[0].dims[1];
        input_h_ = input_attrs_[0].dims[2];
        input_w_ = input_attrs_[0].dims[3];
    }
    else
    {
        log_debug("model is NHWC input fmt");
        input_h_ = input_attrs_[0].dims[1];
        input_w_ = input_attrs_[0].dims[2];
        channel_ = input_attrs_[0].dims[3];
    }
    batch_size_ = input_attrs_[0].dims[0];
    log_debug("model input batch_size={}, height={}, width={}, channel={}", batch_size_, input_h_, input_w_, channel_);
#ifdef TWO_OUTPUTS
    int num_classes = (int)(sizeof(class_names_)/sizeof(class_names_[0]));
    for (int i = 0; i < output_attrs_.size(); i++){
        rknn_tensor_attr attr = output_attrs_[i];
        // scores shape: (n, 80, 8400) - NCHW format, dims[1] = 80
        if (attr.dims[1] == num_classes)
        {
            scores_idx_ = i;
        }
        // boxes shape: (n, 4, 8400) - NCHW format, dims[1] = 4
        else if (attr.dims[1] == 4)
        {
            boxes_idx_ = i;
        }
    }
    log_debug("scores_idx_={}, boxes_idx_={}", scores_idx_, boxes_idx_);
    if(scores_idx_ < 0 || boxes_idx_ < 0 || scores_idx_ == boxes_idx_){
        log_error("model outputs are not scores(n,80,8400)/boxes(n,4,8400), check convert outputs");
        MY_ASSERT(0);
    }
#else
    output_pred_ = output_attrs_[0].dims[1];
	anchors_ = output_attrs_[0].dims[2];
    log_debug("output_pred_={}, anchors_={}", output_pred_, anchors_);
#endif

    input_ptr_ = malloc(batch_size_ * input_h_ * input_w_ * channel_);
    MY_ASSERT(input_ptr_ != nullptr);
}
YoloDetectionNode::~YoloDetectionNode(){
    abort_ = true;
    // if(thread_run_flag_)
    //     worker_.join();
    if(worker_.joinable()) {
        worker_.join();
    }
    rknn_destroy(ctx_);
    free(input_ptr_);
    log_debug("~YoloDetectionNode");
}
int YoloDetectionNode::Inference(const int batch_size){
    int ret = 0;
    // rknn_tensor_attr attr = input_attrs_[0];
    // attr.dims[0] = batch_size;

    // ret = rknn_set_input_shapes(ctx_, 1, &attr);
    // if (ret != RKNN_SUCC) {
    //     log_error("rknn_set_input_shapes fail! ret={}", ret);
    //     return -1;
    // }

    inputs_[0].index = 0;
    inputs_[0].type = RKNN_TENSOR_UINT8;
    inputs_[0].fmt = RKNN_TENSOR_NHWC;
    inputs_[0].size = batch_size * input_w_ * input_h_ * channel_;
    inputs_[0].buf = input_ptr_;
    ret = rknn_inputs_set(ctx_, inputs_.size(), inputs_.data());
    if(ret < 0){
        log_error("rknn_input_set fail! ret={}", ret);
        return -1;
    }
    ret = rknn_run(ctx_, nullptr);
    if(ret < 0){
        log_error("rknn_run fail! ret={}", ret);
        return -1;
    }
    memset(outputs_.data(), 0, outputs_.size() * sizeof(rknn_output));
    for(int i = 0; i < outputs_.size(); i++){
        outputs_[i].index = i;
        outputs_[i].want_float = 1;  // Always request float output for simplified post-processing
    }
    ret = rknn_outputs_get(ctx_, outputs_.size(), outputs_.data(), NULL);
    if(ret < 0){
        log_error("rknn_outputs_get fail! ret={}", ret);
        return -1;
    }
    return 0;
}
void YoloDetectionNode::SetDataNode(std::shared_ptr<CollectorNode> collector, std::shared_ptr<RelayNode> relayer,std::shared_ptr<DistributorNode> distributor){
    collector_ = collector; 
    relayer_ = relayer; 
    distributor_ = distributor;
    worker_ = std::thread(&YoloDetectionNode::DetectThreadLoop, this);
}
/*
 * RGA cache一致性，按数据方向分三种:
 * 1. 设备写->设备读 (VPU解码帧->RGA): 不碰CPU cache，rga_buffer_handle_t句柄可缓存。
 * 2. 设备写->CPU读 (RGA写image_ptr_/input_ptr_): 驱动作业后invalidate，安全，句柄可缓存。
 * 3. CPU写->设备读 (CPU memcpy写pool块->RGA读): 新数据滞留CPU cache，硬件只读到DRAM旧数据，
 *    这是检测框"冻结"的原因。malloc句柄必须每次LetterBox前import、后release，不能常驻
 *    (要常驻就用dma-heap/ion的fd导入，驱动会逐作业同步cache)。
 * 总结：CPU 写的数据滞留在 cache 里、何时回写 DRAM 不确定，而 RGA/NPU 只认 DRAM，
 *      所以"CPU 写→硬件读"必须由驱动在作业前后做 cache 同步（fd 导入自动做，malloc+VA 靠每次 import/release 做），否则硬件读到的是旧数据。
 */
int LetterBox(void* src_bgr/*BGR*/, int src_size, int src_w_align/* ALIGN(src_w, 16)*/, int src_w, int src_h,
              void* dst_rgb, int dst_size, int dst_w, int dst_h, letterbox_t &letterbox)
{
    int resize_w = dst_w, resize_h = dst_h;
    float scale = 1.0f;

    float _scale_w = (float)dst_w / src_w;
    float _scale_h = (float)dst_h / src_h;
    if (_scale_w < _scale_h) {
        scale = _scale_w;
        resize_h = (int)(src_h * scale);
    } else {
        scale = _scale_h;
        resize_w = (int)(src_w * scale);
    }
    if (resize_w % 4 != 0) resize_w -= resize_w % 4;
    if (resize_h % 2 != 0) resize_h -= resize_h % 2;

    int drect_x = 0, drect_y = 0;
    if (_scale_w < _scale_h) {
        int y = (dst_h - resize_h) / 2;
        drect_y = y - (y % 2);
    } else {
        int x = (dst_w - resize_w) / 2;
        drect_x = x - (x % 2);
    }

    letterbox.scale = scale;
    letterbox.x_pad = drect_x;
    letterbox.y_pad = drect_y;

    rga_buffer_handle_t src_handle = importbuffer_virtualaddr(src_bgr, src_size);
    rga_buffer_handle_t dst_handle = importbuffer_virtualaddr(dst_rgb, dst_size);
    if(src_handle <= 0 || dst_handle <= 0){
        log_error("rga import fail! src_handle:{} dst_handle:{}", src_handle, dst_handle);
        if(src_handle > 0){
            releasebuffer_handle(src_handle);
        }
        if(dst_handle > 0){
            releasebuffer_handle(dst_handle);
        }
        return -1;
    }
    rga_buffer_t src = wrapbuffer_handle(src_handle, src_w, src_h, RK_FORMAT_BGR_888, src_w_align, src_h);
    rga_buffer_t dst = wrapbuffer_handle(dst_handle, dst_w, dst_h, RK_FORMAT_RGB_888, dst_w, dst_h);

    IM_STATUS st;
    rga_buffer_t pat; 
    memset(&pat, 0, sizeof(pat));
    im_rect srect = {0, 0, src_w, src_h};
    im_rect drect = {drect_x, drect_y, resize_w, resize_h};
    im_rect prect; 
    memset(&prect, 0, sizeof(prect));
    st = improcess(src, dst, pat, srect, drect, prect, 0);
    if(st != IM_STATUS_SUCCESS){
        log_error("improcess fail: {}", imStrError(st));
        releasebuffer_handle(src_handle);
        releasebuffer_handle(dst_handle);
        return -1; 
    }
    releasebuffer_handle(src_handle);
    releasebuffer_handle(dst_handle);
    return 0;
}
#ifdef TWO_OUTPUTS
/*
 *原始yolo26输出：(n, 300, 6)   每行 = [x1, y1, x2, y2, score, cls_id]
 * rknn_convert.py的输出：
 *  scores: (n, 80, 8400)   NCHW，80类 × 8400个anchor 的概率（已sigmoid）
 *  boxes:  (n, 4, 8400)    NCHW，xyxy，640 letterbox 坐标系
*/
#define PROP_BOX_SIZE 8400
#define OBJ_NUMB_MAX_SIZE 256
static std::vector<Detection> PostprocessDetections(
    std::vector<rknn_output> &outputs,
    letterbox_t letterbox,
    int input_w, int input_h,
    int orig_w, int orig_h,
    int &scores_idx, int &boxes_idx,
    int batch_id,
    int num_classes,
    float conf_thres = 0.5f)
{
    std::vector<Detection> dets;
    // Find scores and boxes tensors by shape
    float *scores_fp32 = nullptr;
    float *boxes_fp32 = nullptr;
    // Get float data (want_float=true was set in inference)
    scores_fp32 = (float *)outputs[scores_idx].buf + batch_id * num_classes * 8400;
    boxes_fp32 = (float *)outputs[boxes_idx].buf + batch_id * 4 * 8400;

    if (scores_fp32 == nullptr || boxes_fp32 == nullptr)
    {
        log_error("Output buffer is NULL!");
        return dets;
    }

    // scores shape: (1, 80, 8400), boxes shape: (1, 4, 8400)
    std::vector<std::pair<float, int>> candidates; // (score, index)

    // Iterate through all anchors
    for (int i = 0; i < PROP_BOX_SIZE; i++)
    {
        float max_score = -1.0f;
        int cls_id = -1;

        // Find max class score for this anchor
        for (int j = 0; j < num_classes; j++)
        {
            float score = scores_fp32[j * PROP_BOX_SIZE + i];
            if (score > max_score)
            {
                max_score = score;
                cls_id = j;
            }
        }

        // Threshold filter
        if (max_score > conf_thres)
        {
            candidates.push_back({max_score, i});
        }
    }

    // Sort by score and take TopK
    std::sort(candidates.begin(), candidates.end(),
              [](const std::pair<float, int> &a, const std::pair<float, int> &b)
              {
                  return a.first > b.first;
              });

    int count = std::min((int)candidates.size(), OBJ_NUMB_MAX_SIZE);

    for (int k = 0; k < count; k++)
    {
        int i = candidates[k].second;
        float max_score = candidates[k].first;

        // Find class id again
        int cls_id = -1;
        float score_check = -1.0f;
        for (int j = 0; j < num_classes; j++)
        {
            float score = scores_fp32[j * PROP_BOX_SIZE + i];
            if (score > score_check)
            {
                score_check = score;
                cls_id = j;
            }
        }

        // Get box coordinates (x1, y1, x2, y2)
        float x1 = boxes_fp32[0 * PROP_BOX_SIZE + i] - letterbox.x_pad;
        float y1 = boxes_fp32[1 * PROP_BOX_SIZE + i] - letterbox.y_pad;
        float x2 = boxes_fp32[2 * PROP_BOX_SIZE + i] - letterbox.x_pad;
        float y2 = boxes_fp32[3 * PROP_BOX_SIZE + i] - letterbox.y_pad;

        // Transform to original image coordinates
        float left = std::clamp(x1, 0.0f, static_cast<float>(input_w)) / letterbox.scale;
        float top = std::clamp(y1, 0.0f, static_cast<float>(input_h)) / letterbox.scale;
        float right = std::clamp(x2, 0.0f, static_cast<float>(input_w)) / letterbox.scale;
        float bottom = std::clamp(y2, 0.0f, static_cast<float>(input_h)) / letterbox.scale;
        left = std::max(0.f, std::min(left, (float)orig_w - 1.f));
        top = std::max(0.f, std::min(top, (float)orig_h - 1.f));
        right = std::max(0.f, std::min(right, (float)orig_w - 1.f));
        bottom = std::max(0.f, std::min(bottom, (float)orig_h - 1.f));
        float ww = right - left;
        float hh = bottom - top;
        if (ww <= 0.f || hh <= 0.f) continue;
        Detection d;
        d.box = cv::Rect2f(left, top, ww, hh);
        d.score = max_score;
        d.class_id = cls_id;
        d.track_id = -1;
        dets.push_back(d);
    }
    return dets;
}
#else
// 后处理解析格式开关(换模型只改这里)：
// 1 = YOLO26端到端(NMS-free)模型：输出[batch,300,6]每行(x1,y1,x2,y2,score,class)，图内已NMS
// 0 = YOLO11/one-to-many模型：输出[batch,4+nc,8400]每列(cx,cy,w,h+nc个分数)，需本地解码+NMS
#define YOLO_E2E_OUTPUT 1
#if !YOLO_E2E_OUTPUT
static float IoU(const cv::Rect2f& a, const cv::Rect2f& b) {
    float inter = (a & b).area();
    float uni = a.area() + b.area() - inter;
    return uni <= 0.f ? 0.f : inter / uni;
}

static std::vector<int> NMS(const std::vector<Detection>& dets, float iou_thres) {
    std::vector<int> order(dets.size());
    for (size_t idx = 0; idx < order.size(); ++idx) {
        order[idx] = static_cast<int>(idx);
    }
    std::sort(order.begin(), order.end(), [&](int i, int j){
        return dets[i].score > dets[j].score;
    });

    std::vector<int> keep;
    std::vector<char> removed(dets.size(), 0);
    for (size_t _i = 0; _i < order.size(); ++_i) {
        int i = order[_i];
        if (removed[i]) continue;
        keep.push_back(i);
        for (size_t _j = _i + 1; _j < order.size(); ++_j) {
            int j = order[_j];
            if (removed[j]) continue;
            if (dets[i].class_id != dets[j].class_id) continue;
            if (IoU(dets[i].box, dets[j].box) > iou_thres) {
                removed[j] = 1;
            }
        }
    }
    return keep;
}
#endif
// 解析形状由 YOLO_E2E_OUTPUT 决定：见上方开关说明
static std::vector<Detection> PostprocessDetections(
    const float* feat,              // 指向单张图的输出首地址
    int output_pred,                // e2e: max_det(300); one2many: 4 + num_classes
    int anchors,                    // e2e: 字段数(6); one2many: 锚点总数(8400)
    float r, float dw, float dh,    // 反 letterbox 参数
    int orig_w, int orig_h,         // 原图大小
    int num_classes,
    float conf_thres = 0.5f,
    float iou_thres  = 0.5f)
{
#if YOLO_E2E_OUTPUT
    std::vector<Detection> dets;
    dets.reserve(64);
    for (int k = 0; k < output_pred; ++k) {
        const float* row = feat + (size_t)k * anchors;
        float score = row[4];
        if (score < conf_thres) break;  // e2e输出按score降序，可直接提前结束
        int cls = (int)row[5];
        if (cls < 0 || cls >= num_classes) continue;
        float x1 = (row[0] - dw) / r;
        float y1 = (row[1] - dh) / r;
        float x2 = (row[2] - dw) / r;
        float y2 = (row[3] - dh) / r;
        x1 = std::max(0.f, std::min(x1, (float)orig_w - 1.f));
        y1 = std::max(0.f, std::min(y1, (float)orig_h - 1.f));
        x2 = std::max(0.f, std::min(x2, (float)orig_w - 1.f));
        y2 = std::max(0.f, std::min(y2, (float)orig_h - 1.f));
        float ww = x2 - x1;
        float hh = y2 - y1;
        if (ww <= 0.f || hh <= 0.f) continue;
        Detection d;
        d.box = cv::Rect2f(x1, y1, ww, hh);
        d.score = score;
        d.class_id = cls;
        d.track_id = -1;
        dets.push_back(d);
    }
    return dets;  // 图内已完成NMS，无需本地NMS
#else
    std::vector<Detection> dets;
    dets.reserve(512);

    // feat 的内存布局：维度 [output_pred, anchors]
    // 访问方式：feat[i * anchors + j]  (i: 0..output_pred-1, j: 0..anchors-1)
    const float* cx_ptr = feat + 0 * anchors;
    const float* cy_ptr = feat + 1 * anchors;
    const float* w_ptr  = feat + 2 * anchors;
    const float* h_ptr  = feat + 3 * anchors;
    const float* cls_ptr= feat + 4 * anchors;  // 后面紧跟 num_classes * anchors

    for (int j = 0; j < anchors; ++j) {
        // 取类别最大值与 id
        int best_c = -1;
        float best_s = -1.f;
        for (int c = 0; c < num_classes; ++c) {
            float s = cls_ptr[c * anchors + j];
            if (s > best_s) { best_s = s; best_c = c; }
        }
        if (best_s < conf_thres) continue;

        float cx = cx_ptr[j];
        float cy = cy_ptr[j];
        float w  = w_ptr[j];
        float h  = h_ptr[j];

        float x = (cx - w * 0.5f - dw) / r;
        float y = (cy - h * 0.5f - dh) / r;
        float ww = w / r;
        float hh = h / r;

        x  = std::max(0.f, std::min(x,  (float)orig_w  - 1.f));
        y  = std::max(0.f, std::min(y,  (float)orig_h - 1.f));
        ww = std::max(0.f, std::min(ww, (float)orig_w  - x));
        hh = std::max(0.f, std::min(hh, (float)orig_h - y));

        if (ww <= 0.f || hh <= 0.f) continue;

        Detection d;
        d.box = cv::Rect2f(x, y, ww, hh);
        d.score = best_s;
        d.class_id = best_c;
        d.track_id = -1;
        dets.push_back(d);
    }

    // NMS
    std::vector<int> keep = NMS(dets, iou_thres);
    std::vector<Detection> out;
    out.reserve(keep.size());
    for (int idx : keep) out.push_back(dets[idx]);
    return out;
#endif
}
#endif
void YoloDetectionNode::DetectThreadLoop(){
    thread_run_flag_ = true;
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
        std::vector<letterbox_t> res_pre;
        std::vector<ImgPacket*> used_packets;
        TimeMetrics t;
        t.startTimer();
        size_t slot_size = (size_t)input_h_ * input_w_ * channel_;
        for(int i = 0; i < packets.size(); i++){  
            ImgPacket* packet = packets[i];
            int w_align = ALIGN(packet->context->width, 16);
            int dec_image_size = w_align * packet->context->height * 3; // MPPDecoder.cpp;image_ptr_;int dst_w_align = ALIGN(width_, 16); 
            if(!packet->use_ptr){
                log_error("ROCKCHIP detection only support device image ptr");
                delete packet;
                continue;
            }
            memset((char*)input_ptr_ + (size_t)i * slot_size, 114, slot_size);
            letterbox_t letterbox;
            if(LetterBox(packet->device_image_ptr, dec_image_size, w_align, packet->context->width, packet->context->height,
                         (char*)input_ptr_ + (size_t)i * slot_size, (int)slot_size, input_w_, input_h_, letterbox) < 0){
                packet->context->mempool->putAddr(packet->device_image_ptr);
                delete packet;
                continue;
            }
            res_pre.push_back(letterbox);
            used_packets.push_back(packet);
        }
        int pre_time = t.stopTimer();

        if(used_packets.empty()){
            continue;
        }

        t.startTimer();
        if(Inference(batch_size_) < 0){ // 固定batch
            log_error("Inference error");
        }
        int infer_time = t.stopTimer();

        t.startTimer();
        for (int b = 0; b < res_pre.size(); ++b) {
            ImgPacket* packet = used_packets[b];
            letterbox_t letterbox = res_pre[b];
            int orig_h = packet->img.rows;
            int orig_w = packet->img.cols;
            DetectionInfo info;
            int num_classes = (int)(sizeof(class_names_)/sizeof(class_names_[0]));
#ifdef TWO_OUTPUTS
            info.dets = PostprocessDetections(outputs_, letterbox, input_w_, input_h_, orig_w, orig_h, scores_idx_, boxes_idx_, b, num_classes, 0.5/*conf*/);
#else
            int one_output_len = output_pred_ * anchors_;
            float r = letterbox.scale;
            float dw = letterbox.x_pad;
            float dh = letterbox.y_pad;
            float* feat_b = (float *)outputs_[0].buf + b * one_output_len;
            info.dets = PostprocessDetections(feat_b, output_pred_, anchors_, r, dw, dh, orig_w, orig_h, num_classes, /*conf*/0.5f, /*iou*/0.5f);
#endif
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
        rknn_outputs_release(ctx_, outputs_.size(), outputs_.data());
        if(time_for_log.stopTimer() >= 1000) {
            time_for_log.startTimer();
            log_debug("detect_all_time:{} pre_time:{} infer_time:{} after_time:{} list_size:{}", detect_all_time, pre_time, infer_time, after_time, list_size);
        }
    }
    log_debug("DetectThreadLoop finished");
}
#endif // DETECTION_ROCKCHIP