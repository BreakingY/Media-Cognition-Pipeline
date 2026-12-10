#include "McpDetectionConfig.h"
#ifdef MCP_DETECTION
#include "TrackerNode.h"
#include <tuple>
TrackerNode::TrackerNode(int fps){
    if constexpr (TRACKER_TYPE == TRACKER_ALGO_OCSORT) {
        oc_sort_tracker_ = std::make_unique<ocsort::OCSort>(0.5f, fps * 2, 3, 0.3f, 3, "iou", 0.2f, false);
    } else {
        byte_tracker_ = std::make_unique<byte_track::BYTETracker>(fps, fps * 2);
    }
}
TrackerNode::~TrackerNode(){
    abort_ = true;
    if(thread_run_flag_)
        worker_.join();
    log_debug("~TrackerNode");
}
void TrackerNode::SetDataNode(int64_t stream_id, std::shared_ptr<RelayNode> relayer_in, std::shared_ptr<RelayNode> relayer_out, std::shared_ptr<DistributorNode> distributor){
    stream_id_ = stream_id;
    relayer_in_ = relayer_in; 
    relayer_out_ = relayer_out; 
    distributor_ = distributor;
    worker_ = std::thread(&TrackerNode::TrackThreadLoop, this);
}
static float IoU(const cv::Rect2f& a, const cv::Rect2f& b) {
    float inter = (a & b).area();
    float uni = a.area() + b.area() - inter;
    return uni <= 0.f ? 0.f : inter / uni;
}
void TrackerNode::TrackUpdate_BYTETracker(std::vector<Detection> &dets){
    std::vector<byte_track::Object> objects;
    for (auto& d : dets) {
        d.track_id = 0;
        byte_track::Object object(byte_track::Rect(d.box.x, d.box.y, d.box.width, d.box.height), d.class_id, d.score);
        objects.push_back(object);
    }
    const std::vector<byte_track::BYTETracker::STrackPtr> outputs = byte_tracker_->update(objects);
    std::vector<int> allocate_idx;
    for(int k = 0; k < outputs.size(); k++){
        const auto &outputs_per_frame = outputs[k];
        const byte_track::Rect<float> &rect = outputs_per_frame->getRect();
        const size_t &track_id = outputs_per_frame->getTrackId();
        float max_iou = 0.0f;
        int best_match_idx = -1;
        for (size_t i = 0; i < dets.size(); ++i) {
            if(dets[i].track_id != 0) 
                continue;
            cv::Rect2f rect_original = dets[i].box;
            float iou = IoU(rect_original, cv::Rect2f(rect.x(), rect.y(), rect.width(), rect.height()));
            if(iou > max_iou && iou > 0.3f){
                max_iou = iou;
                best_match_idx = i;
            }
        }
        if((best_match_idx != -1) && (std::find(allocate_idx.begin(), allocate_idx.end(), k) == allocate_idx.end())){
            allocate_idx.push_back(k);
            dets[best_match_idx].track_id = track_id;
        }
    }
}
void TrackerNode::TrackUpdate_OC_SORT(std::vector<Detection> &dets){
    Eigen::MatrixXf objects((int)dets.size(), 6); // 每行[x1,y1,x2,y2,score,class]，空帧传0行矩阵使轨迹正常老化
    std::map<std::tuple<float, float, float, float>, size_t> bbox_map; // 轨迹输出的框坐标即本帧检测框原值(OC-SORT回传不做平滑)，用坐标精确回查id
    auto make_bbox_key = [](const cv::Rect2f &r){ return std::make_tuple(r.x, r.y, r.x + r.width, r.y + r.height); };
    for (size_t i = 0; i < dets.size(); ++i) {
        dets[i].track_id = 0;
        objects.row((int)i) << dets[i].box.x, dets[i].box.y, dets[i].box.x + dets[i].box.width, dets[i].box.y + dets[i].box.height,
                              dets[i].score, (float)dets[i].class_id;
        bbox_map.emplace(make_bbox_key(dets[i].box), i); // emplace重复key不覆盖，先到先得
    }
    const std::vector<Eigen::RowVectorXf> outputs = oc_sort_tracker_->update(objects); // 每行[x1,y1,x2,y2,id,class,score]
    for (size_t k = 0; k < outputs.size(); k++) {
        const auto &outputs_per_frame = outputs[k];
        auto it = bbox_map.find(std::make_tuple(outputs_per_frame(0), outputs_per_frame(1), outputs_per_frame(2), outputs_per_frame(3)));
        if (it != bbox_map.end()) {
            dets[it->second].track_id = (size_t)outputs_per_frame(4);
        }
    }
}
void TrackerNode::TrackUpdate(ImgPacket *packet){
    DetectionInfo info = packet->info;
    std::vector<Detection> &dets = info.dets;
    if constexpr (TRACKER_TYPE == TRACKER_ALGO_OCSORT) {
        TrackUpdate_OC_SORT(dets);
    } else {
        TrackUpdate_BYTETracker(dets);
    }
    packet->info = info;
}
void TrackerNode::TrackThreadLoop(){
    thread_run_flag_ = true;
    while (!abort_) {
        if(!relayer_in_){
            log_error("No data source available");
            return;
        }
        ImgPacket *packet = relayer_in_->Get(stream_id_);
        if(packet == nullptr){
            continue;
        }
        TrackUpdate(packet);
        if(relayer_out_){
            relayer_out_->Push(packet);
        }
        if(distributor_){
            distributor_->Push(packet);
        }

    }
}
#endif // MCP_DETECTION