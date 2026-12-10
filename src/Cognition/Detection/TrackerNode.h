#include "McpDetectionConfig.h"
#ifdef MCP_DETECTION
#ifndef TRACKER_NODE_H
#define TRACKER_NODE_H
#include <iostream>
#include <vector>
#include <list>
#include <string>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <memory>
#include "DataChannel.h"
#include "DetectionInfo.h"
#include "log_helpers.h"
#include "ByteTrack/BYTETracker.h"
#include "OCsort.h"

// 跟踪算法选择(换算法只改这里；新增算法在此扩展枚举并补一条 if constexpr 分支)
enum TrackerAlgo { TRACKER_ALGO_BYTE = 0, TRACKER_ALGO_OCSORT = 1 };
static constexpr TrackerAlgo TRACKER_TYPE = TRACKER_ALGO_OCSORT;

class TrackerNode{
public:
    TrackerNode(int fps);
    ~TrackerNode();
    void SetDataNode(int64_t stream_id, std::shared_ptr<RelayNode> relayer_in = nullptr, std::shared_ptr<RelayNode> relayer_out = nullptr, std::shared_ptr<DistributorNode> distributor = nullptr);
    void TrackThreadLoop();
    void TrackUpdate(ImgPacket *packet);
private:
    // 各算法一个实现，新增跟踪算法时扩展枚举、补一个 TrackUpdate_<算法名> 并在 TrackUpdate 中分发
    void TrackUpdate_BYTETracker(std::vector<Detection> &dets);
    void TrackUpdate_OC_SORT(std::vector<Detection> &dets);
    std::unique_ptr<byte_track::BYTETracker> byte_tracker_;
    std::unique_ptr<ocsort::OCSort> oc_sort_tracker_;
    std::thread worker_;
    bool abort_ = false;
    bool thread_run_flag_ = false;
    // input
    int64_t stream_id_;
    std::shared_ptr<RelayNode> relayer_in_ = nullptr;
    // output
    std::shared_ptr<RelayNode> relayer_out_ = nullptr;
    std::shared_ptr<DistributorNode> distributor_ = nullptr;
};

#endif // TRACKER_NODE_H
#endif // MCP_DETECTION