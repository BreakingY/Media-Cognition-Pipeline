#ifndef YOLO_POSTPROCESS_HPP
#define YOLO_POSTPROCESS_HPP

#ifdef MCP_DETECTION

#include <vector>
#include <algorithm>
#include <opencv2/core.hpp>
#include "DetectionInfo.h"

// 后处理解析格式开关(换模型只改这里，所有平台统一生效)：
// 1 = YOLO26端到端(NMS-free)模型：输出[batch,300,6]每行(x1,y1,x2,y2,score,class)，图内已NMS
// 0 = YOLO11/one-to-many模型：输出[batch,4+nc,8400]每列(cx,cy,w,h+nc个分数)，需本地解码+NMS
#define YOLO_E2E_OUTPUT 1

#if !YOLO_E2E_OUTPUT
inline float IoU(const cv::Rect2f& a, const cv::Rect2f& b) {
    float inter = (a & b).area();
    float uni = a.area() + b.area() - inter;
    return uni <= 0.f ? 0.f : inter / uni;
}

inline std::vector<int> NMS(const std::vector<Detection>& dets, float iou_thres) {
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
inline std::vector<Detection> PostprocessDetections(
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

#endif // MCP_DETECTION

#endif // YOLO_POSTPROCESS_HPP
