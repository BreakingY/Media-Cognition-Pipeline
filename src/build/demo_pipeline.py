# -*-coding:utf-8 -*-
# 推理回调模式示例：C++侧完成 解码->检测+跟踪，把解码帧、检测目标与帧时间戳回调给Python；不传输出时只回调，有输出则C++侧画框后编码写入输出文件或实时流
import mcp_module
import time
import sys

def on_det(img, dets, timestamp):
    # img: 解码帧(H, W, 3)
    # dets: [(track_id, class_id, class_name, score, x1, y1, x2, y2), ...]
    # timestamp: 帧时间戳ms，解码前原始数据时间戳，unix时间戳，可换算年月日
    print(f"frame shape {img.shape} timestamp {timestamp}ms, {len(dets)} objects:")
    for det in dets:
        print(f"  id:{det[0]} {det[2]}({det[1]}) score:{det[3]:.2f} box:({det[4]:.0f},{det[5]:.0f},{det[6]:.0f},{det[7]:.0f})")

if __name__ == "__main__":
    if len(sys.argv) == 3:
        input_path = sys.argv[1]
        output_path = None
        model_path = sys.argv[2]
    elif len(sys.argv) == 4:
        input_path = sys.argv[1]
        output_path = sys.argv[2]
        model_path = sys.argv[3]
    else:
        print(f"usage: python {sys.argv[0]} <input> <model_path> | python {sys.argv[0]} <input> <output> <model_path>")
        sys.exit(-1)

    mcp_module.initialization()

    obj = mcp_module.createMcpObject(input_path, output_path, 0, model_path)
    mcp_module.registerDetcallback(obj, on_det, None)
    while mcp_module.overHandle(obj) is False:
        time.sleep(1)
    mcp_module.destoryMcpObject(obj)

    mcp_module.cleanUp()
