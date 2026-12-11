# -*-coding:utf-8 -*-
# 媒体库模式示例：C++负责采集/编解码/输出，Python负责算法(回调收帧、addVideoFrame/addAudioFrame送回)
# 仅适用于未开DETECTION_*的pybind编译包
import mcp_module
import time
import sys
import cv2
import numpy as np
obj = None
def on_image(img):
    h, w, c = img.shape

    cv2.rectangle(img, (0, 0), (50, 50), (0, 0, 255), 2)

    mcp_module.addVideoFrame(obj, img)
def on_pcm(pcm, data_len, spb, channels):
    '''
    pcm:packed模式pcm数据
    data_len: 每通道sample数量
    spb: 每个sample字节数
    channels: 通道数量
    '''
    mcp_module.addAudioFrame(obj, pcm, data_len, spb, channels)

if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        print(f"usage: python {sys.argv[0]} <input> | python {sys.argv[0]} <input> <output>")
        sys.exit(-1)
    input_path = sys.argv[1]
    output_path = sys.argv[2] if len(sys.argv) == 3 else None

    mcp_module.initialization()

    obj = mcp_module.createMcpObject(input_path, output_path, 0)
    mcp_module.registerImgcallback(obj, on_image, on_pcm)
    while mcp_module.overHandle(obj) is False:
        time.sleep(1)
    mcp_module.destoryMcpObject(obj)

    mcp_module.cleanUp()