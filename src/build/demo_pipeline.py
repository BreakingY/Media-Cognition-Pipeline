# -*-coding:utf-8 -*-
# pipeline模式示例：C++侧完成 解码->yolo检测+跟踪->画框->编码->输出，Python只做生命周期管理
import mcp_module
import time
import sys

if __name__ == "__main__":
    if len(sys.argv) != 4:
        print(f"usage: python {sys.argv[0]} <input> <output> <model_path>")
        sys.exit(-1)
    input_path = sys.argv[1]
    output_path = sys.argv[2]
    model_path = sys.argv[3]

    mcp_module.initialization()

    obj = mcp_module.createMcpObject(input_path, output_path, 0, model_path)
    while mcp_module.overHandle(obj) is False:
        time.sleep(1)
    mcp_module.destoryMcpObject(obj)

    mcp_module.cleanUp()
