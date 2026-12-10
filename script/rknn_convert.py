import sys
from rknn.api import RKNN

DATASET_PATH = './coco_subset_20.txt'
DEFAULT_RKNN_PATH = './yolo26s.rknn'
DEFAULT_QUANT = True

# YOLO26 truncated output nodes (Sigmoid for detection scores, Mul_2 for bounding boxes)
YOLO26_OUTPUTS = ['/model.23/Sigmoid_output_0', '/model.23/Mul_2_output_0']
# 支持的动态输入形状（ONNX 输入为 NCHW）
# DYNAMIC_INPUT = [
#     [[1, 3, 640, 640]],
#     [[2, 3, 640, 640]],
#     [[3, 3, 640, 640]],
#     [[4, 3, 640, 640]],
# ]
def parse_arg():
    if len(sys.argv) < 3:
        print("Usage: python3 {} onnx_model_path [platform] [dtype(optional)] [output_rknn_path(optional)] [rknn_batch_size(optional)]".format(sys.argv[0]));
        print("       platform choose from [rk3562, rk3566, rk3568, rk3576, rk3588, rv1103, rv1106, rv1126B]")
        print("       dtype choose from [i8, fp] for [rk3562, rk3566, rk3568, rk3576, rk3588, rv1126b]")
        print("       dtype choose from [u8, fp] for [rv1109, rv1126, rk1808]")
        print("       dtype choose from [i8] for [rv1103, rv1106]")
        exit(1)

    model_path = sys.argv[1]
    platform = sys.argv[2]

    do_quant = DEFAULT_QUANT
    if len(sys.argv) > 3:
        model_type = sys.argv[3]
        if model_type not in ['i8', 'fp']:
            print("ERROR: Invalid model type: {}".format(model_type))
            exit(1)
        elif model_type == 'i8':
            do_quant = True
        else:
            do_quant = False

    if len(sys.argv) > 4:
        output_path = sys.argv[4]
    else:
        output_path = DEFAULT_RKNN_PATH

    rknn_batch_size = None
    if len(sys.argv) > 5:
        try:
            rknn_batch_size = int(sys.argv[5])
        except ValueError:
            print("ERROR: Invalid rknn_batch_size: {}".format(sys.argv[5]))
            exit(1)

    return model_path, platform, do_quant, output_path, rknn_batch_size

if __name__ == '__main__':
    model_path, platform, do_quant, output_path, rknn_batch_size = parse_arg()

    # Create RKNN object
    rknn = RKNN(verbose=False)

    # Pre-process config
    print('--> Config model')
    # rknn.config(mean_values=[[0, 0, 0]], std_values=[
    #                 [255, 255, 255]], target_platform=platform, dynamic_input=DYNAMIC_INPUT)
    rknn.config(mean_values=[[0, 0, 0]], std_values=[
                        [255, 255, 255]], target_platform=platform)
    print('done')

    # Load model with truncated outputs (YOLO26 specific)
    print('--> Loading model')
    # print('    Truncating outputs to:', YOLO26_OUTPUTS)
    ret = rknn.load_onnx(model=model_path, outputs=YOLO26_OUTPUTS) # 截断为2个输出
    # ret = rknn.load_onnx(model=model_path) # 原始输出
    if ret != 0:
        print('Load model failed!')
        exit(ret)
    print('done')

    # Build model
    print('--> Building model')
    ret = rknn.build(do_quantization=do_quant, dataset=DATASET_PATH, rknn_batch_size=rknn_batch_size)
    if ret != 0:
        print('Build model failed!')
        exit(ret)
    print('done')

    # Export rknn model
    print('--> Export rknn model')
    ret = rknn.export_rknn(output_path)
    if ret != 0:
        print('Export rknn model failed!')
        exit(ret)
    print('done')

    # Release
    rknn.release()

