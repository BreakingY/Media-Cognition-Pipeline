#define PY_ARRAY_UNIQUE_SYMBOL pbcvt_ARRAY_API
#include <optional>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <opencv2/opencv.hpp>
#include "MediaWrapper.h"
namespace py = pybind11;
static void cleanup_logger(){
	return;
}
void initialization(){
    av_log_set_level(AV_LOG_FATAL);
#if defined(USE_DVPP_MPI) || defined(DETECTION_ASCEND)
    aclInit(NULL);
#endif
    MCPSetLogLevel(spdlog::level::debug);
    MediaWrapper::LogBuildConfig();
    return;
}
void cleanUp(){
#if defined(USE_DVPP_MPI) || defined(DETECTION_ASCEND)
    hi_mpi_sys_exit();
    aclFinalize();
#endif
    cleanup_logger();
}

void* createMcpObject(const std::string &rtsp, const std::optional<std::string> &rtmp, int device_id, const std::optional<std::string> &model){
    MediaWrapper *wrapper = new MediaWrapper(rtsp.c_str(), rtmp.has_value() ? rtmp->c_str() : nullptr, model.has_value() ? model->c_str() : nullptr, device_id);
    return (void *)wrapper;
}

void destoryMcpObject(void* obj){
    if(obj){
       MediaWrapper *wrapper = (MediaWrapper *)obj;
       delete wrapper;
    }
    return;
}

bool overHandle(void* obj){
    if(obj){
       MediaWrapper *wrapper = (MediaWrapper *)obj;
       return wrapper->OverHandle();
    }
    return false;
}

void registerImgcallback(void* obj, FrameCallbackFuncVideo video_cb, FrameCallbackFuncAudio audio_cb) {
    if(obj){
       MediaWrapper *wrapper = (MediaWrapper *)obj;
       wrapper->InitImgPycallback(video_cb, audio_cb);
    }
}
#ifdef MCP_DETECTION
void registerDetcallback(void* obj, FrameCallbackFuncDet det_cb, FrameCallbackFuncAudio audio_cb) {
    if(obj){
       MediaWrapper *wrapper = (MediaWrapper *)obj;
       wrapper->InitDetPycallback(det_cb, audio_cb);
    }
}
#endif
void addVideoFrame(void* obj, py::array_t<uint8_t> arr){
    if(obj){
       MediaWrapper *wrapper = (MediaWrapper *)obj;
       py::buffer_info buf = arr.request();
       cv::Mat frame(buf.shape[0], buf.shape[1], CV_8UC(buf.shape[2]), buf.ptr);
       wrapper->PyAddVideoFrame(std::move(frame.clone()));
    }
}
/**
 * arr:packed模式pcm数据
 * data_len:单通道当本个数
 * spb:每个样本占用的字节数
 * channels:通道数
 */
void addAudioFrame(void* obj, py::array_t<uint8_t> arr, int data_len, int spb, int channels){
    if(obj){
        MediaWrapper *wrapper = (MediaWrapper *)obj;
        py::buffer_info buf = arr.request();
        uint8_t* pcm = static_cast<uint8_t*>(buf.ptr);
        wrapper->PyAddAudioFrame(pcm, data_len, spb, channels);
    }
}
PYBIND11_MODULE(mcp_module, m) {
    m.doc() = "mcp_module";
    m.def("initialization", &initialization);
    m.def("cleanUp", &cleanUp);

	m.def("createMcpObject", &createMcpObject, py::arg("input"), py::arg("output") = py::none(), py::arg("device_id") = 0, py::arg("model") = py::none());
    m.def("destoryMcpObject", &destoryMcpObject);
    m.def("overHandle", &overHandle);

    m.def("registerImgcallback", &registerImgcallback);
#ifdef MCP_DETECTION
    m.def("registerDetcallback", &registerDetcallback);
#endif
    m.def("addVideoFrame", &addVideoFrame);
    m.def("addAudioFrame", &addAudioFrame);
}

