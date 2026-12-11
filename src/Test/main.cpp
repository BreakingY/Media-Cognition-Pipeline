#include "MediaWrapper.h"
#include "log_helpers.h"
#include <iostream>
#include <vector>
#include <string>
#include <chrono>
#include <thread>

static std::string StreamOutName(const char *output, int idx)
{
    std::string out(output);
    auto slash = out.find_last_of('/');
    auto dot = out.find_last_of('.');
    if (dot != std::string::npos && (slash == std::string::npos || dot > slash)) {
        return out.substr(0, dot) + "_" + std::to_string(idx) + out.substr(dot);
    }
    return out + "_" + std::to_string(idx);
}

int main(int argc, char **argv)
{
    MCPSetLogLevel(spdlog::level::debug);
    MediaWrapper::LogBuildConfig();
    int streams = 1;
#if defined(DETECTION_NVIDIA) || defined(DETECTION_ASCEND) || defined(DETECTION_HYGON) || defined(DETECTION_ROCKCHIP)
    if (argc < 4) {
        log_info("only support H264/H265 AAC");
        log_info("./bin input ouput model_path [streams]");
        return -1;
    }
    if (argc >= 5) {
        streams = atoi(argv[4]);
    }
#else
    if (argc < 3) {
        log_info("only support H264/H265 AAC");
        log_info("./bin input ouput [streams]");
        return -1;
    }
    if (argc >= 4) {
        streams = atoi(argv[3]);
    }
#endif
    if (streams < 1) {
        streams = 1;
    }
    av_log_set_level(AV_LOG_FATAL);
#if defined(USE_DVPP_MPI) || defined(DETECTION_ASCEND)
    aclInit(NULL);
#endif
    std::vector<std::string> outputs(streams);
    std::vector<MediaWrapper *> workers;
    auto time_begin = std::chrono::steady_clock::now();
    for (int i = 0; i < streams; i++) {
        outputs[i] = streams == 1 ? std::string(argv[2]) : StreamOutName(argv[2], i);
#if defined(DETECTION_NVIDIA) || defined(DETECTION_ASCEND) || defined(DETECTION_HYGON) || defined(DETECTION_ROCKCHIP)
        workers.push_back(new MediaWrapper(argv[1], outputs[i].c_str(), argv[3]));
#else
        workers.push_back(new MediaWrapper(argv[1], outputs[i].c_str()));
#endif
    }
    bool over = false;
    while (!over) {
        over = true;
        for (auto *worker : workers) {
            over = over && worker->OverHandle();
        }
        if (!over) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
    }
    for (auto *worker : workers) {
        delete worker;
    }
    auto time_end = std::chrono::steady_clock::now();
    log_info("{} streams over, total time:{}ms", streams,
             std::chrono::duration_cast<std::chrono::milliseconds>(time_end - time_begin).count());
#if defined(USE_DVPP_MPI) || defined(DETECTION_ASCEND)
    hi_mpi_sys_exit();
    aclFinalize();
#endif
    log_info("over");
    return 0;
}
