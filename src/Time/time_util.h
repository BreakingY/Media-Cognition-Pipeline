#ifndef TIME_UTIL_H
#define TIME_UTIL_H
#include <chrono>
#include <cstdint>
// unix时间戳毫秒("现在是几点")：帧绝对时间戳、及与之同基准的时延日志
static inline int64_t GetCurrentTimeMs()
{
    auto now = std::chrono::system_clock::now();
    auto time_ms = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count();
    return time_ms;
}
// 单调钟毫秒("过了多久")：输出流dts/pts基准、回放节奏、耗时/帧率统计，不受校时影响
static inline int64_t GetSteadyTimeMs()
{
    auto now = std::chrono::steady_clock::now();
    auto time_ms = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count();
    return time_ms;
}
#endif // TIME_UTIL_H
