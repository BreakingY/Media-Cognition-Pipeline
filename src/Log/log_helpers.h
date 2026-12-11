#ifndef LOG_HELPERS_H
#define LOG_HELPERS_H
#include <spdlog/spdlog.h>

#define log_trace(...) spdlog::log(spdlog::source_loc(__FILE__, __LINE__, __FUNCTION__), spdlog::level::trace, __VA_ARGS__)
#define log_debug(...) spdlog::log(spdlog::source_loc(__FILE__, __LINE__, __FUNCTION__), spdlog::level::debug, __VA_ARGS__)
#define log_info(...) spdlog::log(spdlog::source_loc(__FILE__, __LINE__, __FUNCTION__), spdlog::level::info, __VA_ARGS__)
#define log_warn(...) spdlog::log(spdlog::source_loc(__FILE__, __LINE__, __FUNCTION__), spdlog::level::warn, __VA_ARGS__)
#define log_error(...) spdlog::log(spdlog::source_loc(__FILE__, __LINE__, __FUNCTION__), spdlog::level::err, __VA_ARGS__)
#define log_critical(...) spdlog::log(spdlog::source_loc(__FILE__, __LINE__, __FUNCTION__), spdlog::level::critical, __VA_ARGS__)

// spdlog是header-only的，全局logger状态(registry)每个.so各有一份且互不可见(pybind模块为hidden visibility)。
// 在mcp_module.so里直接调spdlog::set_level改不到libmcp.so的logger，必须调用定义在libmcp.so内部的这个函数(实现见log_helpers.cpp)。
void MCPSetLogLevel(spdlog::level::level_enum level);

#endif // LOG_HELPERS_H