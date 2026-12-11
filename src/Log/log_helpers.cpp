#include "log_helpers.h"
void MCPSetLogLevel(spdlog::level::level_enum level)
{
    spdlog::set_level(level);
    return;
}
