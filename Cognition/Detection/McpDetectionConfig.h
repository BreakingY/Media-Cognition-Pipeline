#ifndef MCP_DETECTION_CONFIG_H
#define MCP_DETECTION_CONFIG_H

#if defined(DETECTION_NVIDIA) || defined(DETECTION_ASCEND) || defined(DETECTION_HYGON) || defined(DETECTION_ROCKCHIP)
#define MCP_DETECTION 1
#endif

#ifdef MCP_DETECTION
#include <cstddef>
#if defined(DETECTION_NVIDIA) || defined(DETECTION_HYGON)
#include <cuda_runtime.h>
#endif
#if defined(DETECTION_ASCEND)
#include <acl.h>
#include <acl_rt.h>
#include <hi_dvpp.h>
#include <ops/acl_dvpp.h>
#endif
#if defined(DETECTION_ROCKCHIP)
#include <rknn_api.h>
#include <im2d.hpp>
#include <rga.h>
#endif
#endif // MCP_DETECTION

#endif // MCP_DETECTION_CONFIG_H
