#pragma once
#include <stdio.h>
#include <cstdint>

#define GLM_FORCE_CUDA
#include <glm/glm.hpp>

// 球谐函数参数系数
__device__ const float SH_C0 = 0.28209479177387814f;
__device__ const float SH_C1 = 0.4886025119029199f;
__device__ const float SH_C2[] = {
    1.0925484305920792f,
    -1.0925484305920792f,
    0.31539156525252005f,
    -1.0925484305920792f,
    0.5462742152960396f
};

__device__ const float SH_C3[] = {
    -0.5900435899266435f,
    2.890611442640554f,
    -0.4570457994644658f,
    0.3731763325901154f,
    -0.4570457994644658f,
    1.445305721320277f,
    -0.5900435899266435f
};

// 将球谐函数参数转换成RGB信息
__global__ void Trans_RGB_from_SHs(
    /////////////// 输入数据 ///////////////
    uint32_t numb_gs,
    uint32_t in_deg, 
    const float* in_gs_xyz, 
    const float* in_cm_ori, 
    const float* in_gs_shs,
    /////////////// 输出数据 ///////////////
    bool*  ot_gs_clp,
    float* ot_gs_rgb
);