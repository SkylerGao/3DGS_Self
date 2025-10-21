#pragma once
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>

#include "config_cuda.cuh"

namespace cg = cooperative_groups;

__global__ void __launch_bounds__(BLOCK_X * BLOCK_Y) Render_CUDA_FW(
    /////////////// 输入数据 ///////////////
    const uint32_t  img_h,
    const uint32_t  img_w,
    const float*    in_gs_pxy,
    const float*    in_gs_cic,
    const float*    in_gs_rgb,
    const float*    in_gs_opa,
    const float*    in_gs_dep,
    const float*    in_bg_rgb,
    const uint32_t* in_px_rng,
    const uint32_t* in_gs_val,
    /////////////// 输出数据 ///////////////
    float*    ot_px_aca,
    float*    ot_px_rgb,
    float*    ot_px_dep, 
    float*    ot_px_opa,
    uint32_t* ot_px_ctb,
    uint32_t* ot_px_nub
);


// __global__ void __launch_bounds__(BLOCK_X * BLOCK_Y) Render_CUDA_BW(
//      /////////////// 输入数据 ///////////////
//     // imgState
//     const uint2* __restrict__ ranges,
//     // geomState
//     const float2* __restrict__ in_points_xy,    // 输入的高斯坐标点
//     const float3* __restrict__ in_cov2D_inv,    // 输入的2D协方差逆
//     const float* __restrict__ in_rgb,           // 输入的高斯颜色
//     const float* __restrict__ in_opacity,       // 输入的高斯不透明度
//     const float* __restrict__ in_final_T,       // 输入的像素最终透过率
//     const uint32_t* __restrict__ in_n_contrib,  // 输入的像素贡献高斯点数量
//     // binningState
//     const uint32_t* __restrict__ gaussian_values, // 高斯点索引
//     // 常规输入
//     const float* __restrict__ bg_color,            
//     const int img_h,
//     const int img_w,
//     // 损失函数反传输入
//     const float* __restrict__ dL_dI,           // 输出的像素损失梯度
    
//     /////////////// 输出数据 ///////////////
//     float2* __restrict__ dL_dxy,              // 输出的像素对每个高斯2D均值位置
//     float3* __restrict__ dL_dcov2D_inv,       // 输出的像素对每个高斯2D协方差逆
//     float* __restrict__ dL_dopacity,          // 输出的像素不透明度损失梯
//     float* __restrict__ dL_drgb              // 输出的像素颜色损失梯度       
// );