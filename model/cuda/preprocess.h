#pragma once
#include <stdio.h>
#include <cstdint>

#define GLM_FORCE_CUDA
#include <glm/glm.hpp>

#include "config_cuda.cuh"

// 预处理每个高斯球的数据
__global__ void Preprocess_GEO_GS_CUDA(
    /////////////// 输入数据 (前缀是in) ///////////////
    const uint32_t numb_gs,         // 点云数量
    const uint32_t img_h,           // 图像的高
    const uint32_t img_w,           // 图像的宽
    const float  fovx,              // 相机视场角 X
    const float  fovy,              // 相机视场角 Y
    const float* in_gs_xyz,         // 每个高斯球的中心点坐标
    const float* in_gs_scl,         // 高斯球的尺度
    const float* in_gs_rot,         // 高斯球的旋转四元数
    const float* in_gs_shs,         // 高斯球的球谐函数
    const float* in_gs_opa,         // 高斯球的透明度
    const float* in_cm_w2c,         // 相机的w2c矩阵
    const float* in_cm_prj,         // 相机的透视投影矩阵

    /////////////// 输出数据 (前缀是ot) ///////////////
    uint32_t* ot_gs_rad,            // 当前高斯投影回图像平面
    uint32_t* ot_tl_nub,            // 影响的tiles区域有几个
    float* ot_gs_xyz,               // 高斯球经过投影之后的位置
    float* ot_gs_cov,               // 高斯球的协方差
    float* ot_gs_dep,               // 高斯点距离相机中心的深度
    float* ot_gs_opa,               // 高斯球的透明度
    float* ot_gs_pxy,               // 高斯球投影到图像的像素位置
    float* ot_gs_cic                // 高斯球2D协方差矩阵的逆矩阵
);

// 设备函数，根据高斯的影响半径确定当前这个高斯2D投影在哪几个BLOCK阵列范围内, 类似于yolo中的锚点
// 内联函数，执行时复制到指定位置；
__forceinline__ __device__ void get_rect(const float2 p, int max_radius, uint2& rect_min, uint2& rect_max, dim3 grid)
{
    rect_min = {
        min(grid.x, max((int) 0, (int)((p.x - max_radius) / BLOCK_X))),
        min(grid.y, max((int) 0, (int)((p.y - max_radius) / BLOCK_Y)))
    };
    // 注意这个过程是向上取整的，一定会取到一个大于当前占据block的数字；
    // 也就是说，如果当前占据的tile仅有一个，上面的min.x=0，max.x=1，一定会大一个边界
    rect_max = {
        min(grid.x, max((int) 0, (int)((p.x + max_radius + BLOCK_X - 1) / BLOCK_X))),
        min(grid.y, max((int) 0, (int)((p.y + max_radius + BLOCK_Y - 1 ) / BLOCK_Y)))        
    };
};
