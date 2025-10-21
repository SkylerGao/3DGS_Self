#pragma once
#include <stdio.h>

#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>

namespace cg = cooperative_groups;

// 计算输入数据n的下一个最高有效位，注意，这不是核函数，这是个CPU函数
uint32_t get_higher_msb(uint32_t n);

// 对每个高斯点影响的tile进行标记，每个影响到的tile会对应一个id和一个深度数值；
__global__ void Record_Tile_Regions_for_Gaussian_CUDA(
    /////////////// 输入数据 ///////////////
    const uint32_t  numb_gs,         // 高斯点的数量
    const uint32_t  img_h,           // 图像的长
    const uint32_t  img_w,           // 图像的宽
    const uint32_t* in_gs_rad,       // 每个高斯点的影响半径
    const uint32_t* in_gs_off,       // 每个高斯点触碰到tile数量的累加记录
    const float*    in_gs_pxy,       // 高斯点对应2D图像平面的位置
    const float*    in_gs_dep,       // 每个高斯点的深度
    /////////////// 输出数据 ///////////////
    uint64_t*    gs_key_usort,    // 输出：key（tile ID + depth）该容器的大小是所有高斯点影响tile个数的总和, 长度为offsets[-1];
    uint32_t*    gs_val_usort     // 输出：value（高斯点索引）该容器的大小是所有高斯点影响tile个数的总和, 长度为offsets[-1];
);

// 对高斯点涉及的tiles进行排序
void Sort_Tiles_for_Gaussian_CUDA(
    /////////////// 输入数据 ///////////////
    const uint32_t img_h,
    const uint32_t img_w,
    uint32_t gs_atl_numb,
    void*  sr_spc,
    size_t sr_size,
    uint64_t* gs_key_usort,
    uint32_t* gs_val_usort,
    /////////////// 输出数据 ///////////////
    uint64_t* gs_key,
    uint32_t* gs_val
);

// 计算哪些高斯点会影响tile的渲染，生成这些点的索引，存在ranges里
__global__ void Identify_Points_Idx_for_Tile_Render_CUDA(
    int gs_atl_numb, 
    uint64_t* gs_key, 
    uint32_t* px_rng
);