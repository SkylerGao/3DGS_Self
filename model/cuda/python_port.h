#pragma once
#include <stdio.h>
#include <iostream>

// 初始化几何空间的缓存容器
void init_geo_memory_CUDA(uint32_t numb_gs);

// 初始化图像空间的缓存容器
torch::Tensor init_bin_memory_CUDA(uint32_t numb_gs);

// 初始化图像空间的缓存容器
void init_img_memory_CUDA(uint32_t img_h, uint32_t img_w);

// 处理几何初始化数据，为后面的排序容器初始化做准备
void process_geo_memory_CUDA(
    const uint32_t img_h,               // 训练图像高度（像素），int 类型
    const uint32_t img_w,               // 训练图像宽度（像素），int 类型
    const float fovx,                   // 水平视场角，float 类型
    const float fovy,                   // 垂直视场角，float 类型
    const torch::Tensor& in_gs_xyz,     // 高斯球3D中心坐标点（世界坐标系），尺寸为 [N, 3]
    const torch::Tensor& in_gs_scl,     // 高斯分布在3D空间中的缩放因子（各向异性），尺寸为 [N, 3]
    const torch::Tensor& in_gs_rot,     // 表示旋转的四元数（单位四元数），尺寸为 [N, 4]
    const torch::Tensor& in_gs_shs,     // 表示3D高斯在当前外参矩阵视角下的球谐函数参数，尺寸为 [N, 3, 16]
    const torch::Tensor& in_gs_ops,     // 每个高斯球的透明度
    const torch::Tensor& in_cm_w2c,     // 相机视图矩阵（世界 → 相机坐标变换），尺寸为 [4, 4]，w2c矩阵
    const torch::Tensor& in_cm_prj      // 投影矩阵（相机 → 裁剪空间变换），尺寸为 [4, 4]，# projection_matrix
);

// 为所有高斯点对应的tiles生成键值，这个键值用来做后面的排序
void generate_sort_keys_for_tiles_CUDA(
    const uint32_t numb_gs, 
    const uint32_t img_h, 
    const uint32_t img_w
);

    // 为所有的tiles排序，相同ID的tiles排列在一起，相同ID内部的tiles按深度从小到大排序
void sort_tiles_for_render_gs_CUDA(
    const uint32_t img_h, 
    const uint32_t img_w
);

// 对排序后的tiles进行整理，梳理出tiles个索引信息，每个索引信息里面表示
// 当前tiles对应的空间高斯点是哪些
std::tuple<torch::Tensor, torch::Tensor> generate_gs_idx_for_render_CUDA(
    const uint32_t numb_gs, 
    const uint32_t img_h, 
    const uint32_t img_w
);

// 将球谐函数参数转换为RGB数据
void trans_rgb_from_shs_CUDA(
    const torch::Tensor& in_gs_xyz,
    const torch::Tensor& in_cm_ori,
    const torch::Tensor& in_gs_shs,
    const uint32_t in_gs_deg
);

// 渲染图片
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> render_images_FW_CUDA(
    const uint32_t numb_points, 
    const torch::Tensor& in_bg_color, 
    const uint32_t img_h, 
    const uint32_t img_w
);

// void test_func();