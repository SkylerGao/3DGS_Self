#pragma once
#include <torch/torch.h>
#include <cstdint>

// 定义几何信息结构体, 存储3D-GS待优化的几何信息
struct GeoState
{
    // 排序用到的显存空间大小
    size_t sm_size;         // 计算累计和操作需要的空间数量 (后续为了获得 gs_off)
    torch::Tensor sm_spc;   // 计算累计和操作需要的缓存空间 (后续为了获得 gs_off)
    // 计算数据
    torch::Tensor gs_dep;   // 当前高斯点中心距离图像平面的深度
    torch::Tensor gs_rad;   // 3D 高斯投影回 2D 平面影响的最大半径
    torch::Tensor gs_cov;   // 3D 高斯的 3D 空间协方差
    torch::Tensor gs_cic;   // 2D 协方差逆矩阵
    torch::Tensor gs_opa;   // 3D 高斯球透明度
    torch::Tensor gs_rgb;   // 3D 高斯球颜色
    torch::Tensor gs_pxy;   // 3D 高斯中心投影到2D的坐标
    torch::Tensor gs_xyz;   // 3D 高斯经过W2C变换后的空间位置
    torch::Tensor gs_clp;   // 3D 是否被剪裁
    torch::Tensor gs_off;   // 排序时候使用的偏移量记录
    torch::Tensor tl_nub;   // 每个高斯球影响的tile数量
    torch::Tensor px_nub;   // 每个高斯球影响的像素数量
};

// 定义像素信息结构体，存储图像计算过程中的渲染数据
struct ImgState
{
    // 计算数据
    torch::Tensor px_rng;         // 每个像素对应的高斯索引范围
    torch::Tensor px_ctb;         // 每个像素有多少个高斯点对他有贡献
    torch::Tensor px_aca;         // 每个像素累计的 alpha 总量
    torch::Tensor px_rgb;         // 每个像素最终渲染出来的颜色
    torch::Tensor px_opa;         // 每个像素最后一个opa, 后续用来计算反向传播
    torch::Tensor px_dep;         // 每个像素的深度值
};

struct BinState
{
    // 排序用到的显存空间大小
    size_t sr_size;
    torch::Tensor sr_spc;         // dtype: torch::kUInt8
    // 计算数据
    torch::Tensor gs_key_usort;    // dtype: torch::kUInt64
    torch::Tensor gs_key;          // dtype: torch::kUInt64
    torch::Tensor gs_val_usort;    // dtype: torch::kUInt32
    torch::Tensor gs_val;          // dtype: torch::kUInt32
    torch::Tensor gs_atl_numb;     // 所有高斯点碰到的tile数量总和
};

// 初始化几何存储数据块内存
GeoState Init_GeoState_CUDA(uint32_t numb_gs);

// 初始化存储数据块内存
BinState Init_BinState_CUDA(uint32_t numb_gs, GeoState geo_state);

// 初始化几何存储数据块内存
ImgState Init_ImgState_CUDA(uint32_t numb_px);