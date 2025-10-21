#include <torch/torch.h>
#include <cub/cub.cuh>

#include "init_memory.h"

// 初始化 GeoState 数据, 输入高斯点的数量
GeoState Init_GeoState_CUDA(uint32_t numb_gs)
{
    // 定义结构体
    GeoState state;
    
    // 数据类型转换
    int64_t numb_gs_int64 = static_cast<int64_t>(numb_gs);
    
    // 定义数据类型
    auto float32_opts = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
    auto uint32_opts = torch::TensorOptions().dtype(torch::kUInt32).device(torch::kCUDA);
    // auto int32_opts = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    auto uint8_opts = torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA);
    auto bool_opts = torch::TensorOptions().dtype(torch::kBool).device(torch::kCUDA);
    
    // 初始化赋值
    state.gs_dep = torch::zeros({numb_gs_int64, 1}, float32_opts);
    state.gs_cov = torch::zeros({numb_gs_int64, 6}, float32_opts);
    state.gs_cic = torch::zeros({numb_gs_int64, 3}, float32_opts);
    state.gs_opa = torch::zeros({numb_gs_int64, 1}, float32_opts);
    state.gs_rgb = torch::zeros({numb_gs_int64, 3}, float32_opts);
    state.gs_pxy = torch::zeros({numb_gs_int64, 2}, float32_opts);
    state.gs_xyz = torch::zeros({numb_gs_int64, 3}, float32_opts);

    state.gs_clp = torch::zeros({numb_gs_int64, 3}, bool_opts);
    
    state.gs_off = torch::zeros({numb_gs_int64, 1}, uint32_opts);
    state.gs_rad = torch::zeros({numb_gs_int64, 1}, uint32_opts);
    state.tl_nub = torch::zeros({numb_gs_int64, 1}, uint32_opts);
    state.px_nub = torch::zeros({numb_gs_int64, 1}, uint32_opts);

    // 扫描空间的尺寸，根据 tl_nub 的数据类型，还有 numb_gs 计算 cumsum 需要的显存尺寸空间，结果写入 scan_size
    // 注意，InclusiveSum 函数的使用方法中，第一个指针是 nullptr 表示计算扫描空间，不执行真实计算操作
    cub::DeviceScan::InclusiveSum(nullptr, 
                                  state.sm_size,
                                  state.tl_nub.data_ptr<uint32_t>(), 
                                  state.tl_nub.data_ptr<uint32_t>(),
                                  numb_gs_int64);
    cudaDeviceSynchronize();
    // 数据类型转换，否则不能用 torch 方法
    int64_t scan_size_int = static_cast<int64_t>(state.sm_size);
    // 初始化空间具体的显存
    state.sm_spc = torch::empty({scan_size_int}, uint8_opts);
    
    // 最总返回结构体
    return state;
}

// 初始化 BinState 数据, 输入高斯点数量, 每个高斯碰触的tiles数量
BinState Init_BinState_CUDA(uint32_t numb_gs, GeoState geo_state)
{
    // 定义结构体
    BinState state;
    // 数据类型转换
    int64_t numb_gs_int64 = static_cast<int64_t>(numb_gs);
    // 定义数据类型
    auto float32_opts = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
    auto uint64_opts = torch::TensorOptions().dtype(torch::kUInt64).device(torch::kCUDA);
    auto uint32_opts = torch::TensorOptions().dtype(torch::kUInt32).device(torch::kCUDA);
    auto uint8_opts  = torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA);
    // 真实调用累加函数
    void* sm_spc_void = geo_state.sm_spc.data_ptr<uint8_t>();
    cub::DeviceScan::InclusiveSum(sm_spc_void, 
                                  geo_state.sm_size, 
                                  geo_state.tl_nub.data_ptr<uint32_t>(), 
                                  geo_state.gs_off.data_ptr<uint32_t>(), 
                                  numb_gs_int64);
    cudaDeviceSynchronize();
    // 拿到所有高斯点一共碰触了多少次tile的数量，gs_off的最后一位
    // 注意这部分索引的方法，不能用-1索引，会报错，有坑
    // 此外，用tensor做容器，存储后初始化其他变量需要转到CPU计算，GPU会报错 Segmentation fault，非法操作
    state.gs_atl_numb = geo_state.gs_off.index({numb_gs_int64-1}).clone();
    int64_t gs_atl_numb_cpu = state.gs_atl_numb.cpu().data_ptr<uint32_t>()[0];
    // int64_t gs_atl_numb_cpu = state.gs_atl_numb.data_ptr<uint32_t>()[0];
    
    // 初始化赋值，一定要理解这里为什么用 numb_gs_tl_all 进行初始化数量
    // 这个操作相当于对高斯点进行了复制，保证了影响多个 tile 的高斯点在不同的 tile 里都能被统计
    state.gs_key_usort  = torch::zeros({gs_atl_numb_cpu, 1}, uint64_opts);
    state.gs_key        = torch::zeros({gs_atl_numb_cpu, 1}, uint64_opts);
    state.gs_val_usort  = torch::zeros({gs_atl_numb_cpu, 1}, uint32_opts);
    state.gs_val        = torch::zeros({gs_atl_numb_cpu, 1}, uint32_opts);

    // 获取排序用到的缓存空间大小, 与 cub::DeviceScan::InclusiveSum 类似，第一个指针如果是nullptr，表示进行空间尺寸统计
    cub::DeviceRadixSort::SortPairs<uint64_t, uint32_t>(nullptr, 
                                                        state.sr_size,
                                                        state.gs_key_usort.data_ptr<uint64_t>(),
                                                        state.gs_key.data_ptr<uint64_t>(),
                                                        state.gs_val_usort.data_ptr<uint32_t>(),
                                                        state.gs_val.data_ptr<uint32_t>(),
                                                        gs_atl_numb_cpu);
    cudaDeviceSynchronize();

    // 数据类型转换，否则不能用 torch 方法
    int64_t sort_size_int = static_cast<int64_t>(state.sr_size);

    // 初始化空间具体的显存
    state.sr_spc = torch::empty({sort_size_int}, uint8_opts);

    // 最总返回结构体
    return state;
}

// 初始化 ImgState 数据, 输入像素点数量
ImgState Init_ImgState_CUDA(uint32_t numb_px)
{
    // 定义结构体
    ImgState state;
    // 数据类型转换
    int64_t numb_px_int64 = static_cast<int64_t>(numb_px);
    // 定义数据类型
    auto float_opts = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
    auto uint32_opts = torch::TensorOptions().dtype(torch::kUInt32).device(torch::kCUDA);
    // 初始化赋值
    // 注意，px_rng 不在这里初始化，在 generate_gs_idx_for_render_CUDA 函数里初始化
    state.px_ctb = torch::zeros({numb_px_int64, 1}, uint32_opts);
    state.px_aca = torch::zeros({numb_px_int64, 1}, float_opts);
    state.px_rgb = torch::zeros({numb_px_int64, 3}, float_opts);
    state.px_opa = torch::zeros({numb_px_int64, 1}, float_opts);
    state.px_dep = torch::zeros({numb_px_int64, 1}, float_opts);
    // 最总返回结构体
    return state;
}