// 这个文件是用来包装和调用各个核函数，这里面定义的函数是最终对接Python的函数
#include <torch/torch.h>
#include <torch/extension.h>
#include <cub/cub.cuh>
#include <inttypes.h> 

#include "config_cuda.cuh"
#include "init_memory.h"
#include "preprocess.h"
#include "rgb_from_shs.cuh"
#include "tile_operation.h"
#include "render.h"
#include "python_port.h"


// 声明内存存储与转换变量；
GeoState geo_state;
ImgState img_state;
BinState bin_state;

// 初始化几何空间的缓存容器
void init_geo_memory_CUDA(uint32_t numb_gs)
{
    // 初始化几何存储数据块内存
    geo_state = Init_GeoState_CUDA(numb_gs);
    // printf("\nFinish GeoState Init! \n");
}

torch::Tensor init_bin_memory_CUDA(uint32_t numb_gs)
{
    bin_state = Init_BinState_CUDA(numb_gs, geo_state);
    // printf("\nFinish BinState Init! \n");
    return bin_state.gs_atl_numb;
}

// 初始化图像空间的缓存容器
void init_img_memory_CUDA(uint32_t img_h, uint32_t img_w)
{   uint32_t pix_numb = img_h * img_w;
    // 初始化几何存储数据块内存
    img_state = Init_ImgState_CUDA(pix_numb);
    // printf("\nFinish ImgState Init! \n");
}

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
)
{
    // GS点的数量
    uint32_t numb_gs = in_gs_xyz.size(0);

    // 把对应的数据给上核函数，注意，这里是每个GS点一个线程
    Preprocess_GEO_GS_CUDA <<<(numb_gs + 255) / 256, 256>>> (
        /////////////// 输入数据 ///////////////
        numb_gs,
        img_h, img_w,
        fovx, fovy,
        in_gs_xyz.contiguous().data_ptr<float>(),
        in_gs_scl.contiguous().data_ptr<float>(),
        in_gs_rot.contiguous().data_ptr<float>(),
        in_gs_shs.contiguous().data_ptr<float>(),
        in_gs_ops.contiguous().data_ptr<float>(),
        in_cm_w2c.contiguous().data_ptr<float>(),
        in_cm_prj.contiguous().data_ptr<float>(),
        /////////////// 输出数据 ///////////////
        geo_state.gs_rad.data_ptr<uint32_t>(),
        geo_state.tl_nub.data_ptr<uint32_t>(),
        geo_state.gs_xyz.data_ptr<float>(),
        geo_state.gs_cov.data_ptr<float>(),
        geo_state.gs_dep.data_ptr<float>(),
        geo_state.gs_opa.data_ptr<float>(),
        geo_state.gs_pxy.data_ptr<float>(),
        geo_state.gs_cic.data_ptr<float>()
    );

    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) 
    {
        printf("【A】CUDA error after kernel: %s\n", cudaGetErrorString(err));
    }
}

// 为每个高斯点生成排序键值数据
void generate_sort_keys_for_tiles_CUDA(
    const uint32_t numb_gs, 
    const uint32_t img_h, 
    const uint32_t img_w
)
{
    // 为tiles进行唯一性的标注，为每个高斯球影响的tiles生成 [id|depth] 的标签，为后面按距离排序做准备
    // gaussian_values_unsorted 里面保存的是每个高斯点对应的线程id
    Record_Tile_Regions_for_Gaussian_CUDA <<<(numb_gs + 255) / 256, 256 >>> (
        /////////////// 输入数据 ///////////////
        numb_gs,
        img_h, 
        img_w,
        geo_state.gs_rad.data_ptr<uint32_t>(),
        geo_state.gs_off.data_ptr<uint32_t>(),
        geo_state.gs_pxy.data_ptr<float>(),
        geo_state.gs_dep.data_ptr<float>(),
        /////////////// 输出数据 ///////////////
        bin_state.gs_key_usort.data_ptr<uint64_t>(),
        bin_state.gs_val_usort.data_ptr<uint32_t>()
    ); 
    
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        printf("【C】CUDA error after kernel: %s\n", cudaGetErrorString(err));
    }
}

// 对键值tiles进行排序，相同ID的tiles放在一起，相同ID内部按深度从小到大排序
void sort_tiles_for_render_gs_CUDA(
    const uint32_t img_h, 
    const uint32_t img_w
)
{
    // 注意，torch 中没有.data_ptr<char>() 类型的操作，如果定义等价大小要用 kUInt8 (uint8_t)
    // 定义完毕后转换成uint8_t的指针，然后再转成char启用该块内存
    void* sr_spc_temp = bin_state.sr_spc.data_ptr<uint8_t>();
    int64_t gs_atl_numb_cpu = bin_state.gs_atl_numb.cpu().data_ptr<uint32_t>()[0];

    // 对之前生成的键值数据进行排序
    Sort_Tiles_for_Gaussian_CUDA(
        /////////////// 输入数据 ///////////////
        img_h, img_w, 
        gs_atl_numb_cpu,
        sr_spc_temp,
        bin_state.sr_size,
        bin_state.gs_key_usort.data_ptr<uint64_t>(),
        bin_state.gs_val_usort.data_ptr<uint32_t>(),
        /////////////// 输出数据 ///////////////
        bin_state.gs_key.data_ptr<uint64_t>(),
        bin_state.gs_val.data_ptr<uint32_t>()
    );
}

// 为每个tiles生成匹配高斯点的索引，为后面的渲染做准备
// 每个tiles都会生成一个ranges范围，标注了当前哪些高斯点用于渲染当前的tiles
std::tuple<torch::Tensor, torch::Tensor> generate_gs_idx_for_render_CUDA(
    const uint32_t numb_gs, 
    const uint32_t img_h, 
    const uint32_t img_w
)
{
    // 对图像中 ranges 容器进行初始化
    dim3 render_grid = CudaConfig::obtain_render_grid(img_w, img_h);
    // 初始化赋值
    auto u32_opts   = torch::TensorOptions().dtype(torch::kUInt32).device(torch::kCUDA);
    img_state.px_rng = torch::zeros({render_grid.x * render_grid.y, 2}, u32_opts);
    // 注意，需要把GPU的tensor传回CPU
    int64_t gs_atl_numb_cpu = bin_state.gs_atl_numb.cpu().data_ptr<uint32_t>()[0];

    // 计算哪些高斯点会影响tiles的渲染, ranges 是一个长度为 render_grid.x * render_grid.y 的列表
    // 列表中每一个元素对应其相应位置tile影响的高斯点的索引
    if (gs_atl_numb_cpu > 0)
    {
        Identify_Points_Idx_for_Tile_Render_CUDA <<<(gs_atl_numb_cpu + 255) / 256, 256 >>> (
            gs_atl_numb_cpu,
            bin_state.gs_key.data_ptr<uint64_t>(),
            img_state.px_rng.data_ptr<uint32_t>()
        );
    };
    
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        printf("【D】CUDA error after kernel: %s\n", cudaGetErrorString(err));
    }

    return {bin_state.gs_val, img_state.px_rng};
}

// 将球谐函数参数转换为RGB数据
void trans_rgb_from_shs_CUDA(
    const torch::Tensor& in_gs_xyz,
    const torch::Tensor& in_cm_ori,
    const torch::Tensor& in_gs_shs,
    const uint32_t in_gs_deg
)
{
    // 点的数量
    uint32_t numb_gs = in_gs_xyz.size(0);
    Trans_RGB_from_SHs <<<(numb_gs + 255) / 256, 256>>> ( 
        /////////////// 输入数据 ///////////////
        numb_gs,
        in_gs_deg, 
        in_gs_xyz.contiguous().data_ptr<float>(),
        in_cm_ori.contiguous().data_ptr<float>(), 
        in_gs_shs.contiguous().data_ptr<float>(),
        /////////////// 输出数据 ///////////////
        geo_state.gs_clp.data_ptr<bool>(),
        geo_state.gs_rgb.data_ptr<float>()
    );
    
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        printf("【B】CUDA error after kernel: %s\n", cudaGetErrorString(err));
    }
}

// a-blendering 渲染图片的函数
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> render_images_FW_CUDA(
    const uint32_t numb_gs, 
    const torch::Tensor& in_bg_color, 
    const uint32_t img_h, 
    const uint32_t img_w
)
{
    dim3 render_grid = CudaConfig::obtain_render_grid(img_w, img_h);
    dim3 render_block = CudaConfig::obtain_render_block();
    // 数据类型转换
    float* in_bg_rgb = in_bg_color.contiguous().data_ptr<float>();

    /////////////// 输出数据 ///////////////
    // 渲染图片，alhpa-blendering 原理
    Render_CUDA_FW <<<render_grid, render_block>>> (
        /////////////// 输入数据 ///////////////
        img_h, img_w,
        geo_state.gs_pxy.data_ptr<float>(),
        geo_state.gs_cic.data_ptr<float>(),
        geo_state.gs_rgb.data_ptr<float>(),
        geo_state.gs_opa.data_ptr<float>(),
        geo_state.gs_dep.data_ptr<float>(),
        in_bg_rgb,
        img_state.px_rng.data_ptr<uint32_t>(),
        bin_state.gs_val.data_ptr<uint32_t>(),
        /////////////// 输出数据 ///////////////
        img_state.px_aca.data_ptr<float>(),
        img_state.px_rgb.data_ptr<float>(),
        img_state.px_dep.data_ptr<float>(), 
        img_state.px_opa.data_ptr<float>(),
        img_state.px_ctb.data_ptr<uint32_t>(),
        geo_state.px_nub.data_ptr<uint32_t>()
    );

    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        printf("【E】CUDA error after kernel: %s\n", cudaGetErrorString(err));
    }
    
    return std::make_tuple(img_state.px_rgb, img_state.px_dep, img_state.px_opa, geo_state.px_nub);
}



// // // a-blendering 渲染图片的函数
// // std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> render_images_BW_CUDA(
// //     const torch::Tensor& in_bg_color,     
// //     const uint32_t img_h, 
// //     const uint32_t img_w,
// //     torch::Tensor& dL_dI,

// // )
// // {
// //     dim3 render_grid = CudaConfig::obtain_render_grid(img_w, img_h);
// //     dim3 render_block = CudaConfig::obtain_render_block();

// //     Render_CUDA_BW <<<render_grid, render_block>>> (
// //         /////////////// 输入数据 ///////////////
// //         imgState->ranges,
// //         geomState->pixel_xy,
// //         geomState->cov2D_inv,
// //         geomState->rgb,
// //         geomState->opacity,
// //         imgState->accum_alpha,
// //         imgState->n_contrib,
// //         binningState->gaussian_values,
// //         in_bg_color.contiguous().data_ptr<float>(),
// //         img_h, img_w,

// //         const float* __restrict__ dL_dI,
// //         float2* __restrict__ dL_dxy,              // 输出的像素对每个高斯2D均值位置
// //         float3* __restrict__ dL_dcov2D_inv,       // 输出的像素对每个高斯2D协方差逆
// //         float* __restrict__ dL_dopacity,          // 输出的像素不透明度损失梯
// //         float* __restrict__ dL_drgb              // 输出的像素颜色损失梯度       
// //     )

// //     return std::make_tuple(out_color, out_depth, out_opaticy, out_n_touched);
// // }


// void test_func()
// {
//     if (geomState)
//     {
//         printf("geomState initialized successfully!\n");
//     } 
//     else 
//     {
//         printf("geomState NOT initialized!\n");
//     }

//     if (imgState)
//     {
//         printf("imgState initialized successfully!\n");
//     } 
//     else 
//     {
//         printf("imgState NOT initialized!\n");
//     }
    
//     if (binningState)
//     {
//         printf("binningState initialized successfully!\n");
//     } 
//     else 
//     {
//         printf("binningState NOT initialized!\n");
//     }
// }


    
        // int numb_points = 262503;
        // uint64_t* p_keys = new uint64_t[numb_points];
        // uint32_t* p_value = new uint32_t[numb_points];

        // cudaMemcpy(p_keys, binningState->gaussian_keys, numb_points * sizeof(uint64_t), cudaMemcpyDeviceToHost);
        // cudaMemcpy(p_value, binningState->gaussian_values, numb_points * sizeof(uint32_t), cudaMemcpyDeviceToHost);

        // for (int i = 0; i < 10; i++) 
        // {
        //     printf("\n【key_%d】 %" PRIu64 "\n", i, p_keys[i]);
        //     printf("\n【value_%d】 %u \n", i, p_value[i]);
        // }
        
        // delete[] p_keys;
        // delete[] p_value;

        // // 定义全局变量，所有的高斯点一共需要渲染多少个tiles
// std::shared_ptr<uint32_t> num_gs_touched_tiles = std::make_shared<uint32_t>();

// // 初始化Tensor指针，一定要放在开始阶段，放在后面会覆盖内存
// // 定义基础的张量配置，C++中定义张量需要指定基础配置，包括数据类型，设备信息等，torch::TensorOptions 就是包含这些信息的结构体；
// auto int_opts = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
// auto float_opts = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
// // 创建输出张量，定义语法和python类似，但是需要基础配置类型信息
// // 因为python和CUDA的联合代码最终输出的类型是Tensor, 两者均需要进行转换进行交互
// // 这里面定义的就是最终python和CUDA交互时候互相传递的参数
// torch::Tensor out_color = torch::full({3, img_h, img_w}, 0.0, float_opts);
// // torch::Tensor radii = torch::full({numb_points}, 0, int_opts);
// torch::Tensor out_n_touched = torch::full({numb_points}, 0, int_opts);
// torch::Tensor out_depth = torch::full({1, img_h, img_w}, 0.0, float_opts);
// torch::Tensor out_opaticy = torch::full({1, img_h, img_w}, 0.0, float_opts);

// // 创建输出张量，定义语法和python类似，但是需要基础配置类型信息
// // 因为python和CUDA的联合代码最终输出的类型是Tensor, 两者均需要进行转换进行交互
// // 这里面定义的就是最终python和CUDA交互时候互相传递的参数
// torch::Tensor out_color = torch::full({3, 800, 800}, 0.0, float_opts);
// // torch::Tensor radii = torch::full({numb_points}, 0, int_opts);
// torch::Tensor out_n_touched = torch::full({262503}, 0, int_opts);
// torch::Tensor out_depth = torch::full({1, 800, 800}, 0.0, float_opts);
// torch::Tensor out_opaticy = torch::full({1, 800, 800}, 0.0, float_opts);

// torch::Tensor dL_dmeans3D = torch::zeros({P, 3}, means3D.options());
// torch::Tensor dL_dmeans2D = torch::zeros({P, 3}, means3D.options());
// torch::Tensor dL_dcolors = torch::zeros({P, NUM_CHANNELS}, means3D.options());
// torch::Tensor dL_ddepths = torch::zeros({P, 1}, means3D.options());
// torch::Tensor dL_dconic = torch::zeros({P, 2, 2}, means3D.options());
// torch::Tensor dL_dopacity = torch::zeros({P, 1}, means3D.options());
// torch::Tensor dL_dcov3D = torch::zeros({P, 6}, means3D.options());
// torch::Tensor dL_dsh = torch::zeros({P, M, 3}, means3D.options());
// torch::Tensor dL_dscales = torch::zeros({P, 3}, means3D.options());
// torch::Tensor dL_drotations = torch::zeros({P, 4}, means3D.options());
// torch::Tensor dL_dtau = torch::zeros({P,6}, means3D.options());
