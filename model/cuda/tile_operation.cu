#define GLM_FORCE_CUDA
#include <glm/glm.hpp>
#include <cub/cub.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <inttypes.h> 

#include "init_memory.h"
#include "tile_operation.h"
#include "preprocess.h"

// 计算输入数据n的下一个最高有效位，注意，这不是核函数，这是个CPU函数
// 举个例子，比如我当前 n = 576, 转换成二进制就是 1001000000, 最左边的1在bit9的位置(最右边是bit0), 这意味着当前这个数据的最高有效位是9;
// get_higher_msb 这个函数的功能就是输入 576，我需要返回比9大1的数字，也就是10;
// 这个函数的目的是找到能表示当前n的最小2^x的数字x。比如上面的例子，2^9=512，不能表示576，往上面升一位，2^10=1024，可以表示576;
// 要这个数字的目的是为了给后面的排序函数使用，排序函数需要这个数字来申请内存。
uint32_t get_higher_msb(uint32_t n)
{
    // 初始化为整数位数的一半，比如 uint32_t 是 4字节=32位，这里就是 32/2=16
    // 注意，这里 sizeof(n)*4 不是字节数，而是位数的一半。因为 sizeof(n) 得到字节数，乘 4 等于字节数 × (8/2) = 总位数 / 2
    uint32_t msb = sizeof(n) * 4;
    // 二分查找的步长，初始也为 16
    uint32_t step = msb;
    // 这里通过二分查找的方法，在 0 ~ 31 位之间找出最高有效位（MSB）的位置。
    while (step > 1)
        {
            // 步长每次减半（二分查找思想）
            step /= 2;
            // 把 n 右移 msb 位，检查该位及以上是否非零              
            if (n >> msb)
                // 如果右移后仍有值，说明最高位在更高的位置
                msb += step;            
            else
                // 否则最高位在更低的位置
                msb -= step;            
        }
    // 最后精确判断
    if (n >> msb)
        msb++;
    
    // 返回最高有效位的下一位
    return msb;
}

// 对每个高斯点影响的tile进行标记，每个影响到的tile会对应一个id和一个深度数值；
// 假设，当前某个高斯点（其对应处理的线程假设是10）2D协方差投影回来影响了3个tile区域，
// 这段代码会对这个idx=10的高斯点在gaussian_keys_unsorted和gaussian_values_unsorted这两个存储容器中
// 划分出3个小房间，每个小房间会存储其中1个tile信息，每个信息是一个uint64_t的数据，高32位是这个tile的id编号
// 低32位是这个tile的对应的深度信息
// 上面记录了1个高斯点对应的区块信息格式，下面说说不同高斯点是怎么存储的，假设只有两个高斯点idx=0和idx=1
// idx=0影响了3个tile，idx=1影响了2个tile，那么gaussian_keys_unsorted和gaussian_values_unsorted这两个容器的尺寸都是 3+2=5
// 这个容器的前3个存储的是idx=0的tile信息，后2个是idx=1的tile信息，这些信息存在gaussian_keys_unsorted容器
// gaussian_values_unsorted里面存储的是每个tile对应哪个高斯点，前3个对应的数值就是0，后两个对应的数值就是1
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
)
{
    // 获取当前的线程
    auto idx = cg::this_grid().thread_rank();
    if (idx >= numb_gs) return;

    // 获取当前点影响的半径，如果影响半径大于0，表示有效
    if (in_gs_rad[idx] > 0)
    {
        // 表示当前线程号之前的高斯点有多少个 key-value 值已经写入
        int off = (idx == 0) ? 0 : in_gs_off[idx - 1];
        uint2 rect_min, rect_max;
        // 获取GPU渲染图片过程时候定义的grid数量，CUDA的基础概念，不懂的自己查
        dim3 render_grid = CudaConfig::obtain_render_grid(img_w, img_h);
        // 这个过程需要注意，这里重复调用了一次，根据我的理解，在preprocess阶段，这个数据是可以被存储的
        // 但是存储这部分数据需要大量的显存，具体大小是 2 × numb_points × sizeof(uint2) uint2 占用8字节
        // 不过我感觉可以优化只计算1次；
        float2* pxy_ptr = (float2*) in_gs_pxy;
        get_rect(pxy_ptr[idx], in_gs_rad[idx], rect_min, rect_max, render_grid);
        // 遍历当前这个高斯点影响的每一个 tile, 为每个tile生成一个 uint64_t 位数的标签
        // 这个标签的高32位是当前这个 tile 的编号；
        // 这个标签的低32位是当前这个 tile 的深度；
        // 具体格式：[ tile ID (高32位) | depth bits (低32位) ]
        for (int y = rect_min.y; y < rect_max.y; y++)
        {
            for (int x = rect_min.x; x < rect_max.x; x++)
            {
                // 计算 tile 的线性编号：tile_id = y 行 * 行宽 + x，也就是图像中具体哪个区域
                uint64_t key = y * render_grid.x + x;
                // 将 tile 编号左移 32 位，作为 key 的高位
                key <<= 32;
                key |= *((uint32_t*)&in_gs_dep[idx]);
                // 把生成的 key 写入输出数组
                gs_key_usort[off] = key;
                // 把当前的高斯点的idx索引编号写入输出数组
                gs_val_usort[off] = idx;
                off++;
            }
        }
    }
}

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
)
{
    // 获取GPU渲染图片过程时候定义的grid数量，CUDA的基础概念，不懂的自己查
    dim3 render_grid = CudaConfig::obtain_render_grid(img_w, img_h);
    // 获取能容纳当前tiles最大数量的最高比特数，为后面申请内存对数据进行排序做准备
    uint32_t bit = get_higher_msb(render_grid.x * render_grid.y);

    cub::DeviceRadixSort::SortPairs<uint64_t, uint32_t>(
            sr_spc,         // 排序空间（GPU的一块空间）
            sr_size,        // 排序数据的大小尺寸
            gs_key_usort,   // 输入：未排序的 keys（GPU数组） 
            gs_key,         // 输出：排序后的 keys（GPU数组）
            gs_val_usort,   // 输入：未排序的 values（GPU数组）
            gs_val,         // 输出：排序后的 values（GPU数组）
            gs_atl_numb,    // 所有高斯点总共碰到的tiles的总数量
            0, 32 + bit     // 起始位（bit）和 结束位（bit，不包含这个位置）32 + bit)
        );
}

// 该函数的功能是标记一张图中，所有 tile 区域对应到 gaussian_keys 中的影响范围；
// 每个 tile 对应在 ranges 有2个数据，一个是x，表示gaussian_keys中的第几个索引开始，一个是y表示gaussian_keys中第几个索引结束
// 注意:
// 这个函数本质是一个中间变量计算函数，这个函数得到 ranges 是核心目标，得到 ranges 以后可以用于后面索引高斯点
// gaussian_values 里面对应的是每个高斯点的id，大小和 gaussian_keys 相同，用 ranges 可以快速确定每个tiles受到哪些高斯点的影响方便后续渲染
__global__ void Identify_Points_Idx_for_Tile_Render_CUDA(int gs_atl_numb, uint64_t* gs_key, uint32_t* px_rng)
{
    auto idx = cg::this_grid().thread_rank();
    if (idx >= gs_atl_numb)
        return;

    // 读取当前需要的tile数据组合（id-depth）
    uint64_t key_value = gs_key[idx];
    // 把 key_value 向右移动32位，获得的是当前tile的ID
    // tile的ID是根据在图像区域的分布计算出来的 y * grid.x + x
    uint32_t cur_tile_id = key_value >> 32;
    // ranges 是设备上每个 tile 的区间数组，类型 uint2，用 .x 表示起始索引 start，.y 表示结束索引 end（通常表示半开区间 [start, end)）
    // 如果是第一个线程（第0个元素），根据排序结果，第一个肯定是从0开始的索引，就赋值 0
    // 指针类型转换
    uint2* rng_ptr = (uint2*) px_rng;
    
    if (idx == 0)
    {
        rng_ptr[cur_tile_id].x = 0;
    }
    // 如果不是第0个元素
    else
    {
        // 对于非第 0 个元素，读取前一个元素的 key 并提取其 tile ID
        uint32_t last_tile_id = gs_key[idx - 1] >> 32;
        // 如果当前tile的id和上一个tile的id不相同
        if (cur_tile_id != last_tile_id)
        {
            // 当前 tile 开辟新起始索引
            rng_ptr[cur_tile_id].x = idx;
            // 上一个 tile 做结尾范围的封闭
            rng_ptr[last_tile_id].y = idx;
        }
    }
    // 如果是最后一个元素，结尾添加封闭信息
    if (idx == gs_atl_numb - 1)
    {
        rng_ptr[cur_tile_id].y = gs_atl_numb;
    }

    // if (idx == 1283072) {
    //     printf("\n BBBBB key=%llu shift=%llu cur_idx=%llu\n", key_value, (key_value >> 32), idx);
    // }
    
    // if (cur_tile_id >= 2500) {
    //     printf("\n key=%llu shift=%llu cur_idx=%llu\n", key_value, (key_value >> 32), idx);
    //     // printf("\n numb_renderd=%d \n", numb_renderd);
    //     // printf("\n cur_tile_id=%u cur_idx=%llu\n", cur_tile_id, idx);
    // }

}

