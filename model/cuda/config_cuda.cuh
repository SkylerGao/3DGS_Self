#pragma once
#include <stdio.h>

#define BLOCK_X 16
#define BLOCK_Y 16
#define BLOCK_SIZE (BLOCK_X * BLOCK_Y)

namespace CudaConfig
{
    // BLOCK_X 16 BLOCK_Y 16，定义在头文件文件中
    // 定义线程块和线程网格，线程网格由线程块组成，线程块由基础线程组成
    // 举例理解：假设处理一张 100×100 的图片，每个线程处理一个像素，定义线程块大小 block = (16, 16, 1)，即每个线程块有 256 个线程
    // 那么你需要多少线程块呢？计算 grid_x = (100 + 16 - 1) / 16 = 7, grid_y = (100 + 16 - 1) / 16 = 7, 
    // 线程网格尺寸就是 (7, 7, 1)，即 49 个线程块组成的网格，总线程数约是 49 × 256 = 12544 个线程，足够覆盖 10000 个像素
    // dim3 是 CUDA 编程中用于表示三维维度的结构体，里面有三个整数字段：x, y, z
    __forceinline__ __host__ __device__ dim3 obtain_render_grid(uint32_t width, uint32_t height){
        // 避免数据类型报警告，如果按下面那个函数写，直接返回，会出现数据格式转换的警告；
        // 这里有一个事情，叫 "窄化警告" ，可以自己查查
        dim3 grid((width + BLOCK_X - 1) / BLOCK_X, (height + BLOCK_Y - 1) / BLOCK_Y, 1);
        return grid;
    }

    // 获取渲染过程调用时候GPU中使用的block，用的是二维block，但是定义三维
    __forceinline__ __host__ __device__ dim3 obtain_render_block(void){
        return dim3 {BLOCK_X, BLOCK_Y, 1};
    }

};

