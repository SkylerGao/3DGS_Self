#include <cstdint>

#include "render.h"
#include "config_cuda.cuh"

// 渲染核函数， __launch_bounds__(BLOCK_X * BLOCK_Y) 这个前缀告诉编译器该核函数的最大线程块大小
// __restrict__ 是 C/C++（以及 CUDA）里一个指针限定符（qualifier）, 它告诉编译器
// 这个指针是这个指针所指向内存的唯一入口，程序里不会通过其他指针访问这块内存。
// 上面这个声明有助于内存优化，具体的细节可以自己查；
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
)
{
    // 获取当前的block的索引ID
    auto block = cg::this_thread_block();
    // 计算水平方向上需要多少个线程块（tile）覆盖图像宽度 img_w
    // 这个除法是整数除法，自动向下取整
    uint32_t horizontal_blocks = (img_w + BLOCK_X - 1) / BLOCK_X;
    // 计算当前线程块负责的左上角像素坐标，注意格式是 [X,Y]
    // block.group_index().x 是当前线程块在 grid 中 x 轴的索引，block.group_index().y 同理
    uint2 pix_min = {block.group_index().x * BLOCK_X, block.group_index().y * BLOCK_Y};
    // 计算当前线程块负责的右下角像素坐标，注意格式是 [X,Y]
    // img_w 和 img_h 负责约束图片的边界
    uint2 pix_max = {min(pix_min.x + BLOCK_X, img_w), min(pix_min.y + BLOCK_Y , img_h)};
    // 计算当前线程处理的是哪一颗图像坐标, 注意，这个过程没有约束像素值是否在有效渲染区域
    // block.thread_index().x 是当前线程在 block 中 x 轴的索引，block.thread_index().y 同理
    uint2 pix = {pix_min.x + block.thread_index().x, pix_min.y + block.thread_index().y};
    // 将坐标索引展平，展成一维索引坐标
    uint32_t pix_id = img_w * pix.y + pix.x;
    // 转成浮点类型，方便后面的计算
    float2 pixf = {(float)pix.x, (float)pix.y};
    // 检查当前的线程的像素是否在图像区域范围内，因为图片分辨率不一定能让block整除
    // 超出图像边界就是false
    bool inside = (pix.x < img_w) && (pix.y < img_h);
    // 标志位，表示是否完成渲染，如果不在图像区域内，表示渲染完成，可以理解为不计算
    bool done = !inside;
    // 转换数据类型指针
    float2* gs_pxy_ptr = (float2*) in_gs_pxy;
    float3* gs_cic_ptr = (float3*) in_gs_cic;
    uint2* ranges = (uint2*) in_px_rng;
    // 从 ranges 数组中取出当前线程块负责处理的高斯点索引范围 range（uint2 类型，包含 x 和 y 两个值）
    // block.group_index().x 是当前线程块在 grid 中 x 轴的索引，block.group_index().y 同理
    uint2 range = ranges[block.group_index().y * horizontal_blocks + block.group_index().x];

    // range.y - range.x表示当前tile要处理的高斯点的数量
    int toDo = range.y - range.x;
    // 计算需要多少批次（rounds）来完成这些高斯点的处理。
    // 注意, 这个rounds在计算的东西是: 完成一个block渲染，需要多少轮数。
    // 比如, 我一个block (tile) 大小是16X16像素，其中每个像素对应1个线程，就是256个线程，假设影响这个tile的高斯点有512个
    // 这个 rounds 的作用就是让GPU每次算256个点对当前各自像素的影响，共需要几轮，如果是512，就需要512/256 = 2轮
    // 说明：
    // 在实际中，高斯点的数量往往远大于像素数量，所以每个block需要处理非常多的高斯点，而每个像素对应的线程也需计算所有这些高斯点对其自身的影响
    // 那问题就是：每次让一个像素的线程处理多少个高斯点？不能一次全部处理完？
    // 事实上，受限于block内部共享内存大小的限制，是没有办法一次全部处理完的，必然需要分批处理
    // 那分批处理每次批次怎么定？这个有个常用的方案，就是和block对应的线程数量一致。GS代码中就是这样做的
    // 底层执行的时候，代码会让每个线程搬运这些高斯点的数据进共享内存，如果是线程的整数倍，就可以很高效的进行搬运（每个线程搬运1个点）
    // 处理的时候，是每搬运一批点，计算这些点对像素的影响，然后再释放掉，再搬运一批点进共享内存，以此循环
    const int rounds = ((range.y - range.x + BLOCK_SIZE - 1) / BLOCK_SIZE);

    // 在线程块共享内存里分配数组，用于缓存一批次（BLOCK_SIZE 个）高斯点的相关数据
    // 共享内存访问比全局内存快，用来优化读取和计算效率
    // 这 4 个 __shared__ 数组是每个 block 的共享缓存，用来把一次批（batch）要处理的一组高斯点的数据从慢速全局内存搬到快速的共享内存，
    // 供 block 内所有线程复用，从而大幅减少全局内存访问并提升性能。
    // __shared__ 关键字，表示这些数组分配在 **共享内存（shared memory）** 中，每个 block 独占一份，block 里的所有线程都能读写它们
    // 总计 = 4 + 8 + 12 + 4 + 4 = 32 bytes / 高斯点
    // BLOCK_SIZE = 256, 总共享内存 = 256 * 32 = 8192 bytes = 8 KB
    // 大多数 GPU 每 block 共享内存 48KB（或更高），8KB 很安全。可以用 cudaGetDeviceProperties 查询 sharedMemPerBlock 来确认你的设备限制。
    __shared__ uint32_t collected_id[BLOCK_SIZE];                // 每个元素 4 字节（int），存高斯点的全局索引或id
    __shared__ float2 collected_xy[BLOCK_SIZE];             // 每个元素 8 字节（float2），存该高斯点在图像平面上的 x,y（浮点）
    __shared__ float3 collected_cov2D_inv[BLOCK_SIZE];      // 每个元素 12 字节（float3），2D协方差矩阵的逆矩阵
    __shared__ float collected_opacity[BLOCK_SIZE];         // 每个元素 4 字节 （float），透明度
    __shared__ float collected_depth[BLOCK_SIZE];           // 每个元素 4 字节（float），深度值

    // 初始化每个线程在渲染一个像素时需要用到的中间变量，它们是线程私有的
    // T 代表当前像素的剩余透过率, 初始值是 1.0
    float T = 1.0f;
    // 记录当前处理的高斯点索引（或本轮批次中该像素计算到的高斯点计数）
    // 后续用于判断 我现在处理的是第几个影响我的像素的高斯点
    uint32_t contributor = 0;
    // 记录上一次有效贡献的高斯点的索引（或ID）
    //有时候用于判断当前高斯点和上一个是不是同一个（避免重复计算），或者做一些跨批次的状态维护
    uint32_t last_contributor = 0;
    // 颜色累加缓冲，大小是 CHANNELS（比如 3 表示 RGB，4 表示 RGBA）
    // C++ 初始化数组基本语法，所有数组的初始数值数据赋值为0
    float final_rgb[3] = {0};    
    // 存储当前像素的深度累积值（Depth）,在处理每个高斯点时，会用它的深度值加权累积到 D 里。
    float final_depth = 0.0f;

    // 迭代处理所有高斯点, 注意这个循环的写法, i++, toDo -= BLOCK_SIZE 这是一个语句
    // i++, toDo -= BLOCK_SIZE 表示
    for (int i = 0; i < rounds; i++, toDo -= BLOCK_SIZE)
    {
        // 首先判断是否还需要继续循环计算
        // 函数功能: 在一个线程块(block)中同步所有的线程，然后统计并返回当前线程块中满足条件的项目数量
        // done是标志位，在前面初始化了具体的布尔数值，每个线程都会有一个done
        int num_done = __syncthreads_count(done);
        // 如果返回done的数量等于线程的数量，表示所有像素都完成渲染，就可以中断循环，不用计算了
        if (num_done == BLOCK_SIZE)
            break;
        // 如果需要继续，先处理搬运点到共享内存的事情，准备计算
        // 在 "分批处理" 机制里从全局内存加载当前批次的一批数据到共享内存，为后续快速访问做准备
        // 计算当前线程要取第几个高斯点, 应该处理的全局索引（偏移量）在当前批次里的位置
        int pts_idx_cur_round = i * BLOCK_SIZE + block.thread_rank();

        // 判断当前线程在全局数据中的索引是否越界
        // range.x 代表影响当前这个block渲染的所有高斯点的起始位置，
        // range.y 代表影响当前这个block渲染的所有高斯点的终点位置
        // progress 计算的是相对 range.x 的增量索引

        if ((range.x + pts_idx_cur_round) < range.y)
        {   
            // 对应的高斯点的各种相关信息，搬到共享缓存里
            int coll_id = in_gs_val[range.x + pts_idx_cur_round];
            collected_id[block.thread_rank()] = coll_id;
            collected_xy[block.thread_rank()] = gs_pxy_ptr[coll_id];
            collected_cov2D_inv[block.thread_rank()] = gs_cic_ptr[coll_id];
            collected_opacity[block.thread_rank()] = in_gs_opa[coll_id];
            collected_depth[block.thread_rank()] = in_gs_dep[coll_id];
        }

        // block.sync() 让所有线程都等到批次数据加载完成，才能进入计算阶段
        block.sync();
		
        // 注意，这个循环是每个线程都会独立执行，也就是每颗像素都会自己有自己的下面这套循环逻辑
        // 遍历这一批的所有高斯点, 如果没有完成计算(!done) 并且还没有遍历完毕所有的高斯点，就持续循环
        // j 是当前批次内高斯点的索引，范围是 0 ~ BLOCK_SIZE-1
        // toDo 是当前批次高斯点剩余的数量（前面有 toDo -= BLOCK_SIZE）,最后一批可能不足 BLOCK_SIZE
        // min(BLOCK_SIZE, toDo) 表示当前批次实际需要处理的点数
        for (int j = 0; !done && j < min(BLOCK_SIZE, toDo); j++)
        {
            // 记录当前像素在遍历 range（影响这个 tile 的高斯点序列）时进度的计数器
            contributor++;
            
            // 读取高斯点的数据并计算像素偏移
            float2 xy = collected_xy[j];        
            // 计算投影回来的点距离当前像素的偏移量
            float2 d = {xy.x - pixf.x, xy.y - pixf.y};

            // 读取协方差和光度
            float3 cur_cov_inv = collected_cov2D_inv[j];
            float cur_o = collected_opacity[j];
         
            // 计算当前像素位置相对高斯中心的二维高斯分布指数部分
            // 对应3D-GS论文中高斯的指数部分
            float power = -0.5f * (cur_cov_inv.x * d.x * d.x + cur_cov_inv.z * d.y * d.y) - cur_cov_inv.y * d.x * d.y;
          
            // 当 power > 0.0f 时，指数会大于 1，这在高斯概率分布里是不可能的（中心点才是最大值 1）
            // 说明浮点数精度或者计算过程中产生了异常值。
            if (power > 0.0f)
                continue;

            // 计算当前高斯球对该像素的遮挡贡献，对应高斯论文中公式2的alpha
            // exp(power)是2D高斯的公式
            // 因为power是个计算出来的常数，所以2D高斯公式此时也变成了常数，表示该高斯点对当前像素的概率密度；
            // 这个概率密度决定了当前高斯球对该像素的贡献程度，距离渲染像素越远，概率密度越低，距离越近，概率密度越高；
            // 高斯球自己有个不透明度，这个不透明度更多了感觉类似于一个调整系数，调整概率密度的缩放比率，让其适应体渲染公式；
            // 这两个相乘，表示最终的透明度
            // 最大取 0.99
            // 注意：这部分的计算直接替代了NeRF中体密度*采样距离的部分计算alpha明显算力小了很多，可能是快的原因
            float alpha = min(0.99f, cur_o * exp(power));
            // alpha太小就直接忽略
            if (alpha < 1.0f / 255.0f) {
                continue;
            }
            // test_T 表示不被遮挡的概率
            float test_T = T * (1 - alpha);
            // 如果已经被完全遮挡了，就可以提前结束计算了
            if (test_T < 0.0001f)
            {
                done = true;
                continue;
            }
            // 累加颜色，features[collected_id[j]] 就是当前高斯的颜色向量
            for (int ch = 0; ch < 3; ch++) {
                final_rgb[ch] += in_gs_rgb[collected_id[j] * 3 + ch] * alpha * T;
            }

            // 累加深度
            final_depth += collected_depth[j] * alpha * T;

            // 记录当前高斯点对多少个像素产生了显著影响（贡献）
            // 也就是说，当前高斯点对该光线的贡献尚未“完全遮挡”, 这个条件下，表示当前高斯点“有效地”影响了这个像素
            if (test_T > 0.5f) {
                atomicAdd(&(ot_px_nub[collected_id[j]]), 1);
            }
            // T是当前像素的透射率，表示光线穿过之前所有高斯点的 “不被吸收” 的比例，初始为1（完全透明）
            T = test_T;
            // Keep track of last range entry to update this
            last_contributor = contributor;
        }
    }
       
    // 如果在图像范围内，就把所有数据保存起来，存成输出变量
    if (inside)
    {
        ot_px_aca[pix_id] = T;
        ot_px_ctb[pix_id] = last_contributor;
        for (int ch = 0; ch < 3; ch++)
        {
            ot_px_rgb[3 * pix_id + ch] = final_rgb[ch] + T * in_bg_rgb[ch];
        }
        ot_px_dep[pix_id] = final_depth;
        ot_px_opa[pix_id] = 1 - T;
    }
}

// 归约辅助求和函数，使用模板实现，可以处理任意类型的列表
template <typename group_t, typename... Lists>
// group_t g 表示 CUDA Cooperative Groups 里的一个线程组（比如一个 thread_block）
// Lists... lists 可变参数模板，允许你一次传进多个数组（比如 dL_dmean2D_shared）
__device__ void render_cuda_reduce_sum(group_t g, Lists... lists) {
  int lane = g.thread_rank(); // 当前线程在 group 里的索引
  g.sync(); // 所有线程同步

  for (int i = g.size() / 2; i > 0; i /= 2) {
    (...,
     reduce_helper(lane, i, lists)); // Fold expression: apply reduce_helper for each list
    g.sync();
  }
}


// 计算颜色梯度，并且保存在共享缓存
__forceinline__ __device__ void get_rgb_grad(
    // 输入参数
    int tid,        // 当前线程在block内的索引
    bool skip,      // 是否跳过当前高斯点的梯度计算
    float* dL_dI,   // 损失函数对当前像素每个颜色通道的梯度
    float alpha,    // 当前高斯点对该像素的遮挡贡献 alpha
    float T,        // 当前像素的剩余透过率 T
    // 输出参数
    float3* dL_drgb_shared // 当前像素对每个高斯点颜色的梯度，保存在共享内存里
)         
{
    //////////////////// 颜色梯度公式的反传计算 ////////////////////
    // 颜色反传的梯度公式
    // 将每个颜色的梯度信息保存到共享内存中, dL_drgb
    dL_drgb_shared[tid].x = skip ? 0.0f : dL_dI[0] * alpha * T;
    dL_drgb_shared[tid].y = skip ? 0.0f : dL_dI[1] * alpha * T;
    dL_drgb_shared[tid].z = skip ? 0.0f : dL_dI[2] * alpha * T;
}

// // 计算透明度梯度，并且保存在共享缓存
// __forceinline__ __device__ void get_opacity_grad(
//     // 输入参数
//     int tid,                // 当前线程在block内的索引
//     bool skip,              // 是否跳过当前高斯点的梯度计算
//     float* dL_dI,           // 损失函数对当前像素每个颜色通道的梯度
//     float* curt_rgb,        // 当前处理高斯点的颜色
//     const float* bg_rgb,    // 指定的背景场景颜色
//     float* acc_rec,         // 当前高斯点之前的累计颜色
//     float T,                // 当前像素的剩余透过率 T
//     const float T_final,    // 前向计算过程算出的背景占据的透过率
//     float gs_density,       // 当前像素点的高斯概率密度
//     float curt_alpha,       // 当前高斯点对该像素的遮挡贡献 alpha
//     // 输入并且需要更新的参数
//     float* last_rgb,         // 上一个高斯点的颜色 
//     float& last_alpha,       // 上一个高斯点对该像素的遮挡贡献 alpha
    
//     // 输出参数
//     float dL_dalpha,          // 中间梯度缓存，后续其他计算需要
//     float* dL_dopacity_shared // 当前像素对每个高斯点颜色的梯度，保存在共享内存里
// )         
// {   
//     // 一些缓存容器
//     float dL_dalpha_c1 = 0.f;
//     float dL_dalpha_c2 = 0.f;
//     float dL_dalpha_c3 = 0.f;
//     float dL_dalpha_b1 = 0.f;
//     float dL_dalpha_b2 = 0.f;
//     float dL_dalpha_b3 = 0.f;
//     float dL_dalpha = 0.f;
    
//     // 计算后方所有高斯球的颜色累计和，梯度反传公式组成部分 1
//     acc_rec[0] = skip ? acc_rec[0] : last_alpha * last_rgb[0] + (1.f - last_alpha) * acc_rec[0];
//     acc_rec[1] = skip ? acc_rec[1] : last_alpha * last_rgb[1] + (1.f - last_alpha) * acc_rec[1];
//     acc_rec[2] = skip ? acc_rec[2] : last_alpha * last_rgb[2] + (1.f - last_alpha) * acc_rec[2];
//     // 三个通道分别计算，然后求和，合并成一项， 梯度反传公式组成部分 2
//     dL_dalpha_c1 = (curt_rgb[0] - acc_rec[0]) * dL_dI[0];
//     dL_dalpha_c2 = (curt_rgb[1] - acc_rec[1]) * dL_dI[1];
//     dL_dalpha_c3 = (curt_rgb[2] - acc_rec[2]) * dL_dI[2];
//     dL_dalpha_b1 = bg_rgb[0] * dL_dI[0];
//     dL_dalpha_b2 = bg_rgb[1] * dL_dI[1];
//     dL_dalpha_b3 = bg_rgb[2] * dL_dI[2];
//     // 梯度反传公式组成部分 3, 前景 + 背景
//     dL_dalpha = T * (dL_dalpha_c1 + dL_dalpha_c2 + dL_dalpha_c3) - (T_final / (1.f - curt_alpha)) * (dL_dalpha_b1 + dL_dalpha_b2 + dL_dalpha_b3);
//     // 最终合并公式
//     dL_dopacity_shared[tid] = skip ? 0.f : gs_density * dL_dalpha;
    
//     // 更新 last_rgb
//     last_rgb[0] = skip ? last_rgb[0] : curt_rgb[0];
//     last_rgb[1] = skip ? last_rgb[1] : curt_rgb[1];
//     last_rgb[2] = skip ? last_rgb[2] : curt_rgb[2];
//     // 更新 last_alpha
//     last_alpha = skip ? last_alpha : curt_alpha;
// }

// // 计算透明度梯度，并且保存在共享缓存
// __forceinline__ __device__ void get_xy_grad(
//     // 输入参数
//     int tid,                // 当前线程在block内的索引
//     bool skip,              // 是否跳过当前高斯点的梯度计算
//     float dL_dalpha,        // 透明度计算过程中的缓存变量
//     float opactiy,          // 当前高斯点的不透明度
//     float gs_density,       // 当前像素点的高斯概率密度
//     float img_h,            // 图像的高度
//     float img_w,            // 当前高斯点的不透明度
//     float2 d_shift,         // 当前2D高斯中心到像素的偏移量
//     float3 cur_cov_inv,     // 当前高斯点的2D协方差逆矩阵
//     // 输出参数
//     float dL_dG,
//     float2* dL_dxy_shared    // 当前像素对每个高斯点颜色的梯度，保存在共享内存里
// )   
// {
//     // 求导公式中的中间项合并
//     float dL_dG = dL_dalpha * opactiy;
//     float dG_dx = gs_density * (-(cur_cov_inv.x * d_shift.x + cur_cov_inv.y * d_shift.y));
//     float dG_dy = gs_density * (-(cur_cov_inv.z * d_shift.y + cur_cov_inv.y * d_shift.x));
//     // 在反向传播的时候，我们需要把位置从2D图像反传回NDC坐标系下的2D位置
//     // 这一部分是在计算2D图像到2D-NDC图像空间的梯度
//     float dx_dx_ndc = 0.5f * img_w;
//     float dy_dy_ndc = 0.5f * img_h;

//     dL_dxy_shared[tid].x = skip ? 0.f : dL_dG * dG_dx * dx_dx_ndc;
//     dL_dxy_shared[tid].y = skip ? 0.f : dL_dG * dG_dy * dy_dy_ndc;
// }

// // 计算透明度梯度，并且保存在共享缓存
// __forceinline__ __device__ void get_cov2D_grad(
//     // 输入参数
//     int tid,                        // 当前线程在block内的索引
//     bool skip,                      // 是否跳过当前高斯点的梯度计算
//     float dL_dG,                    // 损失对高斯体密度的梯度
//     float gs_density,               // 当前像素点的高斯概率密度
//     float2 d_shift,                 // 当前2D高斯中心到像素的偏移量
//     // 输出参数
//     float3* dL_dcov2D_inv_shared    // 当前像素对每个高斯点颜色的梯度，保存在共享内存里
// )   
// {
//     dL_dcov2D_inv_shared[tid].x = skip ? 0.f : -0.5f * gs_density * d_shift.x * d_shift.x * dL_dG;
//     dL_dcov2D_inv_shared[tid].y = skip ? 0.f : -1.0f * gs_density * d_shift.x * d_shift.y * dL_dG;
//     dL_dcov2D_inv_shared[tid].z = skip ? 0.f : -0.5f * gs_density * d_shift.y * d_shift.y * dL_dG;
// }

// // 渲染核函数反向传播版本， __launch_bounds__(BLOCK_X * BLOCK_Y) 这个前缀告诉编译器该核函数的最大线程块大小
// // __restrict__ 是 C/C++（以及 CUDA）里一个指针限定符（qualifier）, 它告诉编译器
// // 这个指针是这个指针所指向内存的唯一入口，程序里不会通过其他指针访问这块内存。
// // 上面这个声明有助于内存优化，具体的细节可以自己查；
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
// )
// {
//     // 获取当前的block的索引ID
//     auto block = cg::this_thread_block();
//     // 获取当前线程在线程块内的唯一编号 tid
//     auto tid = block.thread_rank();
//     // 计算水平方向上需要多少个线程块（tile）覆盖图像宽度 img_w
//     // 这个除法是整数除法，自动向下取整
//     const uint32_t horizontal_blocks = (img_w + BLOCK_X - 1) / BLOCK_X;
//     // 计算当前线程块负责的左上角像素坐标，注意格式是 [X,Y]
//     // block.group_index().x 是当前线程块在 grid 中 x 轴的索引，block.group_index().y 同理
//     const uint2 pix_min = {block.group_index().x * BLOCK_X, block.group_index().y * BLOCK_Y};
//     // 计算当前线程块负责的右下角像素坐标，注意格式是 [X,Y]
//     // img_w 和 img_h 负责约束图片的边界
//     const uint2 pix_max = {min(pix_min.x + BLOCK_X, img_w), min(pix_min.y + BLOCK_Y , img_h)};
//     // 计算当前线程处理的是哪一颗图像坐标, 注意，这个过程没有约束像素值是否在有效渲染区域
//     // block.thread_index().x 是当前线程在 block 中 x 轴的索引，block.thread_index().y 同理
//     const uint2 pix = {pix_min.x + block.thread_index().x, pix_min.y + block.thread_index().y};
//     // 将坐标索引展平，展成一维索引坐标
//     const uint32_t pix_id = img_w * pix.y + pix.x;
//     // 转成浮点类型，方便后面的计算
//     const float2 pixf = {(float)pix.x, (float)pix.y};
//     // 检查当前的线程的像素是否在图像区域范围内，因为图片分辨率不一定能让block整除
//     // 超出图像边界就是false
//     const bool inside = (pix.x < img_w) && (pix.y < img_h);
//     // 从 ranges 数组中取出当前线程块负责处理的高斯点索引范围 range（uint2 类型，包含 x 和 y 两个值）
//     // block.group_index().x 是当前线程块在 grid 中 x 轴的索引，block.group_index().y 同理
//     uint2 range = ranges[block.group_index().y * horizontal_blocks + block.group_index().x];
//     // 标志位，表示是否完成渲染，如果不在图像区域内，表示渲染完成，可以理解为不计算
//     bool done = !inside;
//     // range.y - range.x表示当前tile要处理的高斯点的数量
//     int toDo = range.y - range.x;
//     // 计算需要多少批次（rounds）来完成这些高斯点的处理。
//     // 注意, 这个rounds在计算的东西是: 完成一个block渲染，需要多少轮数。
//     // 比如, 我一个block (tile) 大小是16X16像素，其中每个像素对应1个线程，就是256个线程，假设影响这个tile的高斯点有512个
//     // 这个 rounds 的作用就是让GPU每次算256个点对当前各自像素的影响，共需要几轮，如果是512，就需要512/256 = 2轮
//     // 说明：
//     // 在实际中，高斯点的数量往往远大于像素数量，所以每个block需要处理非常多的高斯点，而每个像素对应的线程也需计算所有这些高斯点对其自身的影响
//     // 那问题就是：每次让一个像素的线程处理多少个高斯点？不能一次全部处理完？
//     // 事实上，受限于block内部共享内存大小的限制，是没有办法一次全部处理完的，必然需要分批处理
//     // 那分批处理每次批次怎么定？这个有个常用的方案，就是和block对应的线程数量一致。GS代码中就是这样做的
//     // 底层执行的时候，代码会让每个线程搬运这些高斯点的数据进共享内存，如果是线程的整数倍，就可以很高效的进行搬运（每个线程搬运1个点）
//     // 处理的时候，是每搬运一批点，计算这些点对像素的影响，然后再释放掉，再搬运一批点进共享内存，以此循环
//     const int rounds = ((range.y - range.x + BLOCK_SIZE - 1) / BLOCK_SIZE);
//     // 该像素最后一个有效贡献的高斯点的索引
//     uint32_t contributor = toDo;
//     // in_n_contrib 每个像素在前向渲染时实际贡献的高斯点数，由前向渲染计算得到
//     const int last_contributor = inside ? in_n_contrib[pix_id] : 0;
//     // 拿取前向计算中的 T_final 数值，如果不是图像内的像素，该数据置为0
//     const float T_final = inside ? in_final_T[pix_id] : 0;
//     // 初始化高斯点透明度计算的几个缓存容器
//     float T = T_final;
//     float accum_rec[3] = {0.f};
//     float last_rgb[3] = {0.f};
//     float last_alpha = 0.f;

//     // 分配共享内存:用来缓存同一批次数据的输入
//     __shared__ uint32_t collected_id[BLOCK_SIZE];
//     __shared__ float2 collected_xy[BLOCK_SIZE];
//     __shared__ float3 collected_cov2D_inv[BLOCK_SIZE];
//     __shared__ float collected_opacity[BLOCK_SIZE];
//     __shared__ float collected_rgbs[3 * BLOCK_SIZE];
//     // 分配共享内存: 用来缓存同一批次数据的输出
//     __shared__ float2 dL_dxy_shared[BLOCK_SIZE];
//     __shared__ float3 dL_drgb_shared[BLOCK_SIZE];
//     __shared__ float dL_dopacity_shared[BLOCK_SIZE];
//     __shared__ float3 dL_dcov2D_inv_shared[BLOCK_SIZE];
//     __shared__ int skip_counter;

//     // 只有有效像素才会从外部传入的梯度数组读取值
//     // 初始化当前像素的梯度容器(损失函数 -> 图像/像素颜色)
//     float cur_dL_dI[3] = {0}; 
//     if (inside)
//     {   
//         // dL_dI 损失函数对每个像素颜色的梯度数组
//         // 这是三个通道
//         cur_dL_dI[0] = dL_dI[0 * img_h * img_w + pix_id];
//         cur_dL_dI[1] = dL_dI[1 * img_h * img_w + pix_id];
//         cur_dL_dI[2] = dL_dI[2 * img_h * img_w + pix_id];
//     }

//     // 循环处理所有的高斯点，根据rounds分批次进行
//     for (int i = 0; i < rounds; i++, toDo -= BLOCK_SIZE)
//     {
//         // 在 "分批处理" 机制里从全局内存加载当前批次的一批数据到共享内存，为后续快速访问做准备
//         // 计算当前线程要取第几个高斯点, 应该处理的全局索引（偏移量）在当前批次里的位置
//         int pts_idx_cur_round = i * BLOCK_SIZE + tid;
//         // 判断当前线程在全局数据中的索引是否越界
//         // range.x 代表影响当前这个block渲染的所有高斯点的起始位置，
//         // range.y 代表影响当前这个block渲染的所有高斯点的终点位置
//         // pts_idx_cur_round 计算的是相对 range.x 的增量索引        
//         if (range.x + pts_idx_cur_round < range.y)
//         {
//             // 注意这里是从后往前遍历, 因为 backward 是从前景到背景倒序回传梯度的。
//             const int coll_id = gaussian_values[range.y - pts_idx_cur_round - 1];
//             // 把数据拷贝到共享内存
//             collected_id[tid] = coll_id;
//             collected_xy[tid] = in_points_xy[coll_id];
//             collected_cov2D_inv[tid] = in_cov2D_inv[coll_id];
//             collected_opacity[tid] = in_opacity[coll_id];
//             collected_rgbs[0 * BLOCK_SIZE + tid] = in_rgb[coll_id * 3 + 0];
//             collected_rgbs[1 * BLOCK_SIZE + tid] = in_rgb[coll_id * 3 + 1];
//             collected_rgbs[2 * BLOCK_SIZE + tid] = in_rgb[coll_id * 3 + 2];
//         }

//         // block.sync() 让所有线程都等到批次数据加载完成，才能进入计算阶段
//         block.sync();
//         // 循环处理当前这一批的高斯点
//         for (int j = 0; j < min(BLOCK_SIZE, toDo); j++)
//         {
//             block.sync();
//             // 只有 tid==0 的线程初始化 skip_counter 为 0，用来统计在 block 内跳过的 Gaussian 数量
//             if (tid == 0)
//                 skip_counter = 0;
//             block.sync();
//             // 表示当前 Gaussian 是否应该被跳过，不参与梯度计算
//             // 如果已经渲染完毕，才跳过
//             bool skip = done;
//             // 当前处理的 Gaussian 在该像素的顺序索引，从后往前遍历
//             // contributor 是 range.y - range.x, 每次过这个循环意味着要处理下一个点
//             contributor = done ? contributor : contributor - 1;
//             // 如果当前 contributor 的顺序超过了 last_contributor（forward 计算中最后影响该像素的 Gaussian），就跳过（skip）
//             skip |= contributor >= last_contributor;
            
//             // 拿当前高斯点投影回2D的坐标
//             const float2 xy = collected_xy[j];
//             // 计算偏移量
//             const float2 d = {xy.x - pixf.x, xy.y - pixf.y};
//             // 读取协方差
//             const float3 cur_cov_inv = collected_cov2D_inv[j];
//             // 读取透明度
//             const float cur_o = collected_opacity[j];
//             // 计算当前像素位置相对高斯中心的二维高斯分布指数部分
//             // 对应3D-GS论文中高斯的指数部分
//             const float power = -0.5f * (cur_cov_inv.x * d.x * d.x + cur_cov_inv.z * d.y * d.y) - cur_cov_inv.y * d.x * d.y;
//             // 当 power > 0.0f 时，指数会大于 1，这在高斯概率分布里是不可能的（中心点才是最大值 1）
//             // 直接跳过该点 
//             skip |= power > 0.0f;
            
//             // 计算当前高斯球对该像素的遮挡贡献，对应高斯论文中公式2的alpha
//             // exp(power)是2D高斯的公式
//             // 因为power是个计算出来的常数，所以2D高斯公式此时也变成了常数，表示该高斯点对当前像素的概率密度；
//             // 这个概率密度决定了当前高斯球对该像素的贡献程度，距离渲染像素越远，概率密度越低，距离越近，概率密度越高；
//             // 高斯球自己有个不透明度，这个不透明度更多了感觉类似于一个调整系数，调整概率密度的缩放比率，让其适应体渲染公式；
//             // 这两个相乘，表示最终的透明度
//             // 最大取 0.99
//             // 注意：这部分的计算直接替代了NeRF中体密度*采样距离的部分计算alpha明显算力小了很多，可能是快的原因
// 			const float G = exp(power);
// 			const float alpha = min(0.99f, cur_o * G);
//             skip |= alpha < 1.0f / 255.0f;
            
//             // 是 CUDA 提供的 原子加法操作，用来保证多个线程同时对同一个变量进行加法时不会产生竞态条件；
//             // skip_counter 用于统计当前 block 内被跳过的 Gaussian 数量；
//             if (skip)
//                 atomicAdd(&skip_counter, 1);         
//             block.sync();
            
//             // 如果整个 block 内的所有线程都要 skip（跳过），直接 跳过本轮循环，不再计算这个 Gaussian 的梯度。
//             if (skip_counter == BLOCK_SIZE)
//                 continue;

//             // 当前 Loss 对 alpha（透明度）的梯度累积值
//             float dL_dalpha = 0.0f;
//             // 当前 Loss 对 Gaussian 体密度的梯度值
//             float dL_dG = 0.0f;
//             // 当前 Gaussian 在全局数组中的索引
//             const int global_id = collected_id[j];

//             // 更新透明度累计值 T（从后向前累积的透射率）
//             // 如果 skip，T 不变；否则根据 alpha 更新透射率：T_new = T_old / (1 - alpha)
//             T = skip ? T : T / (1.f - alpha);
            
//             //////////////// 计算损失函数对颜色的梯度 /////////////////
//             //////////////// 计算损失函数对颜色的梯度 /////////////////
//             //////////////// 计算损失函数对颜色的梯度 /////////////////
//             // 计算颜色 RGB 的梯度
//             // cur_dL_dI 从损失函数计算过来的，当前线程对应像素的梯度
//             get_rgb_grad(tid, skip, cur_dL_dI, alpha, T, 
//                         // 这项是输出变量
//                         dL_drgb_shared);
            
//             //////////////// 计算损失函数对高斯球透明度的梯度 /////////////////
//             //////////////// 计算损失函数对高斯球透明度的梯度 /////////////////
//             //////////////// 计算损失函数对高斯球透明度的梯度 /////////////////
//             float cur_rgb[3] = {collected_rgbs[0 * BLOCK_SIZE + j],
//                                 collected_rgbs[1 * BLOCK_SIZE + j],
//                                 collected_rgbs[2 * BLOCK_SIZE + j]};                    
//             // 计算透明度梯度，并且保存在共享缓存
//             get_opacity_grad(tid, skip, cur_dL_dI, cur_rgb, bg_color, accum_rec, T, T_final, 
//                             G, alpha, last_rgb, last_alpha,
//                             // 这俩是输出变量 
//                             dL_dalpha, dL_dopacity_shared);

//             //////////////// 计算损失函数对高斯位置的梯度 /////////////////
//             //////////////// 计算损失函数对高斯位置的梯度 /////////////////
//             //////////////// 计算损失函数对高斯位置的梯度 /////////////////
//             get_xy_grad(tid, skip, dL_dalpha, cur_o, G, img_h, img_w, d, cur_cov_inv, 
//                         // 这项是输出变量
//                         dL_dG, dL_dxy_shared); 
            
//             //////////////// 计算损失函数对协方差的梯度 /////////////////
//             //////////////// 计算损失函数对协方差的梯度 /////////////////
//             //////////////// 计算损失函数对协方差的梯度 /////////////////
//             get_cov2D_grad(tid, skip, dL_dG, G, d, dL_dcov2D_inv_shared);
            
//             // 对每个共享内存数组进行归约求和
//             render_cuda_reduce_sum(block,
//                 dL_dxy_shared,
//                 dL_dcov2D_inv_shared,
//                 dL_dopacity_shared,
//                 dL_drgb_shared);
            
//             if (tid == 0) 
//             {
//                 // 如果是第0号线程，把归约后的结果写回全局内存，规约后数据缓存在[0]位置
//                 float2 dL_dxy_acc = dL_dxy_shared[0];
//                 float3 dL_drgb_acc = dL_drgb_shared[0];
//                 float dL_dopacity_acc = dL_dopacity_shared[0];
//                 float3 dL_dconic2D_acc = dL_dcov2D_inv_shared[0];
                
//                 atomicAdd(&dL_dxy[global_id].x, dL_dxy_acc.x);
//                 atomicAdd(&dL_dxy[global_id].y, dL_dxy_acc.y);
//                 atomicAdd(&dL_dcov2D_inv[global_id].x, dL_dconic2D_acc.x);
//                 atomicAdd(&dL_dcov2D_inv[global_id].y, dL_dconic2D_acc.y);
//                 atomicAdd(&dL_dcov2D_inv[global_id].z, dL_dconic2D_acc.z);
//                 atomicAdd(&dL_dopacity[global_id], dL_dopacity_acc);
//                 atomicAdd(&dL_drgb[global_id * 3 + 0], dL_drgb_acc.x);
//                 atomicAdd(&dL_drgb[global_id * 3 + 1], dL_drgb_acc.y);
//                 atomicAdd(&dL_drgb[global_id * 3 + 2], dL_drgb_acc.z);
//             }            

//         }
//     }
// }
