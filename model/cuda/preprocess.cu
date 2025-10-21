#include <stdio.h>
#include <iostream>
#include <cooperative_groups.h>
#include <inttypes.h> 
// 这是 CUDA 提供的一个命名空间，里面定义了很多用于线程协作的高级 API
// .h只能用gcc编译，这个得让他去NVCC
namespace cg = cooperative_groups;

#include "preprocess.h"
#include "math_tools.cuh"
#include "config_cuda.cuh"

// 设备函数，用来判断当前GS点是否在视锥剪裁空间范围内；
// 简单版本，只判断是否在相机前方；
// 根据代码，这个版本已经够用了，因为后面的投影回2D归一化图像平面的时候会强制进行坐标约束
// 个人思考：如果继续完善这个代码，变成严格的视锥提，会提高训练收敛的速度，后续可以试试
__forceinline__ __device__ bool in_frustum_easy(
    int idx, // 当前线程的编号
    const float* points_xyz,    // 高斯的中心位置数组（大小为 N×3 的连续内存）
    const float* w2c,           // 视图矩阵数指针，指向一个包含尺寸为[4*4]的一维区域，w2c 矩阵；
    float3& pos_in_cam          // 输出参数：相机坐标系中的坐标
)         
{   
    // means3D是一块连续的内存，数据需要展平一维索引
    // 获取当前的位置
    float4 position_gs = {points_xyz[3 * idx], points_xyz[3 * idx + 1], points_xyz[3 * idx + 2], 1.0};
    // 将世界坐标变换到摄像机空间
    float4 pos_in_cam_hom = transformPoint4x4(position_gs, w2c);
    //其次坐标归一化
    float p_w = 1.0f / (pos_in_cam_hom.w + 0.0000001f);
    pos_in_cam = { pos_in_cam_hom.x * p_w, pos_in_cam_hom.y * p_w, pos_in_cam_hom.z * p_w };
    
    // if (idx == 0)
    // {
    //     printf("\n【frustum】 x%f y%f z%f\n" , pos_in_cam.x, pos_in_cam.y, pos_in_cam.z);
    // }

    // 通常情况下 p_view.z < 0 表示在相机的后方，这里取了一个保守阈值
    if (pos_in_cam.z <= 0.2f)
    {
        return false;
    }
    return true;
}

// 设备函数，从NDC投影到像素坐标，丢弃Z，直接splat；
// 内联函数，执行时候复制到执行位置；
__forceinline__ __device__ float ndc2pixel(float ndc, float img_size)
{
    return ((ndc + 1.0) * img_size - 1.0) * 0.5;
}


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
)
{
    // 获取当前线程的ID, 并进行越界判定, 注意数据的转换, idx 是 ull；
    auto idx = cg::this_grid().thread_rank();
    if (idx >= numb_gs) return;

    // 判定当前线程选中的空间点是否在相机视锥里，这里用的是简化版本，没有计算完整的视锥，只用了相机前方这个判定条件；
    float3  pos_in_cam = {0., 0., 0.,};
    float3* ot_gs_ptr = (float3*) ot_gs_xyz; //float3 默认12字节, 对齐 4 字节
    if (!in_frustum_easy(idx, in_gs_xyz, in_cm_w2c, pos_in_cam)) return;
    // 保存数据
    ot_gs_ptr[idx] = pos_in_cam;

    // 定义一个指针，这个指针指向当前高斯球对应的协方差数据
    float* cov_ptr;
    glm::vec3* scl_ptr = (glm::vec3*) in_gs_scl; //GLM 默认 vec3 12字节, 对齐 4 字节
    glm::vec4* rot_ptr = (glm::vec4*) in_gs_rot;
    // 指针指向当前高斯点的协方差数据
    cov_ptr = ot_gs_cov + idx * 6;
    compute_cov_3D(scl_ptr[idx], rot_ptr[idx], cov_ptr);

    // 根据 3D协方差计算2D协方差
    float3* gs_ptr = (float3*) in_gs_xyz;
	float3 cur_pts = gs_ptr[idx];
    // 计算焦距
    float focal_x = static_cast<float>(img_w) / (2*tanf(fovx/2));
    float focal_y = static_cast<float>(img_h) / (2*tanf(fovy/2));
    
    // 根据当前的点，将3D协方差投影回2D归一化图像平面
    float3 cov2D = compute_cov_2D(cur_pts, focal_x, focal_y, fovx, fovy, cov_ptr, in_cm_w2c);
    // 对协方差矩阵计算逆矩阵, 后面EWA算法要用到这个逆矩阵
    // 先计算行列式，如果行列式为0，表示协方差矩阵不可逆，二维矩阵行列式对角线乘法计算；
    float det = (cov2D.x * cov2D.z - cov2D.y * cov2D.y);

    // 行列式等于0，意味着当前这个GS球退化成了点，或者直线，已经不可用了，需要抛弃；
    if (det == 0.0f) return;
    // 这里面有一个二维矩阵矩阵逆矩阵的通用计算公式，跟元素和行列式相关
    // 协方差矩阵的逆矩阵依然对称，为了节省内存，依然只存储3个变量就行，对应矩阵元素的顺序是：
    // [0,0], [0, 1]([1, 0]), [1, 1], cov2D_inv 原版高斯中称为 conic，这与二次型曲线有关
    float det_inv = 1.f / det;
    float3 conic = {cov2D.z * det_inv, -cov2D.y * det_inv, cov2D.x * det_inv};
    
    // 估算二维高斯在归一化图像平面上的覆盖范围，并生成一个最大半径；
    // 2D协方差矩阵的两个特征值表示2D椭圆的方差，开根号表示椭圆的两个半轴长度；
    // 计算二维协方差矩阵的特征值, 二维方阵协方差计算等价于解一元二次方程，有通用求根计算公式；
    // lambda1, lambda2 就是用求根公式解出来的两个特征值
    float mid = 0.5f * (cov2D.x + cov2D.z);
    // max(0.1f, mid * mid - det) 防止数值不稳定
    float lambda1 = mid + sqrt(max(0.1f, mid * mid - det)); // 计算一元二次方程根的公式
    float lambda2 = mid - sqrt(max(0.1f, mid * mid - det)); // 计算一元二次方程根的公式

    // 用3倍长轴距离，控制影响像素的范围，并且向上取整
    // 这个距离是在归一化图像平面的物理距离半径
    int my_radius = ceil(3.f * sqrt(max(lambda1, lambda2)));
    
    // 将空间点投影回NDC空间，获取NDC空间的的位置, 世界->相机->NDC
    float4 cur_pts_hom = {cur_pts.x, cur_pts.y, cur_pts.z, 1.0};
    float4 pos_in_cam_hom = transformPoint4x4(cur_pts_hom, in_cm_w2c); // 世界 -> 相机
    float4 pos_in_ndc_hom = transformPoint4x4(pos_in_cam_hom, in_cm_prj); // 世界 -> 相机
    float p_w = 1.0f / (pos_in_ndc_hom.w + 0.0000001f);
    float3 pos_in_ndc = {pos_in_ndc_hom.x * p_w, pos_in_ndc_hom.y * p_w, pos_in_ndc_hom.z * p_w };
    
    // 将NDC空间内，高斯的中心点的数据splat到图像坐标系
    float2 point_pixel = {ndc2pixel(pos_in_ndc.x, img_w), ndc2pixel(pos_in_ndc.y, img_h)};
    // 获取GPU渲染图片过程时候定义的grid数量，CUDA的基础概念，不懂的自己查
    dim3 render_grid = CudaConfig::obtain_render_grid(img_w, img_h);
    uint2 rect_min, rect_max;

    // 注意，point_pixel 是把NDC [-1, 1] 空间平面转成图像，和归一化图像平面尺寸是物理对应的
    // 所以可以沿用 my_radius 半径作为判断依据
    get_rect(point_pixel, my_radius, rect_min, rect_max, render_grid);

    // 注意，这个计算的是当前这个高斯覆盖了多少个BLOCK，因为getRect有向上取整，
    // 即使只影响了一个BLOCK，最终相减都等于1，如果等于0，意味着不占据任何区域；
    if ((rect_max.x - rect_min.x) * (rect_max.y - rect_min.y) == 0)
        return;

    // 保存信息, 2D椭球的影响半径
    ot_gs_rad[idx] = static_cast<uint32_t>(my_radius);
    // ot_gs_rad[idx] = my_radius;
    // 高斯球距离图像平面的深度
    ot_gs_dep[idx] = pos_in_cam.z;
    // 高斯球透明度赋值
    ot_gs_opa[idx] = in_gs_opa[idx];
    // 点云的像素投影点
    float2* pxy_ptr = (float2*) ot_gs_pxy;
    pxy_ptr[idx] = point_pixel;
    // 2D协方差逆矩阵
    float3* cic_ptr = (float3*) ot_gs_cic;
    cic_ptr[idx] = conic;
    
    // 这里澄清一些概念, grid和block, 如前面调用过的 render_grid 是GPU定义CUDA时候使用的概念，是硬件定义线程用的，和算法无关
    // tile 是图像上的概念，与硬件无关，表示图像的区域网格，类似于把图像切分成很多patch，每个patch就是tile
    // 那具体 patch 要怎么切？按照grid网格，比如16X16切割，如果图像分辨率是16X16，那每个tile就是1X1
    // 如果图像分辨率是160X160，每个tile就是10X10的patch区域。而BLOCK可以等效理解为patch，所以前面计算get_rect的时候用到了block的概念，完全可以等效patch理解代替。
    // 总结一句话: grid表示图像要怎么样切分成多个patch, patch概念上 = block = tiles，可以统一这样理解，但是在不同情境叫法不一样
    // 影响了多少个tile\patch\BLOCK
    ot_tl_nub[idx] = (rect_max.y - rect_min.y) * (rect_max.x - rect_min.x);
};
