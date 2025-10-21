#include <stdio.h>
#include <iostream>

#include <cooperative_groups.h>
// 这是 CUDA 提供的一个命名空间，里面定义了很多用于线程协作的高级 API
// .h只能用gcc编译，这个得让他去NVCC
namespace cg = cooperative_groups;

#include "rgb_from_shs.cuh"

// 将球谐函数参数转换成RGB信息
__global__ void Trans_RGB_from_SHs(
    /////////////// 输入数据 ///////////////
    uint32_t numb_gs,
    uint32_t in_deg, 
    const float* in_gs_xyz, 
    const float* in_cm_ori, 
    const float* in_gs_shs,
    /////////////// 输出数据 ///////////////
    bool*  ot_gs_clp,
    float* ot_gs_rgb
)
{
    // 获取当前线程的ID，等价于之前学习的全局ID计算方式，核函数表示每个线程的计算，这些计算是并行的
    auto idx = cg::this_grid().thread_rank();
    // 非常重要
    // 【坑爹逻辑3，DEBUG耗时1天】
    if (idx >= numb_gs) return;
    // 转换数据类型
    glm::vec3* pos_ptr = (glm::vec3*) in_gs_xyz;
    glm::vec3  cur_pts = pos_ptr[idx];
    // 转换数据类型
    glm::vec3* ori_ptr = (glm::vec3*) in_cm_ori;
    glm::vec3 cam_dir = cur_pts - ori_ptr[0];
    cam_dir = cam_dir / glm::length(cam_dir);
    // 转换数据类型
    glm::vec3* sh = ((glm::vec3*)in_gs_shs) + idx * 16;
    glm::vec3 result = SH_C0 * sh[0];

    if (in_deg > 0)
    {
        float x = cam_dir.x;
        float y = cam_dir.y;
        float z = cam_dir.z;
        result = result - SH_C1 * y * sh[1] + SH_C1 * z * sh[2] - SH_C1 * x * sh[3];

        if (in_deg > 1)
        {
            float xx = x * x, yy = y * y, zz = z * z;
            float xy = x * y, yz = y * z, xz = x * z;
            result = result +
                SH_C2[0] * xy * sh[4] +
                SH_C2[1] * yz * sh[5] +
                SH_C2[2] * (2.0f * zz - xx - yy) * sh[6] +
                SH_C2[3] * xz * sh[7] +
                SH_C2[4] * (xx - yy) * sh[8];

            if (in_deg > 2)
            {
                result = result +
                    SH_C3[0] * y * (3.0f * xx - yy) * sh[9] +
                    SH_C3[1] * xy * z * sh[10] +
                    SH_C3[2] * y * (4.0f * zz - xx - yy) * sh[11] +
                    SH_C3[3] * z * (2.0f * zz - 3.0f * xx - 3.0f * yy) * sh[12] +
                    SH_C3[4] * x * (4.0f * zz - xx - yy) * sh[13] + 
                    SH_C3[5] * z * (xx - yy) * sh[14] +
                    SH_C3[6] * x * (xx - 3.0f * yy) * sh[15];
            }
        }
    }

    result += 0.5f;

    // RGB colors are clamped to positive values. If values are
    // clamped, we need to keep track of this for the backward pass.
    ot_gs_clp[3 * idx + 0] = (result.x < 0);
    ot_gs_clp[3 * idx + 1] = (result.y < 0);
    ot_gs_clp[3 * idx + 2] = (result.z < 0);

    ot_gs_rgb[idx * 3 + 0] = fmaxf(result.x, 0.0f);
    ot_gs_rgb[idx * 3 + 1] = fmaxf(result.y, 0.0f);
    ot_gs_rgb[idx * 3 + 2] = fmaxf(result.z, 0.0f);

    // if (idx == 0)
    // {
    //     printf("\n【in_deg】 %u\n", in_deg);
    //     printf("\n【cur_pts】 x %f y %f z %f\n", cur_pts.x, cur_pts.y, cur_pts.z);
    //     printf("\n【in_cam_ori】 x %f y %f z %f\n", in_cam_ori->x, in_cam_ori->y, in_cam_ori->z);
    //     printf("\n【in_shs_1】 r %f g %f b %f\n", sh[0].x, sh[0].y, sh[0].z);

    //     printf("\n【out_clamped】 a %d b %d c %d\n", out_clamped[3 * idx + 0], out_clamped[3 * idx + 1], out_clamped[3 * idx + 2]);
    //     printf("\n【out_rgb】 a %f b %f c %f\n", out_rgb[idx * 3 + 0], out_rgb[idx * 3 + 1], out_rgb[idx * 3 + 2]);
    // }

}