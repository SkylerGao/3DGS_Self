#pragma once
#include <stdio.h>
#define GLM_FORCE_CUDA
#include <glm/glm.hpp>

// 计算 44 @ 44 矩阵，注意和原版高斯使用的不一样，这里改成了正常的计算顺序，不是转置；
// 设备函数，将世界坐标系的空间点投影回相机坐标系
// 内联函数，执行时复制函数到执行位置，减少调用，提升计算效率(GPU中调用函数成本很高)
// 注意，这个函数有改动，是正常的矩阵相乘，没有转置
__forceinline__ __device__ float4 transformPoint4x4(const float4& p, const float* matrix)
{   
    // 最后一行默认是乘以1，变成其次坐标
    float4 transformed = {
        matrix[0] * p.x + matrix[1] * p.y + matrix[2] * p.z + matrix[3] * p.w,
        matrix[4] * p.x + matrix[5] * p.y + matrix[6] * p.z + matrix[7] * p.w,
        matrix[8] * p.x + matrix[9] * p.y + matrix[10] * p.z + matrix[11] * p.w,
        matrix[12] * p.x + matrix[13] * p.y + matrix[14] * p.z + matrix[15] * p.w
    };
    return transformed;
}

// 计算高斯球的3D协方差
// 设备函数，计算协方差，将尺度和旋转属性转换为协方差矩阵
__device__ void compute_cov_3D(const glm::vec3 scale, const glm::vec4 rot, float* cov3D)
{
    // 创建尺度矩阵, glm::mat3(1.0f) 表示创建一个对角线都是 1.0 的对角矩阵
    // 注意，和GLM库的mat3和我们常用的Pytorch矩阵是转置关系，但是因为是对角线，所以两者等价；
    glm::mat3 S = glm::mat3(1.0f);
    S[0][0] = scale.x;
    S[1][1] = scale.y;
    S[2][2] = scale.z;
    
    // 计算旋转矩阵
    glm::vec4 q = rot;// / glm::length(rot);
    float r = q.x;
    float x = q.y;
    float y = q.z;
    float z = q.w;

    // Compute rotation matrix from quaternion
    glm::mat3 R = glm::mat3(
        1.f - 2.f * (y * y + z * z), 2.f * (x * y - r * z), 2.f * (x * z + r * y),
        2.f * (x * y + r * z), 1.f - 2.f * (x * x + z * z), 2.f * (y * z - r * x),
        2.f * (x * z - r * y), 2.f * (y * z + r * x), 1.f - 2.f * (x * x + y * y)
    );

    glm::mat3 M = S * R;

    // Compute 3D world covariance matrix Sigma
    glm::mat3 Sigma = glm::transpose(M) * M;

    // Covariance is symmetric, only store upper right
    cov3D[0] = Sigma[0][0];
    cov3D[1] = Sigma[0][1];
    cov3D[2] = Sigma[0][2];
    cov3D[3] = Sigma[1][1];
    cov3D[4] = Sigma[1][2];
    cov3D[5] = Sigma[2][2];
}

//计算当前点云对应的高斯球投影到归一化单位图像平面的2D协方差
// 设备函数，计算3D高斯的协方差矩阵通过相机投影和视图变换映射成2D屏幕空间中的协方差矩阵
// 注意，这里有计算跟原版高斯不一样，fovx和fovy(需要使用弧度)在原版输入数据是tan_fovx和tan_fovy，
// 并且在原版高斯上面两个tan输入的数据其实是tan(fovx/2)和tan(fovy/2)
__device__ float3 compute_cov_2D(
    const float3& point_xyz, 
    float focal_x, 
    float focal_y, 
    float fovx, 
    float fovy, 
    const float* cov3D, 
    const float* w2c)
{
    // 将世界坐标变换到摄像机空间
    float4 point_xyz_hom = {point_xyz.x, point_xyz.y, point_xyz.z, 1.0};
    float4 pos_in_cam_hom = transformPoint4x4(point_xyz_hom, w2c);
    // 其次坐标归一化
    float p_w = 1.0f / (pos_in_cam_hom.w + 0.0000001f);
    float3 pos_in_cam = { pos_in_cam_hom.x * p_w, pos_in_cam_hom.y * p_w, pos_in_cam_hom.z * p_w };

    // 投影方向的归一化比值计算，注意，这部分本质是在计算相机坐标系中的点投影到归一化图像平面的xy坐标；
    const float txtz = pos_in_cam.x / pos_in_cam.z;
    const float tytz = pos_in_cam.y / pos_in_cam.z;

    // 相机视锥体范围限制计算，归一化图像平面坐标的左右边界是[-tan(fovx/2), tan(fovx/2)]
    // 上下边界同理，不理解自己去查查归一化图像平面的定义；
    // 这里 1.3 是个缓冲范围，把可投影区域稍微扩大一点点（为了让一些边缘高斯也能有机会投影）
    const float limx = 1.3f * tanf(fovx/2);
    const float limy = 1.3f * tanf(fovy/2);
    
    // 边界裁剪与反归一化还原，min(limx, max(-limx, txtz)) 这部分 是约束空间点在视野范围内（扩展1.3倍的归一化图像平面内）
    // pos_in_cam.z是把归一化图像内的点投影回相机坐标系
    pos_in_cam.x = min(limx, max(-limx, txtz)) * pos_in_cam.z;
	pos_in_cam.y = min(limy, max(-limy, tytz)) * pos_in_cam.z;

    // 构造雅可比矩阵，论文中公式5里的J
    glm::mat3 J = glm::mat3(
        focal_x / pos_in_cam.z, 0.0f, -(focal_x * pos_in_cam.x) / (pos_in_cam.z * pos_in_cam.z),
        0.0f, focal_y / pos_in_cam.z, -(focal_y * pos_in_cam.y) / (pos_in_cam.z * pos_in_cam.z),
        0.0f, 0.0f, 0.0f
    );

    // 论文中公式5里的W
    glm::mat3 W = glm::mat3(
        w2c[0], w2c[1], w2c[2],
        w2c[4], w2c[5], w2c[6],
        w2c[8], w2c[9], w2c[10]);

    // 乘积
    glm::mat3 T = W * J;
    // 恢复协方差矩阵的完整形式
    glm::mat3 Vrk = glm::mat3(
        cov3D[0], cov3D[1], cov3D[2],
        cov3D[1], cov3D[3], cov3D[4],
        cov3D[2], cov3D[4], cov3D[5]
    );

    auto idx = cg::this_grid().thread_rank();
    
    // 完整的公式5, 将空间高斯球的3D协方差转换到了2D图像平面；
    glm::mat3 cov = glm::transpose(T) * glm::transpose(Vrk) * T;

    // 二维协方差矩阵同样也是对称整，尺寸为 [2X2]，与3D协方差一样（保存了6个值），我们只需要保存3个值就可以了
    // 加 0.3 是因为在 EWA 中做了一个低通滤波，具体因为啥不是很懂；一定要去看看EWA Splatting;
    cov[0][0] += 0.3f;
    cov[1][1] += 0.3f;
    
    return {float(cov[0][0]), float(cov[0][1]), float(cov[1][1])};

}