import torch
import math
import torch.nn as nn

from dataclasses import dataclass
from typing import Optional

# 定义迭训练或测试过程中代器可以迭代的最小数据类型, 代表某一个相机视角下需要提供的数据
# 这里面的数据在后面3D-GS训练都会用到
# 注意 @dataclass 的定义与函数的变量定义相同, 有默认值的变量需要放在无默认值变量之后定义
@dataclass
class cam_single:
    ###################################### debug或者可视化染需要的变量 ####################################
    # c2w 矩阵, 用作可视化时候的映射, 具有真实尺度，不参与GS计算
    c2w_gt: torch.Tensor
    # w2c 矩阵, 用作可视化时候的映射, 具有真实尺度，有PCA情况下不参与GS计算
    # 不使用PCA情况下参与计算
    w2c_gt: torch.Tensor
    ###################################### 正常GS渲染需要的变量 ####################################
    # 当前视角对应图片的ID, 用作索引或者debug确认信息
    uid: int
    # 透视投影矩阵, 从相机坐标系到NDC坐标系映射 [4, 4]
    proj_4x4: torch.Tensor        
    # 水平和垂直视场角, 用作成像的渲染计算
    fovx: float
    fovy: float
    # 图片的长宽, 用作成像的渲染计算
    img_h: int
    img_w: int
    # 场景的远近约束, 用作透视投影时候的计算
    near: float
    far: float
    # 真值图片的tensor, 计算损失 [3, H, W]
    img_gt: torch.Tensor
    # c2w 经过PCA后矩阵, 用作可视化时候的映射 [4, 4], 注意类型注解
    # 如果不用PCA, 该项为None
    c2w_pca_gt: Optional[torch.Tensor] = None
    # w2c 经过PCA后矩阵, 用作3D-GS各种投影操作的映射计算[4, 4]
    # 如果不用PCA, 该项为None
    w2c_pca_gt: Optional[torch.Tensor] = None

    ###################################### 位姿学习功能使用的变量 ####################################
    # 当前相机在se(3)空间的可学习的旋转位姿参数, 如果是None表示不学习相机旋转位姿
    # 如果不学相机旋转, 该项为None
    se3_rot: Optional[torch.Tensor] = None
    # 当前相机在se(3)空间的可学习的平移位姿参数, 如果是None表示不学习相机平移位姿
    # 如果不学相机平移, 该项为None
    se3_trans: Optional[torch.Tensor] = None
    # 当前相机的初始化c2w噪声位姿, 适用于对初始位姿添加噪声, 然后进行优化校准的情况, 不学习位姿情况下为None
    # 如果使用PCA, 这个噪声是基于PCA相机位姿添加的, 如果不用PCA, 这个噪声是根据c2w_gt添加的
    c2w_noise: Optional[torch.Tensor] = None
    # 当前相机的初始化w2c噪声位姿, 适用于对初始位姿添加噪声, 然后进行优化校准的情况, 不学习位姿情况下为None
    w2c_noise: Optional[torch.Tensor] = None

# 将读取完毕的数据集包重新组织, 变成和原始3D-GS中相同格式的camera迭代包, 用于后续的训练
# 每个相机分别对应一个 cam_view 的结构体, 里面是当前图片后续计算需要的全部数据
class Camera(object):
    def __init__(self, dataset_package, system_info):
        self.system_info = system_info
        # 场景数据
        self.near = self.system_info["near"]
        self.far  = self.system_info["far"]
        # 是否学习旋转和平移
        self.learn_rot = self.system_info["learn_rot"]
        self.learn_trans = self.system_info["learn_trans"]
        # 是否初始化相机位姿时候添加噪声
        self.noise_rot = self.system_info["noise_rot"]
        self.noise_trans = self.system_info["noise_trans"]
        # 添加噪声的具体尺度
        self.scale_noise_rot = self.system_info["scale_noise_rot"]
        self.scale_noise_trans = self.system_info["scale_noise_trans"]
        # 是否使用PCA, 影响噪声基于那个c2w进行添加
        self.use_pca = self.system_info['use_pca']
        # 打包传递过来的数据包
        self.train_cam = self.pack_dataset_train(dataset_package.train_data)
        self.val_cam   = self.pack_dataset_test(dataset_package.val_data)
        self.test_cam  = self.pack_dataset_test(dataset_package.test_data)
        # 训练需要的视角数量
        self.train_numb = len(self.train_cam)
        self.val_numb   = len(self.val_cam)
        self.test_numb  = len(self.test_cam)

    # 打包函数, 输入是从数据集中读取的 train 字典数据包
    def pack_dataset_train(self, pack_data):
        ready_for_train = []
        # 一共有多少个训练相机
        cam_numb = pack_data["numb"]
        # 处理可学习旋转
        if self.learn_rot:
            self.se3_rot = nn.Parameter(torch.zeros([3], dtype=torch.float32), requires_grad=True)
        else:
            self.se3_rot = None
        # 处理可学习平移
        if self.learn_trans:
            self.se3_trans = nn.Parameter(torch.zeros([3], dtype=torch.float32), requires_grad=True)
        else:
            self.se3_trans = None
        # 为相机位姿添加噪声数据
        if self.noise_rot or self.noise_trans:
            # 如果是PCA, 基于PCA添加噪声, 否则基于数据集中的真值添加噪声
            if self.use_pca:
                base_c2w = pack_data["c2w_pca_gt"]
            else:
                base_c2w = pack_data["c2w"]
            # 约束噪声的范围
            if self.noise_rot:
                scale_rot = self.scale_noise_rot
            else:
                scale_rot = None
            if self.noise_trans:
                scale_trans = self.scale_noise_trans
            else:
                scale_trans = None        
            # 添加噪声
            se3_noise = self.get_noise_se3(cam_numb, scale_trans, scale_rot)
        else:
            se3_noise = [None for ii in range(cam_numb)]
            
        # 封装数据
        for ii in range(cam_numb):
            dict_for_iter = {}
            dict_for_iter["uid"] = pack_data["uid"][ii]
            # PCA相机位姿
            dict_for_iter["c2w_pca_gt"] = pack_data["c2w_pca_gt"][ii]
            dict_for_iter["w2c_pca_gt"] = pack_data["w2c_pca_gt"][ii]
            # 真值相机位姿
            dict_for_iter["c2w_gt"] = pack_data["c2w"][ii]
            dict_for_iter["w2c_gt"] = torch.linalg.inv(pack_data["c2w"][ii])
            # 其他数据
            dict_for_iter["fovx"] = pack_data["fovx"][ii]
            dict_for_iter["fovy"] = pack_data["fovy"][ii]
            dict_for_iter["img_h"] = pack_data["img_h"]
            dict_for_iter["img_w"] = pack_data["img_w"]
            dict_for_iter["near"] = self.near
            dict_for_iter["far"] = self.far
            dict_for_iter["img_gt"] = pack_data["rgb_img"][ii]
            # 计算透视投影矩阵 [4, 4]
            proj_mat = self.get_projection_mat(self.near, self.far, pack_data["fovx"][ii], pack_data["fovy"][ii])
            dict_for_iter["proj_4x4"] = proj_mat
            # 可学习参数的初始化
            dict_for_iter["se3_rot"] = self.se3_rot
            dict_for_iter["se3_trans"] = self.se3_trans
            # 噪声相机位姿 [4, 4]
            if se3_noise[ii] is None:
                dict_for_iter["c2w_noise"] = None
                dict_for_iter["w2c_noise"] = None
            else:
                # 为原始位姿添加噪声
                # 实例方法调用类内类方法可以用self启动，系统会自动传入当前类
                c2w_noise = self.SE3_exp(se3_noise[ii]) @ base_c2w[ii]
                w2c_noise = torch.linalg.inv(c2w_noise)
                dict_for_iter["c2w_noise"] = c2w_noise
                dict_for_iter["w2c_noise"] = w2c_noise
            # 准备好所有数据后, 封装成结构体
            # 注意, 需要使用解包操作**, 否则会被认为是1个参数
            cur_cam = cam_single(**dict_for_iter)
            # 添加到训练列表
            ready_for_train += [cur_cam]

        return ready_for_train

    # 打包函数, 输入是测试和验证数据, 不进行训练
    def pack_dataset_test(self, pack_data):
        ready_for_test = []
        # 一共有多少个训练相机
        cam_numb = pack_data["numb"]
        # 处理可学习旋转
        se3_rot = [None for ii in range(cam_numb)]
        # 处理可学习平移
        se3_trans = [None for ii in range(cam_numb)]
            
        # 封装数据
        for ii in range(cam_numb):
            dict_for_iter = {}
            dict_for_iter["uid"] = pack_data["uid"][ii]
            # PCA相机位姿
            dict_for_iter["c2w_pca_gt"] = pack_data["c2w_pca_gt"][ii]
            dict_for_iter["w2c_pca_gt"] = pack_data["w2c_pca_gt"][ii]
            # 真值相机位姿
            dict_for_iter["c2w_gt"] = pack_data["c2w"][ii]
            dict_for_iter["w2c_gt"] = torch.linalg.inv(pack_data["c2w"][ii])
            # 其他数据
            dict_for_iter["fovx"] = pack_data["fovx"][ii]
            dict_for_iter["fovy"] = pack_data["fovy"][ii]
            dict_for_iter["img_h"] = pack_data["img_h"]
            dict_for_iter["img_w"] = pack_data["img_w"]
            dict_for_iter["near"] = self.near
            dict_for_iter["far"] = self.far
            dict_for_iter["img_gt"] = pack_data["rgb_img"][ii]
            # 计算透视投影矩阵 [4, 4]
            proj_mat = self.get_projection_mat(self.near, self.far, pack_data["fovx"][ii], pack_data["fovy"][ii])
            dict_for_iter["proj_4x4"] = proj_mat
            # 可学习参数的初始化
            dict_for_iter["se3_rot"] = se3_rot[ii]
            dict_for_iter["se3_trans"] = se3_trans[ii]
            # 噪声相机位姿 [4, 4]
            dict_for_iter["c2w_noise"] = None
            dict_for_iter["w2c_noise"] = None
            # 准备好所有数据后, 封装成结构体
            # 注意, 需要使用解包操作**, 否则会被认为是1个参数
            cur_cam = cam_single(**dict_for_iter)
            # 添加到训练列表
            ready_for_test += [cur_cam]

        return ready_for_test

    # 计算透视投影矩阵, 从相机坐标系到NDC坐标系的映射
    # 使用的标准是DirectX标准, 投影空间Z方向是[0, 1]
    def get_projection_mat(self, near, far, fovx, fovy):
        # 计算视椎体近平面边界
        tan_half_fovy = math.tan((fovy / 2))
        tan_half_fovx = math.tan((fovx / 2))
        top = tan_half_fovy * near
        bottom = -top
        right = tan_half_fovx * near
        left = -right
        # 组成投影矩阵
        proj_mat = torch.zeros(4, 4, dtype=torch.float32)
        z_sign = 1.0
        # 生成投影矩阵, 使用DirectX标准下的计算公式
        proj_mat[0, 0] = 2.0 * near / (right - left)
        proj_mat[1, 1] = 2.0 * near / (top - bottom)
        proj_mat[0, 2] = (right + left) / (right - left)
        proj_mat[1, 2] = (top + bottom) / (top - bottom)
        proj_mat[3, 2] = z_sign
        proj_mat[2, 2] = z_sign * far / (far - near)
        proj_mat[2, 3] = -(far * near) / (far - near)
        # [4, 4]
        return proj_mat

    # 为相机位姿的旋转部分添加噪声
    def get_noise_se3(self, cam_numb, noise_scale_trans, noise_scale_rot):
        # 旋转
        if noise_scale_rot is not None:
            # 在se3李代数空间添加噪声,准确的说是so3旋转空间, 在这个空间中, 最小覆盖全部旋转需要李代数范围 [0, pi]
            # 所以噪声添加范围是 [0, pi] 
            se3_rot_noise = torch.rand(cam_numb, 3, dtype=torch.float32) * torch.pi * noise_scale_rot
        else:
            # 不添加噪声的话初始化为0, 是单位矩阵
            se3_rot_noise = torch.zeros(cam_numb, 3, dtype=torch.float32)

        # 平移
        if noise_scale_trans is not None:
            # 平移简单, 直接约束物理意义上的范围即可, 设定多少就是多少米
            # 默认是[0, 1]米平移范围
            se3_trans_noise = torch.rand(cam_numb, 3, dtype=torch.float32) * noise_scale_trans
        else:
            # 不添加噪声的话初始化为0, 是单位矩阵
            se3_trans_noise = torch.zeros(cam_numb, 3, dtype=torch.float32)

        # 合并数据, 转换成噪声矩阵, 注意是先平移后旋转
        # 注意尺寸是 [N, 6]
        se3_cat = torch.cat([se3_trans_noise, se3_rot_noise], dim=-1)

        return se3_cat

    # 获取经过可学习参数se3中优化后的相机位姿
    @classmethod
    def get_optimized_c2w(cls, camera):
        # 合并参数
        # rot_param 和 trans_param 尺寸是 [1, 3]
        learned_param = torch.cat([camera.se3_trans, camera.se3_rot], dim=-1)
        # 转换成RT矩阵
        adj_c2w = cls.SE3_exp(learned_param)
        # 将RT左乘真值位姿
        learned_c2w = adj_c2w @ camera.c2w_noise

        return learned_c2w

    # 将se3转到SE3的指数映射定义
    # 这一部分包含的所有内容, 笔记中都有对应项, 而且严格一一对应
    # 包括CUAD中对应的求导过程都在笔记里
    @classmethod
    def SE3_exp(cls, se3_trans_rot):
        device = se3_trans_rot.device
        dtype = se3_trans_rot.dtype
        trans = se3_trans_rot[:3]
        rot   = se3_trans_rot[3:]
        # 特殊正交群的定义转换
        R_part = cls.SO3_exp(rot)
        T_part = cls.Jacobian(rot) @ trans
        RT_mat = torch.eye(4, device=device, dtype=dtype)
        RT_mat[:3, :3] = R_part
        RT_mat[:3, 3] = T_part

        return RT_mat

    # 将so3转到SO3的指数映射定义
    # 使用的公式是罗德里格斯公式
    @classmethod
    def SO3_exp(cls, se3_rot):
        device = se3_rot.device
        dtype = se3_rot.dtype
        # 构建反对称矩阵[W]x
        W = cls.skew_sym_mat(se3_rot)
        W2 = W @ W 
        theta = torch.norm(se3_rot)
        I = torch.eye(3, device=device, dtype=dtype)
        # 小角度情况下就用一阶近似, 表示离真值很近了, 可以线性化
        if theta < 1e-5:
            return I + W + 0.5 * W2
        # 大角度情况下罗德里格斯公式
        else:
            # Rodrigues公式
            return (
                I
                + (torch.sin(theta) / theta) * W
                + ((1 - torch.cos(theta)) / (theta**2)) * W2
            )

    # 雅可比矩阵定义
    @classmethod
    def Jacobian(cls, se3_rot):
        dtype = se3_rot.dtype
        device = se3_rot.device
        I = torch.eye(3, device=device, dtype=dtype)
        W = cls.skew_sym_mat(se3_rot)
        W2 = W @ W
        theta = torch.norm(se3_rot)
        # 小角度情况下就用一阶近似, 表示离真值很近了, 可以线性化
        if theta < 1e-5:
            V = I + 0.5 * W + (1.0 / 6.0) * W2
        # 大角度情况下按照笔记中的展开公式
        else:
            V = (
                I
                + W * ((1.0 - torch.cos(theta)) / (theta**2))
                + W2 * ((theta - torch.sin(theta)) / (theta**3))
            )
        return V
    
    # 反对称矩阵定义 [W]x
    @classmethod
    def skew_sym_mat(cls, x):
        device = x.device
        dtype = x.dtype
        ssm = torch.zeros(3, 3, device=device, dtype=dtype)
        ssm[0, 1] = -x[2]
        ssm[0, 2] = x[1]
        ssm[1, 0] = x[2]
        ssm[1, 2] = -x[0]
        ssm[2, 0] = -x[1]
        ssm[2, 1] = x[0]
        return ssm
           
