import torch
import logging
import time

import torch.nn as nn
import numpy as np

from .cuda_setup import GS_cuda_tools
from .sh_utils import eval_sh
from .custom_workflow import Custom_Gaussian

from dataset import Camera
from plyfile import PlyData, PlyElement

from utils import Visiual_Data
from utils import Coords_Func

class Gaussian_3D(nn.Module):
    def __init__(self, sys_param, scene):
        logging.info('Creating 3D Gaussian Model...')
        super(Gaussian_3D, self).__init__()
        self.sys_param = sys_param
        self.scene = scene
        # 是否当前是训练模式
        self.train_mode = self.sys_param["train"]
        # 设备信息
        self.device = self.sys_param["device"]
        # 初始化点云的数量
        self.numb_pts = self.sys_param['init_points_numb']
        # 球谐函数最高阶数
        self.max_sh_degree = self.sys_param['sh_degree']
        # 是否学习相机位姿的旋转和平移
        self.learn_rot = self.sys_param['learn_rot']
        self.learn_trans = self.sys_param['learn_trans']
        # 提取背景颜色
        self.bg_color = [1., 1., 1.] if self.sys_param["white_background"] else [0., 0., 0.]
        self.bg_color = torch.tensor(self.bg_color, dtype=torch.float32, device=self.device)
        # 可视化工具
        self.vis_tools = Visiual_Data()
        
        # 如果是训练模式，就初始化可学习参数
        if self.train_mode:
            # 生成初始点云信息
            self.pcd_pos, self.pcd_rgb = self.generate_init_point_cloud(self.scene)
            # 初始化可学习参数, 这个部分里面不包含相机位姿的可学习参数
            # 包含参数: 
            # 1. gs_scl [N, 3] 每个高斯球的三个方向的缩放数值
            # 2. gs_rot [N, 4] 每个高斯球旋转四元数
            # 3. gs_opa [N, 1] 每个高斯球的透明度
            # 4. gs_pos [N, 3] 每个高斯球的位置
            # 5. gs_shs [N, 3, (3+1)**2] 每个高斯球的球谐函数可学习参数
            self.register_parameters(self.pcd_pos, self.pcd_rgb)
        # 否则就是测试模式，就读取测试路径，并且载入数据
        else:
            self.test_ply = self.sys_param['load_path']
            # 球谐函数最高阶数
            self.max_sh_degree = self.sys_param['sh_degree']
            # 载入权重，上面的可学习参数都会被覆盖生成
            # 包含参数: 
            # 1. gs_scl [N, 3] 每个高斯球的三个方向的缩放数值, 注意需要经过指数激活
            # 2. gs_rot [N, 4] 每个高斯球旋转四元数
            # 3. gs_opa [N, 1] 每个高斯球的透明度
            # 4. gs_pos [N, 3] 每个高斯球的位置
            # 5. gs_shs [N, 3, (3+1)**2] 每个高斯球的球谐函数可学习参数
            self.load_ply_with_params(self.test_ply, self.max_sh_degree)
        
    # 前向计算
    def forward(self, cam_data):
        # 读取当前高斯点的数量
        cur_gs_numb = self.gs_pos.shape[0]
        # 初始化CUDA空间的几何存储容器
        self.init_geo_memory(cur_gs_numb)
        # 根据读取的数据填充初始化的几何存储容器
        self.process_geo_memory(self.gs_pos, self.gs_scl, self.gs_rot, self.gs_shs, self.gs_opa, cam_data)
        # 初始化排序容器，为后续的高斯球排序tiles等计算做准备
        self.init_bin_memory(cur_gs_numb)
        # 初始化图像渲染的的显存空间 这个结构体负责管理相关的图像成像信息
        self.init_img_memory(cam_data.img_h, cam_data.img_w)
        # 对tiles生成键值数据对，为排序操作做准备
        self.generate_sort_keys_for_tiles(cur_gs_numb, cam_data.img_h, cam_data.img_w)
        # 对tiles进行排序, 相同ID的tiles合并在一起，相同ID内的tiles按深度从小到大排序
        self.sort_tiles_for_render_gs(cam_data.img_h, cam_data.img_w)
        # 生成每个tiles与之匹配的高斯点索引
        temp_out1 = self.generate_gs_idx_for_render(cur_gs_numb, cam_data.img_h, cam_data.img_w)
        # 把反向传播的计算过程打包进计算
        final_outs = Custom_Gaussian.apply(self.gs_pos, 
                                           self.gs_shs, 
                                           self.bg_color, 
                                           self.max_sh_degree, 
                                           cam_data.c2w_gt, 
                                           cam_data.img_h, 
                                           cam_data.img_w)
        # 调整图像尺寸
        resize_img = final_outs[0].reshape(cam_data.img_h, cam_data.img_w, 3).permute(2, 0, 1)
        pack_outs = {"pd_colors": resize_img}
        
        return pack_outs

    # 初始化几何信息的内存空间
    def init_geo_memory(self, gs_numb):
        # 初始化高斯几何容器
        GS_cuda_tools.init_geo_memory(gs_numb)

    # 初始化几何信息的内存空间
    def init_img_memory(self, img_h, img_w):
        # 初始化高斯几何容器
        GS_cuda_tools.init_img_memory(img_h, img_w)        

    # 初始化排序区域渲染块信息的内存空间
    def init_bin_memory(self, gs_numb):
        # 初始化高斯几何容器
        gs_all_touched_tiles_numb = GS_cuda_tools.init_bin_memory(gs_numb)
        # 所有高斯点一共碰触到的tiles数量
        return gs_all_touched_tiles_numb
    
    # 将空间高斯点坐标投影到相机坐标系
    def proj_gs_in_frustum(self, in_xyz, w2c):
        # 齐次坐标 [X, 4]
        in_xyz_hom = Coords_Func.world2hom(in_xyz)
        # 投影 [X, 4]
        cam_xyz_hom = Coords_Func.world2cam(in_xyz_hom, w2c)
        # 返回空间坐标
        cam_xyz = Coords_Func.hom2norm(cam_xyz_hom)
        # 筛选
        mask_before = (cam_xyz[:, 2] > 0.2)
        frust_xyz = cam_xyz[mask_before]
        
        return frust_xyz
    
    # 对初始化的几何和图像容器进行初步计算
    # 为后面的高斯点排序容器做准备
    def process_geo_memory(self, in_xyz, in_scales, in_rots, in_shs, in_opac, cam_data):
            
        # 处理几何容器的参数, 完成基本数据的计算
        proj_gs = GS_cuda_tools.process_geo_memory(cam_data.img_h,
                                                    cam_data.img_w,
                                                    cam_data.fovx,
                                                    cam_data.fovy,
                                                    in_xyz, 
                                                    in_scales, 
                                                    in_rots,
                                                    in_shs,
                                                    in_opac,
                                                    cam_data.w2c_gt,
                                                    cam_data.proj_4x4)  

        return proj_gs
        
    # 计算当前高斯在当前观察视角下的RGB数值
    def trans_rgb_from_shs(self, in_xyz, in_c2w, in_shs, sh_degree = 3):
        in_cam_o = in_c2w[:3, 3]
        # 将可学习球谐函数参数转换为 RGB 颜色信息
        GS_cuda_tools.trans_rgb_from_shs(in_xyz, 
                                        in_cam_o,
                                        in_shs,
                                        sh_degree)

    # 为tiles生成键值和数值对，准备排序
    def generate_sort_keys_for_tiles(self, gs_numb, img_h, img_w):
        GS_cuda_tools.generate_sort_keys_for_tiles(gs_numb, img_h, img_w)

    # 对tiles进行排序
    def sort_tiles_for_render_gs(self, img_h, img_w):
        GS_cuda_tools.sort_tiles_for_render_gs(img_h, img_w)

    # 对排序完毕的tiles相关信息进行统计
    # 生成数据是与tiles数量相同的索引集合，集合内对应的是每个渲染的tiles受到哪些高斯点影响
    def generate_gs_idx_for_render(self, gs_numb, img_h, img_w):
        outputs = GS_cuda_tools.generate_gs_idx_for_render(gs_numb, img_h, img_w)
        gs_idx = outputs[0]
        gs_ranges = outputs[1]
        # print(gs_ranges, "llll")
    
        return {"gs_idx":gs_idx, "gs_ranges":gs_ranges}
    
    # 渲染图片
    def render_images(self, gs_numb, bg_color, img_h, img_w):
        outputs = GS_cuda_tools.render_images_FW(gs_numb, bg_color, img_h, img_w)
        rendered_image = outputs[0].clamp(0, 1)
        
        torch.save(rendered_image, "/home/gaoyu/3D_GS/self_gs.pt")

        return {"pd_colors": rendered_image, "pd_depth": outputs[1], "pd_opaticy": outputs[2], "pd_n_touched": outputs[3]}

    # 生成可学习参数
    def register_parameters(self, pcd_pos, pcd_rgb=None):
        # 基础初始化数据
        scale_base = torch.ones([self.numb_pts, 3], device=self.device) * 0.1
        # 四元数初始化第一个元素为1转换为矩阵是单位矩阵
        rot_base = torch.zeros([self.numb_pts, 4], device=self.device)
        rot_base[:, 0] = 1.
        # 基础透明度
        opacity_base = torch.ones([self.numb_pts, 1], device=self.device) * 0.1
        # 一阶球谐函数赋值为点云的颜色
        shs_base = torch.zeros([self.numb_pts, 3, (self.max_sh_degree + 1) ** 2], device=self.device)
        if pcd_rgb is not None:
            shs_base[..., 0] = pcd_rgb
        # 可学习的相机位姿
        se3_base = torch.zeros([self.numb_pts, 4], device=self.device)
        # 高斯球的尺度信息
        self.register_parameter(name="gs_scl", param=nn.Parameter(scale_base, requires_grad=True))
        # 高斯球的旋转信息
        self.register_parameter(name="gs_rot", param=nn.Parameter(rot_base, requires_grad=True))      
        # 高斯球的光度信息
        self.register_parameter(name="gs_opa", param=nn.Parameter(opacity_base, requires_grad=True))
        # 高斯球的位置信息
        self.register_parameter(name="gs_pos", param=nn.Parameter(pcd_pos, requires_grad=True))
        # 高斯球的球谐函数可学习参数信息
        self.register_parameter(name="gs_shs", param=nn.Parameter(shs_base, requires_grad=True))

    # 生成初始点云, 根据数据集中的数据判定是读取还是自己生成
    def generate_init_point_cloud(self, scene):
        # 寻找训练数据集中的点云项是不是空
        scene_points = scene.dataset_package.train_data["points"]
        # 如果是空的, 就重新初始化一个
        if scene_points is None:
            # 如果有PCA, 初始化点云的范围[-1, 1]边界框内
            if self.sys_param["use_pca"]:
                points_xyz = torch.rand([self.numb_pts, 3], device=self.device) * 2. - 1.0
                points_rgb = torch.rand([self.numb_pts, 3], device=self.device)
            # 如果没有PCA, 先计算所有相机的边界框，然后再框内生成点云
            else:
                self.get_camera_boundary(scene.dataset_package.train_data["c2w"])
                pass
        # 如果不是空的, 就使用提供的点云数据
        else:
            pass

        return points_xyz, points_rgb

    # 计算当前高斯在当前观察视角下的RGB数值
    def trans_rgb_from_shs_torch(self, cam_data, train_mode, act_sh_degree = 3):
        # # 如果学习位姿，就进行位姿计算
        # if (train_mode) and (self.learn_rot or self.learn_trans):
        #     # 获取当前相机的中心位置, 注意这里实例方法和类方法的调用差异以及定义       
        #     cur_cam_o = Camera.get_optimized_c2w(cam_data)[:3, 3][None] # [1, 3]
        # else:
        #     # 如果不学习，就直接用真值数据
        #     cur_cam_o = cam_data.c2w_gt[:3, 3][None]
        
        cur_cam_o = cam_data.c2w_gt[:3, 3][None]

        # 计算所有高斯点与当前相机的观察方向向量
        rays_d = (self.gs_pos - cur_cam_o.repeat(self.gs_pos.shape[0], 1)) # [N, 3]
        rays_d_norm = rays_d / rays_d.norm(dim=1, keepdim=True)
        # 进行球谐函数的转换计算, act_sh_degree 是决定使用的球谐函数的的阶数
        gs_rgb = eval_sh(act_sh_degree, self.gs_shs, rays_d_norm)   

        return gs_rgb

    # 获取所有c2w相机的边界框
    def get_camera_boundary(self, all_c2w):
        pass

    # 载入训练好的点云文件
    @ torch.no_grad()
    def load_ply_with_params(self, ply_path, sh_degree):
        logging.info("Loading PLY File: {} ...".format(ply_path))
        plydata = PlyData.read(ply_path)
        
        ############## 加载点云数据位置坐标 ##############
        # 转换成torch数组，[N, 3]
        gs_pos = torch.stack((torch.tensor(plydata.elements[0]['x'], dtype=torch.float32, device=self.device),
                            torch.tensor(plydata.elements[0]['y'], dtype=torch.float32, device=self.device),
                            torch.tensor(plydata.elements[0]['z'], dtype=torch.float32, device=self.device)), axis=1)
        
        ############## 加载透明度信息 ##############
        # 在最后增加一个维度 [N, 1]
        gs_opacities = torch.tensor(plydata.elements[0]["opacity"])[..., None]
        # 【坑爹逻辑4，注意有个sigmoid激活计算】
        gs_opacities = torch.sigmoid(gs_opacities)

        ############## 加载球谐函数 ##############
        # 【坑爹逻辑3，sh的读取顺序问题，DEBUG耗时2天】
        # 读取球谐函数的存储名称
        sh_names_p1 = [p.name for p in plydata.elements[0].properties if p.name.startswith("f_dc")]
        sh_names_p2 = [p.name for p in plydata.elements[0].properties if p.name.startswith("f_rest")]
        sh_names_p1 = sorted(sh_names_p1, key = lambda x: int(x.split('_')[-1]))
        sh_names_p2 = sorted(sh_names_p2, key = lambda x: int(x.split('_')[-1]))
        # 初始化存储球谐函数的容器
        gs_shs_p1 = torch.zeros(gs_pos.shape[0], 3, dtype=torch.float32, device=self.device)
        gs_shs_p2 = torch.zeros(gs_pos.shape[0], len(sh_names_p2), dtype=torch.float32, device=self.device)
        # 循环初始化数据
        for idx, attr_name in enumerate(sh_names_p1):
            gs_shs_p1[:, idx] = torch.tensor(plydata.elements[0][attr_name], dtype=torch.float32, device=self.device)
        for idx, attr_name in enumerate(sh_names_p2):
            gs_shs_p2[:, idx] = torch.tensor(plydata.elements[0][attr_name], dtype=torch.float32, device=self.device)
        # 调整尺寸 [N, 3, 16]
        gs_shs_p1 = gs_shs_p1.reshape((gs_pos.shape[0], 3, 1))
        gs_shs_p2 = gs_shs_p2.reshape((gs_pos.shape[0], 3, (sh_degree + 1) ** 2 - 1))
        # 尺寸变换
        gs_shs = torch.cat([gs_shs_p1, gs_shs_p2], dim = -1).transpose(1, 2)
        
        ############## 提取缩放信息 ##############
        scale_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("scale_")]
        scale_names = sorted(scale_names, key = lambda x: int(x.split('_')[-1]))
        gs_scales_loaded = torch.zeros((gs_pos.shape[0], len(scale_names)), dtype=torch.float32, device=self.device)
        for idx, attr_name in enumerate(scale_names):
            # [N, 3]
            gs_scales_loaded[:, idx] = torch.tensor(plydata.elements[0][attr_name], dtype=torch.float32, device=self.device)
        # 转换激活【坑爹逻辑1，DEBUG耗时2天】
        gs_scales = torch.exp(gs_scales_loaded)
        ############## 提取旋转信息 ##############
        rot_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("rot")]
        rot_names = sorted(rot_names, key = lambda x: int(x.split('_')[-1]))
        gs_rots_loaded = torch.zeros((gs_pos.shape[0], len(rot_names)), dtype=torch.float32, device=self.device)
        for idx, attr_name in enumerate(rot_names):
            # [N, 4]
            gs_rots_loaded[:, idx] = torch.tensor(plydata.elements[0][attr_name], dtype=torch.float32, device=self.device)
        # 旋转参数归一化 【坑爹逻辑2，DEBUG耗时2天】
        gs_rots = torch.nn.functional.normalize(gs_rots_loaded)

        ############## 将数据转换为torch张量并设置可训练,并移动至GPU上 ############## .contiguous()确保存储是连续的
        # self.gs_pos       = torch.nn.Parameter(gs_pos.contiguous(),        requires_grad=False)
        # self.gs_scales    = torch.nn.Parameter(gs_scales.contiguous(),     requires_grad=False)
        # self.gs_rots      = torch.nn.Parameter(gs_rots.contiguous(),       requires_grad=False)
        # self.gs_opacities = torch.nn.Parameter(gs_opacities.contiguous(),  requires_grad=False)
        # self.gs_shs       = torch.nn.Parameter(gs_shs.contiguous(),        requires_grad=False)
        
        self.gs_pos = gs_pos.contiguous()
        self.gs_scl = gs_scales.contiguous()
        self.gs_rot = gs_rots.contiguous()
        self.gs_opa = gs_opacities.contiguous()
        self.gs_shs = gs_shs.contiguous()

        logging.info("Loading Params Finish ... ")
        logging.info("Loading Total {} Points ...".format(self.gs_pos.shape[0]))
