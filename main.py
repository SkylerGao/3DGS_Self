import argparse
import setproctitle
import logging
import torch
import os 
import torchvision

import numpy as np

from tqdm import tqdm
from torchvision import transforms

from config import Load_config
from utils import Log_config
from utils import Tensorboard_config
from dataset import Scene_init
from dataload import Data_Package
from model import Gaussian_3D
from model import Generate_Optimizer
from model import Generate_Loss

from pathlib import Path

# 总体架构函数
class GS_Engine(object):
    def __init__(self, sys_param, scene):
        self.sys_param = sys_param
        # 是否是训练模式
        self.train_mode = self.sys_param["train"]
        # 渲染过程得到保存路径
        self.save_root = self.sys_param['out_path']
        # 读取设备
        self.device = self.sys_param["device"]
        # 获取时间戳
        self.timestamp = self.sys_param["timestamp"]
        # 最大迭代轮数
        self.total_iterations = self.sys_param['total_iterations']
        # 生成迭代器, 自动把数据放到GPU上
        # Data_Package如果是训练, 有train和val两个迭代器, 如果是测试, 有test一个迭代器
        # 重点阐述一下数据的包装流程:
        # -> 1. 数据集读取打包(如 Synthetic 类), 这里是直接读取的原始数据;  
        # -> 2. 经 Scene 类 PCA 打包, 生成归一化的位姿, 统一不同种类数据集间的格式;
        # -> 3. 经 Cameras 类打包, 添加很多其他数据, 如可学习参数, 相机位姿噪声等;
        # -> 4. 经 cam_single 结构体打包, 变成最小迭代单元;
        # -> 5. 存入 Data_Package 处理训练, 测试, 是否放在GPU等基础操作, 暴露给训练进行调用;
        self.data_package = Data_Package(scene, self.device, self.train_mode)
        # 例化高斯模型, 并且处理各种可学习参数
        self.gaussian = Gaussian_3D(self.sys_param, scene).to(self.device)
        # 例化优化器
        self.optimizer_tools = Generate_Optimizer(self.sys_param)
        # 例化损失函数
        self.loss_tools = Generate_Loss(self.sys_param)

    # 启动函数
    def forward(self):
        if self.train_mode:
            self.train_model()
        else:
            self.render_model()

    # 开始训练
    def train_model(self):
        # 选择训练用的迭代器
        train_loader = self.data_package.train_loader
        loader_length = self.data_package.cam_numb
        # 初始化优化器
        optimizer = self.optimizer_tools.init_optimizer(self.gaussian)
        # 初始化损失函数
        loss_func = self.loss_tools.get_loss
        # 定义进度条
        progress_bar = tqdm(total = self.total_iterations, desc='Training:', 
                        bar_format='{desc} |{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt} {postfix}]', ncols=120)
        # 迭代训练步骤
        for idx in range(self.total_iterations):
            optimizer.zero_grad()
            # 重新定义循环索引
            cycle_idx = idx % loader_length
            cur_cam = train_loader[cycle_idx]
            # 调用前向
            outputs = self.gaussian(cur_cam)
            # 计算损失
            loss_value = loss_func(outputs, cur_cam)
            # 计算损失
            loss_value.backward()
            # 更新步骤
            optimizer.step() 
            # progress_bar.set_postfix_str('AveLoss:{:^7.9f}, LR:{:^7.9f}'.format(ave_loss, optimizer.param_groups[0]['lr']))
            progress_bar.update()

    # 前向渲染图像
    @ torch.no_grad()
    def render_model(self):
        # 选择训练用的迭代器
        test_loader = self.data_package.test_loader
        loader_length = self.data_package.cam_numb
        # 定义进度条
        progress_bar = tqdm(total = loader_length, desc='Rendering:', 
                            bar_format='{desc}|{bar}|{n_fmt}/{total_fmt} [{elapsed} < {remaining}, {rate_fmt} {postfix}]', ncols=120)
        # 缓存容器
        pd_list, gt_list = [], []
        # 迭代训练步骤
        for idx in range(loader_length):
            cur_cam = test_loader[idx]
            # 调用前向
            gs_outs = self.gaussian(cur_cam)
            # 预测的结果
            pd_list += [gs_outs["pd_colors"].cpu()]
            gt_list += [cur_cam.img_gt.cpu()]
            # 更新进度条
            progress_bar.update()
        
        # 保存图像
        self.save_batch_render_images(pd_list, gt_list)
        # 打印消息
        logging.info("Render Finsh ....")


    # 保存渲染完毕的图像
    def save_render_images(self, gs_outs, cam_data, flag):
        # 保存路径
        if self.train_mode:
            save_folder = os.path.join(Path(self.save_root), Path("train_" + self.timestamp))
        else:
            save_folder = os.path.join(Path(self.save_root), Path("demo_" + self.timestamp))
        
        # 创建路径
        os.makedirs(save_folder, exist_ok=True)        
        
        # 保存渲染的图像
        pd_img = gs_outs["pd_colors"].cpu()
        gt_img = cam_data.img_gt.cpu()
        
        # 具体的完整图片路径
        save_pd_pth = os.path.join(Path(save_folder), Path("pd_images_{:03d}.png".format(flag)))
        save_gt_pth = os.path.join(Path(save_folder), Path("gt_images_{:03d}.png".format(flag)))
        
        # 保存图像到指定路径
        torchvision.utils.save_image(pd_img, save_pd_pth)
        torchvision.utils.save_image(gt_img, save_gt_pth)

    # 保存渲染完毕的图像
    def save_batch_render_images(self, pd_list, gt_list):
        # 保存路径
        if self.train_mode:
            save_folder = os.path.join(Path(self.save_root), Path("train_" + self.timestamp))
        else:
            save_folder = os.path.join(Path(self.save_root), Path("demo_" + self.timestamp))
        # 创建路径
        os.makedirs(save_folder, exist_ok=True)        
        # 定义进度条
        progress_bar = tqdm(total = len(gt_list), desc='Saving Images:', 
                            bar_format='{desc}|{bar}|{n_fmt}/{total_fmt} [{elapsed} < {remaining}, {rate_fmt} {postfix}]', ncols=120)\
        # 更新                 
        for ii, pack in enumerate(zip(pd_list, gt_list)):
            # 具体的完整图片路径
            save_pd_pth = os.path.join(Path(save_folder), Path("images_{:03d}_pd.png".format(ii)))
            save_gt_pth = os.path.join(Path(save_folder), Path("images_{:03d}_gt.png".format(ii)))
            # 保存图像到指定路径
            torchvision.utils.save_image(pack[0], save_pd_pth)
            torchvision.utils.save_image(pack[1], save_gt_pth)
            progress_bar.update()
            
if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    
    # 指定配置文件
    parser.add_argument("--dataset", type=str, 
                        default="synthetic")
    # 训练模式
    parser.add_argument('--train', action='store_true', 
                        help='train mode')
    # 测试模式
    parser.add_argument('--demo', action='store_true',
                        help='nerf rendering forward with test mode')
    # 开启tensorboard
    parser.add_argument('--tensorboard', action='store_true',
                        help='use tensorboard tools to show training results')
    args = parser.parse_args()
    
    # 设置进程名字
    setproctitle.setproctitle("GaoYu_Training")

    # 读取配置
    config_info = Load_config(args)
    # 生成系统参数
    sys_param = config_info.system_info
    
    # 配置log和tensorboard工具的信息
    Log_config(sys_param)   
    Tensorboard_config(sys_param)   
    
    # 固定随机数
    torch.manual_seed(0)
    np.random.seed(0)
    
    # 打印所有的配置参数
    logging.info("System Parameters:\n {}".format(sys_param))
    logging.info("Current Mode: {}".format("Training" if sys_param['train'] else "Rendering"))

    # 生成Scene
    scene = Scene_init(sys_param)

    # 初始化引擎
    gs_splat = GS_Engine(sys_param, scene)

    # 启动函数
    gs_splat.forward()
