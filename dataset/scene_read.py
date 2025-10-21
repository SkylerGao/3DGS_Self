import torch
import os
import logging

import numpy as np

from pathlib import Path
from .synthetic import Synthetic
from .cameras import Camera

# 初始化场景数据的迭代器, 代码的基本逻辑:
# 1. 判断当前读取的是啥场景(synthetic, mipnerf360, .....);
# 2. 根据当前的场景进行相应API函数调用, 读取场景数据并且打包;
# 3. 根据读取的信息, 进行PCA计算, 归一化相机位姿(可以跳过, 选择不归一化);
# 4. 用Camera类包装上面读取的打包数据, 变成可以迭代的每个视角信息;

# 场景类型接受的通用self.dataset_package格式说明:
# 包含三个字典: train_data, val_data, test_data
# 每个字典中包含以下key信息：
# 1. fovx: 相机水平视场角,长度N的tensor;
# 2. fovy: 相机垂直视场角,长度N的tensor;
# 3. img_pth: 每张图片的路径,长度N的list;
# 4. intrs: 每张图片对应的相机内参,尺寸为[N,3,3]的tensor;
# 5. c2w: 每张图片对应的相机位姿,尺寸为[N,4,4]的tensor;
# 6. uid: 每张图片对应的唯一ID,和图片名称的后缀编号一致,长度N的list;
# 7. numb: 总共包含的图片数量, int数字类型;
# 8. rgb_img: 经过处理具有白色背景的RGB图像,长度N的list,list中每个元素尺寸为[N,H,W]的tensor;
# 9. img_h: 图像的高度,int数字类型;
# 10.img_w: 图像的宽度,int数字类型;
# 11.names: 每张图片对应的名称,长度N的list;
# 12.points:初始化的点云,尺寸[N,3]的tensor;

class Scene_init(object):
    def __init__(self, system_info):
        # 读取系统参数
        self.system_info = system_info
        # 读取当前场景的类型
        self.data_type = self.system_info['dataset']
        # 是否使用PCA数据
        self.use_pca = self.system_info['use_pca']
        # 一共训练多少轮次
        self.total_iterations = self.system_info['total_iterations']

        # 不同类型数据读取不同函数
        if self.data_type == 'synthetic':
            # 打包数据信息，变成字典
            self.dataset_package = self.pack_synthetic_data(self.system_info)
        elif self.data_type == 'mipnerf360':
            pass
        else:
            logging.info("Unsupport Dataset.... Exit...")
            exit()

        # 如果需要用PCA, 就生成PCA下的相机位姿, 并且存入self.dataset_package
        # 如果不用, dataset_package 里面会添加pca的键值, 为None
        self.dataset_package = self.transform_poses_pca(self.dataset_package, self.use_pca)
        
        # 打包场景信息, 封装成Camera数据, 变成可以迭代的视角数据  
        self.cameras = Camera(self.dataset_package, self.system_info)

    # 读取相应的数据集
    def pack_synthetic_data(self, system_info):
        logging.info("Current Dataset: Synthetic")
        logging.info("Current Scene: {}".format(system_info["scene_name"]))
        # 数据的根目录
        data_root = os.path.join(Path(system_info['source_path']), Path(system_info['scene_name']))
        # 读取相应的内容
        data_pack = Synthetic(data_root)

        return data_pack

    # 添加归一化相机位姿, 如果不需要, 会在data_package里面生成两个新的None的key
    def transform_poses_pca(self, data_package, use_pca):
        if use_pca:
            c2w_train = data_package.train_data["c2w"]
            c2w_val   = data_package.val_data["c2w"]
            c2w_test  = data_package.test_data["c2w"]

            # 数据数量
            numb_train = data_package.train_data["numb"]
            numb_val   = data_package.val_data["numb"]
            
            # 合并数据在统一的坐标系下
            cat_c2w = torch.cat([c2w_train, c2w_val, c2w_test], dim=0)
            
            # 计算PCA
            c2w_all_pca, c2w_trans_mat = self.c2w_pca(cat_c2w)

            # 拆分数据
            pca_train = c2w_all_pca[:numb_train]
            pca_val   = c2w_all_pca[numb_train:(numb_train + numb_val)]
            pca_test  = c2w_all_pca[(numb_train + numb_val):]

            # 添加数据进package
            data_package.train_data["c2w_pca_gt"] = pca_train
            data_package.train_data["w2c_pca_gt"] = torch.linalg.inv(pca_train)
            data_package.val_data["c2w_pca_gt"]   = pca_val
            data_package.val_data["w2c_pca_gt"]   = torch.linalg.inv(pca_val)
            data_package.test_data["c2w_pca_gt"]  = pca_test
            data_package.test_data["w2c_pca_gt"]  = torch.linalg.inv(pca_test)
        else:
            # 添加空的数据进package
            data_package.train_data["c2w_pca_gt"] = [None for ii in range(data_package.train_data["numb"])]
            data_package.train_data["w2c_pca_gt"] = [None for ii in range(data_package.train_data["numb"])]
            data_package.val_data["c2w_pca_gt"]   = [None for ii in range(data_package.val_data["numb"])]
            data_package.val_data["w2c_pca_gt"]   = [None for ii in range(data_package.val_data["numb"])]
            data_package.test_data["c2w_pca_gt"]  = [None for ii in range(data_package.test_data["numb"])]
            data_package.test_data["w2c_pca_gt"]  = [None for ii in range(data_package.test_data["numb"])]

        return data_package
    
    # 计算PCA位姿
    def c2w_pca(self, c2w):
        trans = c2w[:, :3, 3]
        trans_mean = torch.mean(trans, dim=0)
        # 中心化，相当于取所有点的平均中心为新坐标原点
        trans = trans - trans_mean
        # 计算特征值eigval，和特征向量eigvec
        # 注意，这两个算出来是复数格式，有实部和虚部，即使虚部为0，也会保留
        # 所以这里要除去虚部(虚部全部算出来都是0)
        # trans.T @ trans: [3,3], 注意，这个过程在计算平移向量集合的协方差（正常有个除以n的系数，但是不影响特征向量）
        # eigval:[3], eigvec:[3,3]
        # eigval, eigvec = torch.linalg.eig(trans.T @ trans)
        # 转成Numpy做，pytorch版本的特征向量符号与Numpy不一致
        eigval, eigvec = np.linalg.eig(np.array(trans).T @ np.array(trans))
        eigval = torch.from_numpy(eigval)
        eigvec = torch.from_numpy(eigvec)
        # 对所有特征值进行从大到小的排序，获取排序的索引
        inds = torch.argsort(eigval.real, descending=True)
        # 同时排序特征向量
        eigvec = eigvec[:, inds]
        # 将特征向量转置，构造投影矩阵，将所有坐标点投影到新的坐标系下
        # 这个新的坐标系的轴就是数据的主成分轴。
        # 这里eigvec为[3,3]，因为数据一共有三个主成分，分别为x,y,z，都需要保留，所以上面链接中的k值取3，就等同于不用筛选
        # eigvec中，每一列是特征向量，转置之后变成行，在进行投影的时候就是rot@trans，x,y,z维度能对应
        rot = eigvec.T
        # 保持坐标系变换后与原来规则相同
        # 在三维空间中，一个合法的旋转矩阵应该是正交的且行列式为1，这保证了坐标系变换保持了空间的右手规则。
        # 如果行列式小于0，表明旋转矩阵将导致坐标系翻转，违反了右手规则。
        # 一个矩阵的行列式（np.linalg.det(rot)）告诉我们这个矩阵是保持空间的定向（右手或左手）不变还是改变了空间的定向。具体来说：
        # 如果行列式大于0，说明变换后的坐标系保持原有的定向（即如果原坐标系是右手的，变换后仍然是右手的）。
        # 如果行列式小于0，说明变换后的坐标系改变了原有的定向（即从右手变为了左手，或从左手变为了右手）。
        if torch.linalg.det(rot) < 0:
            rot = torch.diag(torch.tensor([1.0, 1.0, -1.0])) @ rot

        # 构建完整的[R|T]变换矩阵，直接针对原始的pose信息，不再单纯考虑trans
        # 尺寸是[3, 4]
        transform_mat = torch.cat([rot, rot @ -trans_mean[:, None]], dim=-1)
        # 转为[4, 4]
        transform_mat = torch.cat([transform_mat, torch.tensor([[0, 0, 0, 1.]])], dim=0)
        # 整体RT矩阵转换[N, 4, 4]
        poses_recentered = transform_mat @ c2w

        # 检查坐标轴方向
        # 检查在新坐标系中，相机指向的平均方向的y分量是否向下。如果是的话，这意味着变换后的位姿与常规的几何或物理约定（例如，通常期望的y轴向上）不符。
        if poses_recentered.mean(axis=0)[2, 1] < 0:
            poses_recentered = torch.diag(torch.tensor([1.0, -1.0, -1.0, 1.0])) @ poses_recentered
            transform_mat = torch.diag(torch.tensor([1.0, -1.0, -1.0, 1.0])) @ transform_mat
        
        # 原始相机方向向量的平均（这里假设第三列是前向向量）
        orig_forward = c2w[:, :3, 2].mean(0)
        new_forward = poses_recentered[:, :3, 2].mean(0)

        # 如果方向相反（dot product < 0），就翻转 Z 和 X（保持右手系）
        if (orig_forward @ new_forward) < 0:
            poses_recentered = torch.diag(torch.tensor([-1.0, 1.0, -1.0, 1.0])) @ poses_recentered
            transform_mat = torch.diag(torch.tensor([-1.0, 1.0, -1.0, 1.0])) @ transform_mat

        # 对数据进行归一化，收敛到[-1, 1]之间
        scale_factor = 1. / torch.max(torch.abs(poses_recentered[:, :3, 3]))
        poses_recentered[:, :3, 3] *= scale_factor
        poses_recentered[:, 3, :] = torch.tensor([0.0, 0.0, 0.0, 1.0]).repeat(poses_recentered.shape[0], 1)
        transform_mat = torch.diag(torch.tensor([scale_factor] * 3 + [1])) @ transform_mat                    

        return poses_recentered, transform_mat

    # 指定训练的步长 (几万轮) 通常情况远比数据集自己包含的数据多
    # cameras类对每个相机都定义了一个可学习的相机位姿参数, 为了保证优化的唯一性, 不能复制数据, 只能循环索引
    def get_cycle_idx_for_train(self, total_idx, data_length):
        cycle_idx= total_idx % data_length
        return cycle_idx






