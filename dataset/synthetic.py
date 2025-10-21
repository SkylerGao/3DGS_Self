import torch
import os
import json
import math

import numpy as np

from torchvision import transforms
from PIL import Image
from pathlib import Path

# 打包经典的Synthetic数据集
# 该类会生成三个字典, train_data, val_data, test_data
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
class Synthetic(object):
    def __init__(self, data_root):
        self.transform = transforms.ToTensor()
        # 读取json, 返回的是字典类
        self.train_data_json, self.val_data_json, self.test_data_json = self.load_json(data_root)
        # 读取图片数据
        self.train_data = self.load_images(self.train_data_json)
        self.val_data   = self.load_images(self.val_data_json)
        self.test_data  = self.load_images(self.test_data_json)

    # 读取当前数据集 train, val, test 三个json
    def load_json(self, data_root):
         # 合成数据的信息路径
        train_json = os.path.join(Path(data_root), Path("transforms_train.json"))
        val_json   = os.path.join(Path(data_root), Path("transforms_val.json"))   
        test_json  = os.path.join(Path(data_root), Path("transforms_test.json"))
        # 读取相应的文件
        train_fovx, train_img_path, train_c2w, train_uid, train_numb = self.read_json_file(train_json, data_root)
        val_fovx,   val_img_path,   val_c2w,   val_uid,   val_numb   = self.read_json_file(val_json,   data_root)
        test_fovx,  test_img_path,  test_c2w,  test_uid,  test_numb  = self.read_json_file(test_json,  data_root)
        # 合并成字典
        train_all = {"fovx":train_fovx, "img_pth":train_img_path, "c2w":train_c2w, "uid":train_uid, "numb":train_numb}
        val_all   = {"fovx":val_fovx,   "img_pth":val_img_path,   "c2w":val_c2w,   "uid":val_uid,   "numb":val_numb}
        test_all  = {"fovx":test_fovx,  "img_pth":test_img_path,  "c2w":test_c2w,  "uid":test_uid,  "numb":test_numb}
        
        return train_all, val_all, test_all

    # 读取json文件
    def read_json_file(self, json_path, root_path):
        c2w_list = []
        path_list = []
        fovx_list = []
        uid_list = []
        with open(json_path,'r') as f:
            json_file = json.load(f)
        cam_angle_x = json_file["camera_angle_x"]
        for i, data in enumerate(json_file['frames']):
            img_path = os.path.join(Path(root_path), Path(data["file_path"] + ".png"))
            c2w = np.array(data['transform_matrix'])
            c2w = torch.from_numpy(c2w).to(torch.float32)
            # 从OpenGL/Blender转换到OpenCV
            c2w[:3, 1:3] *= -1
            # 保存
            c2w_list  += [c2w]
            path_list += [img_path]
            fovx_list += [cam_angle_x]
            uid_list += [i]

        c2w_list = torch.stack(c2w_list, 0)
        data_numb = len(path_list)

        return fovx_list, path_list, c2w_list, uid_list, data_numb

    # 根据输入读取图片
    def load_images(self, pack_data):
        all_img_path = pack_data["img_pth"]
        fovx_all = pack_data["fovx"]
        RGB_list = []
        name_list = []
        intr_list = []

        # 处理成带白色背景的图片数据
        for ii, cur_pth in enumerate(all_img_path):
            image = Image.open(cur_pth)
            image_name = Path(cur_pth).stem
            # 转换成tensor格式
            tensor_image = self.transform(image)
            img_h, img_w = tensor_image.shape[1], tensor_image.shape[2]
            # 处理相机内参
            fx = (img_w/2)/(math.tan(fovx_all[ii]/2))
            fy = (img_h/2)/(math.tan(fovx_all[ii]/2))
            intr_mat = torch.tensor([[fx, 0, img_w/2],
                                     [0, fy, img_h/2],
                                     [0,  0,       1]]).to(torch.float32)
            # 格式转换
            tensor_image = tensor_image.reshape(4, -1).permute(1, 0)
            # 转换成白色背景图片 
            image_RGB = tensor_image[:, :3] * tensor_image[:, -1:] + (1 - tensor_image[:, -1:])
            image_RGB = image_RGB.reshape(img_h, img_w, 3).permute(2, 0, 1)
            # 保存图片
            RGB_list += [image_RGB]
            name_list += [image_name]
            intr_list += [intr_mat] 
        
        # 更新数据包
        pack_data["rgb_img"] = RGB_list
        pack_data["names"] = name_list
        pack_data["intrs"] = torch.stack(intr_list, dim=0)
        # 因为synthetic数据集是正方形图片，所以横纵fov相同
        pack_data["fovy"] = pack_data["fovx"]
        pack_data["img_h"] = img_h
        pack_data["img_w"] = img_w
        # 初始点云为空
        pack_data["points"] = None

        return pack_data