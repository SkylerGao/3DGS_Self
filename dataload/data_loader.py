import torch
from torch.utils.data import DataLoader

# 迭代器定义
class Data_Package(object):
    def __init__(self, dataset, device, is_train):
        self.dataset = dataset
        self.device = device
        self.is_train = is_train
        # 如果是训练, 还需要把验证集也放到GPU上, 后续虽然不用loader, 但是会直接取数据进行测试
        if self.is_train:
            self.train_loader = self.deploy_data_to_device(dataset.cameras.train_cam, device)
            self.val_loader   = self.deploy_data_to_device(dataset.cameras.val_cam, device)
            self.cam_numb = len(self.train_loader)
        else:
            self.test_loader  = self.deploy_data_to_device(dataset.cameras.test_cam, device)
            self.cam_numb = len(self.test_loader)
            
    # 将数据部署到指定设备
    def deploy_data_to_device(self, cam_list, device):
        for cam_data in cam_list:
            for key, value in cam_data.__dict__.items(): 
                # 如果是tensor, 就放到self.device上面
                if isinstance(value, torch.Tensor):
                    setattr(cam_data, key, value.to(device))

        return cam_list
        
