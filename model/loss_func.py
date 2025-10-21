import torch

class Generate_Loss():
    def __init__(self, system_info):
        self.system_info = system_info
    
    # 生成损失
    def get_loss(self, model_out, cam_data):
        # 真值图片
        gt_rgbs = cam_data.img_gt
        # 预测图片
        # {"pd_colors": rendered_image, "pd_depth": outputs[1], "pd_opaticy": outputs[2], "pd_n_touched": outputs[3]}
        pd_rgbs = model_out[0]
        # 计算L1损失
        loss_p1 = self.photometric_l1_loss(pd_rgbs, gt_rgbs)

        return loss_p1
    
    def photometric_l1_loss(self, pd_in, gt_in):
        l1_photometric = torch.abs((pd_in - gt_in)).mean()
        return l1_photometric

    def photometric_l2_loss(self, pd_in, gt_in):
        l2_photometric = ((pd_in - gt_in) ** 2).mean()
        return l2_photometric
    