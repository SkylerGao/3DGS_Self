import torch

import torch.nn as nn

from .cuda_setup import GS_cuda_tools

# 自定义高斯前向和反向计算
# 注意，这个类没有__init__
class Custom_Gaussian(torch.autograd.Function):
    
    # 前向计算，仅仅需要包含梯度需要反传的部分
    @staticmethod
    def forward(ctx, gs_pos, gs_shs, bg_color, max_deg , c2w, img_h, img_w):
        in_cam_o = c2w[:3, 3]
        gs_numb = gs_pos.shape[0]
        # 将可学习球谐函数参数转换为 RGB 颜色信息
        GS_cuda_tools.trans_rgb_from_shs(gs_pos, 
                                        in_cam_o,
                                        gs_shs,
                                        max_deg)
        # 渲染图像
        outputs = GS_cuda_tools.render_images_FW(gs_numb, 
                                                bg_color, 
                                                img_h, 
                                                img_w)

        # 渲染图像
        rendered_image = outputs[0].clamp(0, 1)

        ctx.save_for_backward(gs_pos, gs_shs)

        # 注意，根据 Pytorch 的 torch.autograd.Function 规范
        # 输出数据只能是元祖或者张量信息
        return rendered_image, outputs[1], outputs[2], outputs[3]
    
    @staticmethod
    # 注意，forward中有哪些输入，返回值就必须有哪些输出，没有输出也必须对应None
    def backward(ctx, grad_rendered_image, grad_depth, grad_opacity, grad_n_touched):
        print(">>> Entered backward!")  # <--- 这里打印
        gs_pos, gs_shs = ctx.saved_tensors
        print(grad_rendered_image)
        exit()
        
        return torch.zeros_like(gs_pos), torch.zeros_like(gs_shs), None, None, None, None, None