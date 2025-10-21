import torch


class Generate_Optimizer():
    def __init__(self, system_info):
        self.system_info = system_info
        # 读取各种参数的设定学习速率
        # 高斯球的位置
        self.pos_lr_st = self.system_info['pos_lr_init']
        self.pos_lr_ed = self.system_info['pos_lr_final']
        self.pos_blank1 =  self.system_info['pos_lr_delay_mult']
        self.pos_blank2 =  self.system_info['pos_lr_max_steps']
        # 球谐函数
        self.shs_lr = self.system_info['shs_lr']
        # 光度
        self.op_lr = self.system_info['op_lr']
        # 尺度
        self.sc_lr = self.system_info['sc_lr']
        # 旋转
        self.rt_lr = self.system_info['rot_lr']
        # 外参 旋转
        self.se3_rt_lr = self.system_info['se3_rot_lr']
        # 外参 平移
        self.se3_ts_lr = self.system_info['se3_trans_lr']

        # self.system_info['lambda_dssim'] = cfg_info['optimization']['lambda_dssim']
        # self.system_info['opacity_reset_interval'] = cfg_info['optimization']['opacity_reset_interval']
        # self.system_info['percent_dense'] = cfg_info['optimization']['percent_dense']
        # self.system_info['densification_interval'] = cfg_info['optimization']['densification_interval']
        # self.system_info['densify_from_iter'] = cfg_info['optimization']['densify_from_iter']
        # self.system_info['densify_until_iter'] = cfg_info['optimization']['densify_until_iter']
        # self.system_info['densify_grad_threshold'] = cfg_info['optimization']['densify_grad_threshold']

    # 初始化优化器
    def init_optimizer(self, gs_model):
        # 获取当前模型的可学习参数
        pack_params = self.get_opt_parameters(gs_model)
        # 为每个参数分配学习速率
        param_for_opt = [{'params': pack_params["gs_pos"],  'lr': self.pos_lr_st, "name": "gs_pos"},
                         {'params': pack_params["gs_shs"],  'lr': self.shs_lr,    "name": "gs_shs"},
                         {'params': pack_params["gs_op"],   'lr': self.op_lr,     "name": "gs_op"},
                         {'params': pack_params["gs_sc"],   'lr': self.sc_lr,     "name": "gs_sc"},
                         {'params': pack_params["gs_rots"], 'lr': self.rt_lr,     "name": "gs_rots"}]
        # 生成优化器
        self.optimizer = torch.optim.Adam(param_for_opt, lr=0.0, eps=1e-15)

        return self.optimizer

    # 获取模型中的可学习参数
    def get_opt_parameters(self, gs_model, use_grad=True):
        pack_params = {}
        # 生成参数字典
        for name, param in gs_model.named_parameters():
            if name == "gs_scales":
                pack_params["gs_sc"] = param.requires_grad_(use_grad)
            if name == "gs_pos":
                pack_params["gs_pos"] = param.requires_grad_(use_grad)
            if name == "gs_shs":
                pack_params["gs_shs"] = param.requires_grad_(use_grad)
            if name == "gs_rots":
                pack_params["gs_rots"] = param.requires_grad_(use_grad)            
            if name == "gs_opacities":
                pack_params["gs_op"] = param.requires_grad_(use_grad)     

        return pack_params