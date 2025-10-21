from pathlib import Path
import yaml
import os
import time

# 加载配置参数类
class Load_config():
    def __init__(self, args):
        # 读取终端输入的信息
        self.system_info = self.load_terminal(args)
        # 根据数据集读取不同的yaml配置文件
        self.system_info = self.load_yaml(self.system_info['dataset'])
        # 生成时间后缀，创建根目录以区别不同的训练实验
        nowtime = time.strftime("%Y-%m-%d-%H-%M-%S", time.localtime())
        # 保存成项目的时间戳
        self.system_info["timestamp"] = nowtime

    # 读取终端信息函数
    def load_terminal(self, args):
        # 定义系统字典
        system_info={}
        # 训练还是测试
        if args.demo:
            system_info['train'] = False
        else:
            system_info['train'] = True
        # tensorboard 是否可用
        system_info['tb_available'] = args.tensorboard
        # 当前的数据集类型
        system_info['dataset'] = args.dataset

        return system_info
    
    # 读取yaml文件信息
    def load_yaml(self, data_type='synthetic'):
        # 读取不同类型的数据集
        if data_type == 'synthetic':
            yaml_path = os.path.join(Path('config'), Path("config_synthetic.yaml"))
            # 读取相应的config文件并返回配置
            self.system_info = self.load_synthetic(yaml_path)

        elif data_type == 'mipnerf360':
            yaml_path = os.path.join(Path('config'), Path("config_mipnerf360.yaml"))

        else:
            print("Unsupport Data Type !!")
            exit()
        
        return self.system_info

    def load_synthetic(self, yaml_path):
        # 读取yaml文件
        with open(yaml_path, 'r', encoding='utf-8') as f:
            cfg_info = yaml.load(f, Loader=yaml.FullLoader)
            ######################## 模型参数 ########################
            self.system_info['sh_degree'] = cfg_info['model']['sh_degree']
            self.system_info['source_path'] = cfg_info['model']['source_path']
            self.system_info['out_path'] = cfg_info['model']['out_path']
            self.system_info['load_path'] = cfg_info['model']['load_path']
            self.system_info['scene_name'] = cfg_info['model']['scene_name']
            self.system_info['white_background'] = cfg_info['model']['white_background']
            self.system_info['eval_mode'] = cfg_info['model']['eval_mode']
            self.system_info['device'] = cfg_info['model']['device']
            self.system_info['near'] = cfg_info['model']['near']
            self.system_info['far'] = cfg_info['model']['far']
            self.system_info['use_pca'] = cfg_info['model']['use_pca']
            ######################## 刚体变换的参数 ########################
            self.system_info['learn_rot'] = cfg_info['rigid']['learn_rot']
            self.system_info['learn_trans'] = cfg_info['rigid']['learn_trans']
            self.system_info['noise_rot'] = cfg_info['rigid']['noise_rot']
            self.system_info['noise_trans'] = cfg_info['rigid']['noise_trans']
            self.system_info['scale_noise_rot'] = cfg_info['rigid']['scale_noise_rot']
            self.system_info['scale_noise_trans'] = cfg_info['rigid']['scale_noise_trans']
            ######################## 优化器参数 ########################
            self.system_info['total_iterations'] = cfg_info['optimization']['total_iterations']
            self.system_info['pos_lr_init'] = cfg_info['optimization']['pos_lr_init']
            self.system_info['pos_lr_final'] = cfg_info['optimization']['pos_lr_final']
            self.system_info['pos_lr_delay_mult'] = cfg_info['optimization']['pos_lr_delay_mult']
            self.system_info['pos_lr_max_steps'] = cfg_info['optimization']['pos_lr_max_steps']
            self.system_info['shs_lr'] = cfg_info['optimization']['shs_lr']
            self.system_info['op_lr'] = cfg_info['optimization']['op_lr']
            self.system_info['sc_lr'] = cfg_info['optimization']['sc_lr']
            self.system_info['rot_lr'] = cfg_info['optimization']['rot_lr']
            self.system_info['se3_rot_lr'] = cfg_info['optimization']['se3_rot_lr']
            self.system_info['se3_trans_lr'] = cfg_info['optimization']['se3_trans_lr']
            self.system_info['lambda_dssim'] = cfg_info['optimization']['lambda_dssim']
            self.system_info['opacity_reset_interval'] = cfg_info['optimization']['opacity_reset_interval']
            self.system_info['percent_dense'] = cfg_info['optimization']['percent_dense']
            self.system_info['densification_interval'] = cfg_info['optimization']['densification_interval']
            self.system_info['densify_from_iter'] = cfg_info['optimization']['densify_from_iter']
            self.system_info['densify_until_iter'] = cfg_info['optimization']['densify_until_iter']
            self.system_info['densify_grad_threshold'] = cfg_info['optimization']['densify_grad_threshold']
            self.system_info['init_points_numb'] = cfg_info['optimization']['init_points_numb']
            ######################## 管道配置参数 ########################
            self.system_info['convert_SHs_python'] = cfg_info['pipeline']['convert_SHs_python']
            self.system_info['compute_cov3D_python'] = cfg_info['pipeline']['compute_cov3D_python']
            self.system_info['debug'] = cfg_info['pipeline']['debug']
            self.system_info['save_iterations'] =cfg_info['pipeline']['save_iterations']
        
        return self.system_info