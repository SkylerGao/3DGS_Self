import torch

# 坐标变换
class Coords_Func():

    # [Batch, HW, 3]->[Batch, HW, 4]
    @classmethod
    def world2hom(self, world_cord):
        X_hom = torch.cat([world_cord, torch.ones_like(world_cord[...,:1])], dim=-1)
        return X_hom     
    
    # world_cord: [batch, ..., 4]
    # pose: [batch, ..., 4, 4]
    @classmethod
    def world2cam(cls, world_cord, w2c):
        cam_cord = world_cord @ w2c.transpose(-2, -1)
        return cam_cord    
    
    # [Batch, HW, 4]->[Batch, HW, 3]
    @classmethod
    def hom2norm(cls, hom_cord):
        norm_cord = hom_cord[..., :3] / (hom_cord[..., 3:] + 1e-8)
        return norm_cord

    # [Batch, HW, 3]->[Batch, HW, 4]
    def cam2hom(self, cam_cord):
        X_hom = torch.cat([cam_cord, torch.ones_like(cam_cord[...,:1])], dim=-1)
        return X_hom
          
    # [Batch, HW, 2]->[Batch, HW, 3]
    def pix2hom(self, pixel_cord):
        X_hom = torch.cat([pixel_cord, torch.ones_like(pixel_cord[...,:1])], dim=-1)
        return X_hom

    # cam_cord: [batch, ..., 4]
    # intr_mat: [batch, ..., 3, 3]
    def cam2pix(self, cam_cord, intr_mat):
        hom_intr_mat = torch.cat([intr_mat, torch.zeros_like(intr_mat[...,:1])], dim=-1)
        pix_cord = hom_intr_mat @ cam_cord.transpose(-2, -1)
        # [N, 2, X]
        pix_cord = pix_cord[...,:2,:]/pix_cord[...,2:,:]
        pix_cord = pix_cord.transpose(-2, -1)

        return pix_cord
        
    # pix_cord: [batch, ..., 3]
    # intr_inv_mat: [batch, ..., 3, 3]
    def pix2cam(self, pix_cord, intr_inv_mat):
        intr_inv_mat = intr_inv_mat.transpose(-2, -1)
        cam_cord = pix_cord @ intr_inv_mat
        return cam_cord

    # cam_cord: [batch, ..., 4]
    # pose: [batch, ..., 4]
    def cam2world(self, cam_cord, c2w):
        pose_c2w = c2w[:, :3, :]
        # [batch, HW, 3]
        world_cord = cam_cord @ pose_c2w.transpose(-2, -1)

        return world_cord

    # RT 矩阵逆矩阵
    def inverse_RT(self, c2w_mat):
        # print(c2w_mat.shape)
        ori_R = c2w_mat[:, :3, :3]
        ori_t = c2w_mat[:, :3, 3:]
        ori_R_T = ori_R.transpose(-1, -2)
        # print(ori_R_T.shape, ori_t.shape)
        T_new = -ori_R_T @ ori_t
        T_w2c = torch.eye(4, device=c2w_mat.device)[None, ...].repeat(c2w_mat.shape[0], 1, 1)
        T_w2c[:, :3, :3] = ori_R_T
        T_w2c[:, :3, 3:] = T_new

        return T_w2c