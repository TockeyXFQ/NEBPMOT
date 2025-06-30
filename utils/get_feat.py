# ------------------------------------------------------------------------
# Neural Enhanced Belief Propagation for Multiobject Tracking
# Copyright (c) 2025 MIngchao Liang. All Rights Reserved.
# Licensed under the MIT License [see LICENSE for details]
# ------------------------------------------------------------------------


import os
import sys
sys.path.append(os.path.dirname(__file__))

import numpy as np
import torch
import torch.nn.functional as func

def get_bilinear_feat(backbone_feat, local_pos):

    batch_size, num_max_targets, _ = local_pos.shape
    _, num_grids_x, num_grids_y, dim_feat = backbone_feat.shape

    local_ind_x = (local_pos[:, :, 0] - 0.3) / 0.6 + num_grids_x // 2
    local_ind_y = (local_pos[:, :, 1] - 0.3) / 0.6 + num_grids_y // 2

    local_ind_x[local_ind_x > num_grids_x - 1] = num_grids_x - 1
    local_ind_x[local_ind_x < 0] = 0
    local_ind_y[local_ind_y > num_grids_y - 1] = num_grids_y - 1
    local_ind_y[local_ind_y < 0] = 0

    feat_bilinear = torch.zeros(batch_size, num_max_targets, dim_feat, device = backbone_feat.device)

    for batch in range(batch_size):
        feat_x1 =  (torch.ceil(local_ind_x[batch, :, None]) - local_ind_x[batch, :, None]) * \
                    backbone_feat[batch, torch.floor(local_ind_x[batch, :]).long(), torch.floor(local_ind_y[batch, :]).long(), :] + \
                    (local_ind_x[batch, :, None] - torch.floor(local_ind_x[batch, :, None])) * \
                    backbone_feat[batch, torch.ceil(local_ind_x[batch, :]).long(), torch.floor(local_ind_y[batch, :]).long(), :]
        feat_x2 =  (torch.ceil(local_ind_x[batch, :, None]) - local_ind_x[batch, :, None])* \
                    backbone_feat[batch, torch.floor(local_ind_x[batch, :]).long(), torch.ceil(local_ind_y[batch, :]).long(), :] + \
                    (local_ind_x[batch, :, None] - torch.floor(local_ind_x[batch, :, None])) * \
                    backbone_feat[batch, torch.ceil(local_ind_x[batch, :]).long(), torch.ceil(local_ind_y[batch, :]).long(), :]
        feat_bilinear[batch, :, :] = (torch.ceil(local_ind_y[batch, :, None]) - local_ind_y[batch, :, None]) * feat_x1 + \
                                     (local_ind_y[batch, :, None] - torch.floor(local_ind_y[batch, :, None])) * feat_x2

    return feat_bilinear

def get_neighbor_feat(backbone_feat, local_pos):
    batch_size, num_max_targets, _ = local_pos.shape
    _, num_grids_x, num_grids_y, dim_feat = backbone_feat.shape
    local_ind_x = local_pos[:, :, 0] / 0.6 + num_grids_x // 2
    local_ind_y = local_pos[:, :, 1] / 0.6 + num_grids_y // 2

    local_ind_x[local_ind_x > num_grids_x - 1] = num_grids_x - 1
    local_ind_x[local_ind_x < 0] = 0
    local_ind_y[local_ind_y > num_grids_y - 1] = num_grids_y - 1
    local_ind_y[local_ind_y < 0] = 0

    backbone_feat_padded = func.pad(backbone_feat, (0, 0, 1, 1, 1, 1), 'constant', 0)
    local_ind_x_padded = torch.floor(local_ind_x).long() + 1
    local_ind_y_padded = torch.floor(local_ind_y).long() + 1

    feat_neighbor_list = []

    feat_bilinear = get_bilinear_feat(backbone_feat, local_pos)

    for batch in range(batch_size):
        feat_tmp_list = []
        for i in range(-1, 2):
            for j in range(-1, 2):
                # local_pos_tmp = local_pos.clone()
                # local_pos_tmp[:, :, 0] = local_pos_tmp[:, :, 0] + i * 0.6
                # local_pos_tmp[:, :, 1] = local_pos_tmp[:, :, 1] + j * 0.6
                # feat_bilinear = get_bilinear_feat(backbone_feat, local_pos_tmp)
                # feat_tmp_list.append(feat_bilinear[batch, :, :])
                feat_tmp_list.append(backbone_feat_padded[batch, local_ind_x_padded[batch, :] + i, local_ind_y_padded[batch, :] + j, :])
        feat_tmp = torch.stack(feat_tmp_list).permute(1, 0, 2).reshape(num_max_targets, 3, 3, dim_feat).contiguous()
        feat_tmp[:, 1, 1, :] = feat_bilinear[batch, :, :]
        feat_neighbor_list.append(feat_tmp)



    feat_neighbor = torch.stack(feat_neighbor_list)
    return feat_neighbor
