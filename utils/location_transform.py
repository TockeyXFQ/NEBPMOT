# ------------------------------------------------------------------------
# Neural Enhanced Belief Propagation for Multiobject Tracking
# Copyright (c) 2025 MIngchao Liang. All Rights Reserved.
# Licensed under the MIT License [see LICENSE for details]
# ------------------------------------------------------------------------


import torch

def get_local_pos(global_pos, ego_poses, cs_poses, rotate_only = False):
    batch_size, _ = ego_poses.shape

    ego_rot_matrix = torch.ones(batch_size, 2, 2, device = ego_poses.device)
    ego_rot_matrix[:, 0, 0] = torch.cos(ego_poses[:, 3])
    ego_rot_matrix[:, 0, 1] = torch.sin(ego_poses[:, 3])
    ego_rot_matrix[:, 1, 0] = -torch.sin(ego_poses[:, 3])
    ego_rot_matrix[:, 1, 1] = torch.cos(ego_poses[:, 3])
    
    cs_rot_matrix = torch.ones(batch_size, 2, 2, device = cs_poses.device)
    cs_rot_matrix[:, 0, 0] = torch.cos(cs_poses[:, 3])
    cs_rot_matrix[:, 0, 1] = torch.sin(cs_poses[:, 3])
    cs_rot_matrix[:, 1, 0] = -torch.sin(cs_poses[:, 3])
    cs_rot_matrix[:, 1, 1] = torch.cos(cs_poses[:, 3])

    num_dim = len(global_pos.shape)
    calibrated_pos = global_pos.clone()
    if not rotate_only:
        calibrated_pos[..., :2] = calibrated_pos[..., :2] - ego_poses[(slice(None),) + (None,) * (num_dim - 2) + (slice(2),)]
    calibrated_pos[..., :2] = torch.matmul(ego_rot_matrix[(slice(None),) + (None,) * (num_dim - 2) + (slice(None),) * 2], calibrated_pos[..., :2, None]).squeeze(-1)
    local_pos = calibrated_pos.clone()
    if not rotate_only:
        local_pos[..., :2] = local_pos[..., :2] - cs_poses[(slice(None),) + (None,) * (num_dim - 2) + (slice(2),)]
    local_pos[..., :2] = torch.matmul(cs_rot_matrix[(slice(None),) + (None,) * (num_dim - 2) + (slice(None),) * 2], local_pos[..., :2, None]).squeeze(-1)

    return local_pos
