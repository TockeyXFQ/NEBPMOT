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
import torch.nn as nn

def save_estimations_by_scene(estimations,
                              tracking_score,
                              prob_existence,
                              targets_id,
                              ground_truths_id = None):

    num_steps = len(estimations)
    targets_id_set = set()

    batch_size, _ = targets_id[0].shape
    assert batch_size == 1

    for step in range(num_steps):
        targets_id_step = targets_id[step + 1]
        targets_id_set.update(targets_id_step.squeeze(0).detach().cpu().numpy().tolist())

    num_est = len(targets_id_set)

    id_map = dict(zip(targets_id_set, range(num_est)))
    estimations_tensor = torch.empty(num_est, num_steps, 10)
    estimations_tensor[:, :, :] = float('nan')

    for step in range(num_steps):
        estimations_step = estimations[step].squeeze(0).detach().cpu()
        prob_existence_step = prob_existence[step + 1].squeeze(0).detach().cpu()
        tracking_score_step = tracking_score[step].squeeze(0).detach().cpu()
        targets_id_step = targets_id[step + 1].squeeze(0).detach().cpu()

        if ground_truths_id is not None:
            ground_truths_id_step = ground_truths_id[step + 1].squeeze(0).detach().cpu()
        else:
            ground_truths_id_step = -torch.ones_like(prob_existence_step)

        targets_id_step_mapped = targets_id_step.clone()

        if targets_id_step_mapped.numel() > 0:
            targets_id_step_mapped = targets_id_step_mapped.apply_(id_map.get)

            estimations_tensor[targets_id_step_mapped, step, 0 : 3] = estimations_step[:, [0, 1, 5]]
            estimations_tensor[targets_id_step_mapped, step, 3 : 6] = 2
            estimations_tensor[targets_id_step_mapped, step, 6] = 0
            estimations_tensor[targets_id_step_mapped, step, 7] = tracking_score_step
            estimations_tensor[targets_id_step_mapped, step, 8] = prob_existence_step
            estimations_tensor[targets_id_step_mapped, step, 9] = ground_truths_id_step.float()


    return estimations_tensor
