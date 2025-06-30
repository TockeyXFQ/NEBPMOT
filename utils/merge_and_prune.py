# ------------------------------------------------------------------------
# Neural Enhanced Belief Propagation for Multiobject Tracking
# Copyright (c) 2025 MIngchao Liang. All Rights Reserved.
# Licensed under the MIT License [see LICENSE for details]
# ------------------------------------------------------------------------


import os
import sys
sys.path.append(os.path.dirname(__file__))

import torch

def merge_and_prune(particles_kinematic,
                    estimations,
                    prob_existence,
                    track_length,
                    asso_prob,
                    tracking_score,
                    prob_detection,
                    targets_id,
                    ground_truths_id,
                    particles_kinematic_new,
                    estimations_new,
                    prob_existence_new,
                    track_length_new,
                    asso_prob_new,
                    tracking_score_new,
                    prob_detection_new,
                    targets_id_new,
                    ground_truths_id_new,
                    prob_existence_new_deep,
                    parameters):

    batch_size, num_max_targets, _, dim_state = particles_kinematic.shape

    pruning_threshold = parameters['threshold_pruning']
    targets_id[prob_existence < pruning_threshold] = -1
    ground_truths_id[prob_existence < pruning_threshold] = -1

    dist_threshold = torch.min(estimations_new[:, :, 3 : 5], dim = -1)[0]
    dist_threshold[dist_threshold > 2] = 2
    # dist_threshold[dist_threshold < 0.6] = 0.6
    dist_matrix = torch.sum((estimations[:, :, None, 0 : 2] -
                             estimations_new[:, None, :, 0 : 2]) ** 2, 
                             dim = -1) ** 0.5
    dist_mask = torch.any(torch.logical_and(dist_matrix - dist_threshold[:, None, :] < 0, (targets_id != -1)[:, :, None]), dim = -2)

    pruning_threshold_new = 1 / (1 + parameters['mean_clutter'] / parameters['mean_newborn']) * parameters['threshold_pruning_new_ratio']
    mask_tmp = torch.logical_or(asso_prob_new < parameters['threshold_pruning_new_ratio'], prob_existence_new < pruning_threshold)
    targets_id_new[mask_tmp] = -1
    ground_truths_id_new[mask_tmp] = -1

    # -----------------------------
    # merge new and existing targets
    # -----------------------------
    particles_kinematic_all = torch.cat([particles_kinematic, particles_kinematic_new], dim = 1)
    prob_existence_all = torch.cat([prob_existence, prob_existence_new], dim = 1)
    track_length_all = torch.cat([track_length, track_length_new], dim = 1)
    targets_id_all = torch.cat([targets_id, targets_id_new], dim = 1)
    tracking_score_all = torch.cat([tracking_score, tracking_score_new], dim = 1)
    prob_detection_all = torch.cat([prob_detection, prob_detection_new], dim = 1)
    ground_truths_id_all = torch.cat([ground_truths_id, ground_truths_id_new], dim = 1)
    asso_prob_all = torch.cat([1 - asso_prob[:, :, 0], asso_prob_new], dim = 1)

    targets_mask_all = targets_id_all != -1

    _, indices = torch.sort(targets_mask_all.float(), dim = 1, descending = True)


    particles_kinematic_all = particles_kinematic_all.scatter(dim = 1, index = indices[:, :, None, None].expand(-1, -1, parameters['num_particles'], dim_state), src = particles_kinematic_all)
    prob_existence_all = prob_existence_all.scatter(dim = 1, index = indices, src = prob_existence_all)
    track_length_all = track_length_all.scatter(dim = 1, index = indices, src = track_length_all)
    targets_id_all = targets_id_all.scatter(dim = 1, index = indices, src = targets_id_all)
    tracking_score_all = tracking_score_all.scatter(dim = 1, index = indices, src = tracking_score_all)
    prob_detection_all = prob_detection_all.scatter(dim = 1, index = indices, src = prob_detection_all)
    targets_mask_all = targets_mask_all.scatter(dim = 1, index = indices, src = targets_mask_all)
    ground_truths_id_all = ground_truths_id_all.scatter(dim = 1, index = indices, src = ground_truths_id_all)
    asso_prob_all = asso_prob_all.scatter(dim = 1, index = indices, src = asso_prob_all)

    particles_kinematic_all = particles_kinematic_all[:, torch.any(targets_mask_all, dim = 0), :, :]
    prob_existence_all = prob_existence_all[:, torch.any(targets_mask_all, dim = 0)]
    track_length_all = track_length_all[:, torch.any(targets_mask_all, dim = 0)]
    targets_id_all = targets_id_all[:, torch.any(targets_mask_all, dim = 0)]
    tracking_score_all = tracking_score_all[:, torch.any(targets_mask_all, dim = 0)]
    prob_detection_all = prob_detection_all[:, torch.any(targets_mask_all, dim = 0)]
    ground_truths_id_all = ground_truths_id_all[:, torch.any(targets_mask_all, dim = 0)]
    asso_prob_all = asso_prob_all[:, torch.any(targets_mask_all, dim = 0)]

    return particles_kinematic_all, prob_existence_all, track_length_all, tracking_score_all, prob_detection_all, \
            targets_id_all, ground_truths_id_all, asso_prob_all
