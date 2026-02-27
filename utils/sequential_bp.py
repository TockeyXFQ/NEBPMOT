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

from scipy.optimize import linear_sum_assignment

def solve_dense(cost_matrix):
    """Drop-in replacement for lapsolver.solve_dense that handles NaN entries."""
    finite_mask = np.isfinite(cost_matrix)
    if not finite_mask.any():
        return np.array([], dtype=int), np.array([], dtype=int)
    big = np.nanmax(np.abs(cost_matrix[finite_mask])) * 1e6 + 1e9
    clean = np.where(finite_mask, cost_matrix, big)
    row_inds, col_inds = linear_sum_assignment(clean)
    valid = finite_mask[row_inds, col_inds]
    return row_inds[valid], col_inds[valid]

from location_transform import get_local_pos

def perform_prediction(particles_kinematic_prior,
                       prob_existence_prior,
                       targets_id,
                       scan_time,
                       parameters):

    batch_size, num_targets, num_particles, dim_state = particles_kinematic_prior.shape
    targets_mask = targets_id != -1

    # predict prob of existence
    prob_existence_predict = prob_existence_prior * parameters['prob_survival']

    # predict states
    particles_kinematic_predict = particles_kinematic_prior.clone()
    if parameters['linear_prediction']:
        F = torch.tensor([[1, 0, scan_time, 0],
                          [0, 1, 0, scan_time],
                          [0, 0, 1, 0],
                          [0, 0, 0, 1]], device = particles_kinematic_prior.device)
        W = torch.tensor([[scan_time ** 2 / 2, 0],
                          [0, scan_time ** 2 / 2],
                          [scan_time, 0],
                          [0, scan_time]], device = particles_kinematic_prior.device)

        particles_kinematic_predict[:, :, :, : 4] = torch.matmul(F, particles_kinematic_prior[:, :, :, : 4].unsqueeze(-1)).squeeze(-1) + \
        torch.randn(batch_size, num_targets, num_particles, 4, device = particles_kinematic_prior.device) * (torch.tensor(parameters['driving_var_xy2'], device = particles_kinematic_prior.device) ** 0.5)  
        
        if parameters['use_z']:
            raise ValueError('z prediction not implemented')

        particles_kinematic_predict[~targets_mask, :, :] = 0
    else:
        raise ValueError('nonliner prediction not implemented')

    return particles_kinematic_predict, prob_existence_predict

def generate_new_beliefs(measurements,
                         measurements_mask,
                         count_id,
                         parameters):

    batch_size, num_max_meas = measurements_mask.shape
    particles_kinematic_new = torch.zeros(batch_size, num_max_meas, parameters['num_particles'], 6, device = measurements.device) # [x, y, vx, vy, turn_rate, z]
    targets_id_new = torch.arange(num_max_meas, dtype = torch.long, device = measurements.device).repeat(batch_size, 1) + count_id
    targets_id_new[~measurements_mask] = -1

    particles_kinematic_new_list = []
    # -----------------------------
    # init x and y
    # -----------------------------

    particles_kinematic_new_list.append(measurements[measurements_mask, :][..., None, :2] +
        torch.randn(batch_size, num_max_meas, parameters['num_particles'], 2, device = measurements.device)[measurements_mask, :, :] * (parameters['meas_var_xy'] ** 0.5))

    # -----------------------------
    # init velocity
    # -----------------------------
    if parameters['use_velocity']:
        particles_kinematic_new_list.append(measurements[measurements_mask, :][..., None, 8 : 10] +
        torch.randn(batch_size, num_max_meas, parameters['num_particles'], 2, device = measurements.device)[measurements_mask, :, :] * (parameters['meas_var_velocity'] ** 0.5))
    else:
        particles_kinematic_new_list.append(torch.randn(batch_size, num_max_meas, parameters['num_particles'], 2, device = measurements.device)[measurements_mask, :, :] * (parameters['prior_var_velocity'] ** 0.5))

    # -----------------------------
    # init turn rate
    # -----------------------------
    particles_kinematic_new_list.append(torch.rand(batch_size, num_max_meas, parameters['num_particles'], 1, device = measurements.device)[measurements_mask, :] * np.pi * 2)

    # -----------------------------
    # init z
    # -----------------------------
    particles_kinematic_new_list.append(measurements[measurements_mask, :][..., None, [2]] +
                                        torch.randn(batch_size, num_max_meas, parameters['num_particles'], 1, device = measurements.device)[measurements_mask, :] * (parameters['meas_var_z'] ** 0.5))

    # convert list to tensor
    particles_kinematic_new[measurements_mask, :, :] = torch.cat(particles_kinematic_new_list, dim = -1)

    # -----------------------------
    # calculate input messages for new targets
    # -----------------------------
    integral_factor = torch.ones(batch_size, num_max_meas, device = measurements.device)
    constants = integral_factor * ((parameters['mean_newborn'] * parameters['birth_distribution']) / (parameters['mean_clutter'] * parameters['false_alarm_distribution']))
    message_new_in = torch.zeros_like(measurements_mask, dtype=torch.float)
    message_new_in[measurements_mask] = 1 + constants[measurements_mask]

    return particles_kinematic_new, targets_id_new, message_new_in, constants

def loopy_bp_da(message_in,
                message_new_in,
                prob_existence_new_deep,
                targets_mask,
                measurements_mask,
                dist_mask,
                threshold: float,
                num_bp_iter: int,
                num_gnn_iter: int,
                nebp = None,
                h_a = None,
                h_b = None):

    assert message_in.shape[0] == message_new_in.shape[0]
    assert message_in.shape[2] == message_new_in.shape[1] + 1
    assert num_bp_iter >= 0
    assert num_gnn_iter >= 0

    batch_size, num_max_meas = message_new_in.shape
    _, num_max_targets, _ = message_in.shape

    if h_a is None and h_b is None:
        h_a = torch.randn(1)
        h_b = torch.randn(1)

    message_out = torch.ones(batch_size, num_max_targets, num_max_meas, device = message_in.device)
    message_new_out = torch.ones_like(message_new_in)
    asso_prob = torch.ones_like(message_in)
    asso_prob_new = torch.ones_like(message_new_in)
    message_in_deep_scale = torch.ones_like(message_new_in)

    if num_max_meas == 0 or num_max_targets == 0 or num_bp_iter == 0:
        if nebp is not None:
            message_in_deep_scale = nebp.node_s(torch.cat([h_b, message_new_in[:, :, None]], dim = -1)).squeeze(-1)
        return message_out, message_new_out, asso_prob, asso_prob_new, message_in, message_in.unsqueeze(1), message_in_deep_scale, h_a, h_b

    message_in_ori = message_in.clone()
    message_in = message_in / torch.sum(message_in, dim = -1, keepdim = True)
    message_in_deep_iter = message_in.clone().unsqueeze(1)
    message_in_deep_scale_iter = message_in.clone().unsqueeze(1)
    message_in_deep_list = []
    message_in_deep_scale_list = []
    message_out_deep = message_in.clone()
    mu_ba = torch.ones(batch_size, num_max_targets, num_max_meas, device = message_in.device)

    total_mask = torch.logical_and(targets_mask[:, :, None], measurements_mask[:, None, :])

    # ----------------------------------------
    # conventional BP
    # ----------------------------------------
    if nebp is None:
        for i in range(num_bp_iter):
            mu_ba_old = mu_ba.clone()

            mu_ab = message_in[:, :, 1:] / (torch.sum(message_in[:, :, 1:] * mu_ba, dim = 2, keepdim = True) - message_in[:, :, 1:] * mu_ba + message_in[:, :, [0]] + 1e-7)
            mu_ba = total_mask.float() / (torch.sum(mu_ab, dim = 1, keepdim = True) - mu_ab + message_new_in[:, None, :] + 1e-7)

            assert torch.all(mu_ab[~total_mask] == 0)
            assert torch.all(mu_ba[~total_mask] == 0), 'mu_ba is {:.4f}'.format(torch.sum(torch.abs(mu_ba[~total_mask])))

            improvements = (torch.sum((mu_ba_old - mu_ba) ** 2, dim = [1, 2]) / torch.sum(total_mask.float(), dim = [1, 2])) ** 0.5
            if torch.all(improvements < threshold):
                break

    # ----------------------------------------
    # NEBP
    # ----------------------------------------
    else:
        for i in range(num_bp_iter):
            mu_ba_old = mu_ba.clone()

            mu_ab = message_in[:, :, 1:] / (torch.sum(message_in[:, :, 1:] * mu_ba, dim = 2, keepdim = True) - message_in[:, :, 1:] * mu_ba + message_in[:, :, [0]] + 1e-7)
            mu_ba = total_mask.float() / (torch.sum(mu_ab, dim = 1, keepdim = True) - mu_ab + message_new_in[:, None, :] + 1e-7)

            assert torch.all(mu_ab[~total_mask] == 0)
            assert torch.all(mu_ba[~total_mask] == 0), 'mu_ba is {:.4f}'.format(torch.sum(torch.abs(mu_ba[~total_mask])))

            improvements = (torch.sum((mu_ba_old - mu_ba) ** 2, dim = [1, 2]) / torch.sum(total_mask.float(), dim = [1, 2])) ** 0.5
            if torch.all(improvements < threshold):
                break

        message_in_deep = torch.zeros(batch_size, num_max_targets, num_max_meas + 1, device = h_a.device)
        message_in_deep_iter = message_in_deep[:, None, :, :]
        message_in_deep_scale = torch.ones(batch_size, num_max_meas, device = h_b.device)
        for _ in range(num_gnn_iter):
            for _ in range(3):
                mu_ba_ = mu_ba.clone()
                mu_ab_ = mu_ab.clone()
                h_a, h_b, _, _, _, _, message_in_deep, message_in_deep_scale = nebp(h_a, h_b, mu_ab_, mu_ba_,
                                                     mu_a = message_in, mu_b = message_new_in, mask = total_mask, dist_mask = dist_mask)
                with torch.no_grad():
                    tmp = message_in_deep[:, :, 1 :].clone()
                    tmp[~dist_mask] = -10
                    message_in_deep[:, :, 1 :] = tmp

                message_in_deep_list.append((message_in_deep).clone())
                message_in_deep_scale_list.append((message_in_deep_scale).clone())
            
            message_in_deep_scale_expanded = torch.cat([torch.ones(batch_size, num_max_targets, 1, device = h_b.device),
                                                        message_in_deep_scale[:, None, :].expand(-1, num_max_targets, -1) ], dim = -1)

            prob_existence_new_deep_expanded = torch.cat([torch.ones(batch_size, num_max_targets, 1, device = h_b.device),
                                                            prob_existence_new_deep[:, None, :].expand(-1, num_max_targets, -1) ], dim = -1)
            message_in = func.relu(prob_existence_new_deep_expanded * message_in + func.relu(message_in_deep) )
            message_new_in = 1 + (message_new_in - 1) * prob_existence_new_deep
            
            message_in_deep_iter = torch.stack(message_in_deep_list).transpose(0, 1)
            message_in_deep_scale_iter = torch.stack(message_in_deep_scale_list).transpose(0, 1)

            message_in_ = message_in.clone()

            for _ in range(num_bp_iter):
                mu_ba_old = mu_ba.clone()

                mu_ab = message_in[:, :, 1:] / (torch.sum(message_in[:, :, 1:] * mu_ba, dim = 2, keepdim = True) - message_in[:, :, 1:] * mu_ba + message_in[:, :, [0]] + 1e-7)
                mu_ba = total_mask.float() / (torch.sum(mu_ab, dim = 1, keepdim = True) - mu_ab + message_new_in[:, None, :] + 1e-7)

                assert torch.all(mu_ab[~total_mask] == 0)
                assert torch.all(mu_ba[~total_mask] == 0), 'mu_ba is {:.4f}'.format(torch.sum(torch.abs(mu_ba[~total_mask])))

                improvements = (torch.sum((mu_ba_old - mu_ba) ** 2, dim = [1, 2]) / torch.sum(total_mask.float(), dim = [1, 2])) ** 0.5
                if torch.all(improvements < threshold):
                    break
        
        # ----------------------------------------
        # shape feature only
        # ----------------------------------------
        if num_gnn_iter == 0:
            prob_existence_new_deep_expanded = torch.cat([torch.ones(batch_size, num_max_targets, 1, device = h_b.device),
                                                            prob_existence_new_deep[:, None, :].expand(-1, num_max_targets, -1) ], dim = -1)
            message_in = func.relu(prob_existence_new_deep_expanded * message_in)
            message_new_in = 1 + (message_new_in - 1) * prob_existence_new_deep

            for _ in range(num_bp_iter):
                mu_ba_old = mu_ba.clone()

                mu_ab = message_in[:, :, 1:] / (torch.sum(message_in[:, :, 1:] * mu_ba, dim = 2, keepdim = True) - message_in[:, :, 1:] * mu_ba + message_in[:, :, [0]] + 1e-7)
                mu_ba = total_mask.float() / (torch.sum(mu_ab, dim = 1, keepdim = True) - mu_ab + message_new_in[:, None, :] + 1e-7)

                assert torch.all(mu_ab[~total_mask] == 0)
                assert torch.all(mu_ba[~total_mask] == 0), 'mu_ba is {:.4f}'.format(torch.sum(torch.abs(mu_ba[~total_mask])))

                improvements = (torch.sum((mu_ba_old - mu_ba) ** 2, dim = [1, 2]) / torch.sum(total_mask.float(), dim = [1, 2])) ** 0.5
                if torch.all(improvements < threshold):
                    break
        


    asso_prob[:, :, 0] = message_in[:, :, 0]
    asso_prob[:, :, 1:] = message_in[:, :, 1:] * mu_ba
    asso_prob = asso_prob / (torch.sum(asso_prob, dim = -1, keepdim = True) + 1e-6)

    asso_prob_new = message_new_in / (torch.sum(mu_ab, dim = -2) + message_new_in)

    message_out = mu_ba

    message_new_out = measurements_mask.float() / (torch.sum(mu_ab, dim = -2) + measurements_mask.float() + 1e-7)

    assert torch.all(message_out[~total_mask] == 0)
    assert torch.all(message_new_out[~measurements_mask] == 0)


    return message_out, message_new_out, asso_prob, asso_prob_new, \
           message_in, message_in_deep_iter, message_in_deep_scale, h_a, h_b


def sequential_bp(particles_kinematic_prior,
                  prob_existence_prior,
                  prob_detection,
                  targets_id,
                  measurements,
                  measurements_mask,
                  motion_feat_existing,
                  app_feat_existing,
                  motion_feat_new,
                  app_feat_new,
                  scan_time,
                  count_id: int,
                  parameters: dict,
                  nebp = None,
                  dynamic_pd = False,
                  affinity_gt = None,
                  ground_truths_label_new = None,
                  mode = 'val'):

    assert isinstance(count_id, int) and count_id >= 0
    assert mode in ['train', 'val']

    targets_mask = targets_id != -1

    particles_kinematic_predict, prob_existence_predict \
        = perform_prediction(particles_kinematic_prior = particles_kinematic_prior,
                             prob_existence_prior = prob_existence_prior,
                             targets_id = targets_id,
                             scan_time = scan_time,
                             parameters = parameters)

    particles_kinematic_new, targets_id_new, message_new_in, constants \
     = generate_new_beliefs(measurements,
                            measurements_mask,
                            count_id,
                            parameters)


    batch_size, num_max_meas, dim_meas = measurements.shape
    _, num_max_targets, _, dim_state = particles_kinematic_prior.shape

    log_likelihood = torch.zeros(batch_size, num_max_targets, num_max_meas, parameters['num_particles'], device = particles_kinematic_prior.device)
    log_likelihood_mask = torch.logical_and(targets_mask.unsqueeze(-1), measurements_mask.unsqueeze(-2))

    if not dynamic_pd:
        constant_factor = 1 / (2 * np.pi * parameters['meas_var_xy']) \
            * parameters['prob_detection'] \
            / (parameters['mean_clutter'] * parameters['false_alarm_distribution'])
        parameters['prob_detection'] = parameters['prob_detection'] * torch.ones_like(targets_mask)
    else:
        constant_factor = 1 / (2 * np.pi * parameters['meas_var_xy']) \
            * prob_detection.unsqueeze(-1) \
            / (parameters['mean_clutter'] * parameters['false_alarm_distribution'])
        parameters['prob_detection'] = prob_detection

    # -----------------------------
    # log likelihood of x
    # -----------------------------

    log_likelihood_x = (particles_kinematic_predict[:, :, :, 0][:, :, None, :] - measurements[:, :, 0][:, None, :, None]) ** 2 * (- 1 / (2 * parameters['meas_var_xy']))
    log_likelihood_x[~log_likelihood_mask, :] = 0

    # -----------------------------
    # log likelihood of y
    # -----------------------------

    log_likelihood_y = (particles_kinematic_predict[:, :, :, 1][:, :, None, :] - measurements[:, :, 1][:, None, :, None]) ** 2 * (- 1 / (2 * parameters['meas_var_xy']))
    log_likelihood_y[~log_likelihood_mask, :] = 0

    log_likelihood = log_likelihood_x + log_likelihood_y


    # -----------------------------
    # log likelihood of z
    # -----------------------------
    if parameters['use_z']:
        log_likelihood_z = (particles_kinematic_predict[:, :, :, 5][:, :, None, :] - measurements[:, :, 2][:, None, :, None]) ** 2 * (- 1 / (2 * parameters['meas_var_z']))
        log_likelihood_z[~log_likelihood_mask, :] = 0

        log_likelihood = log_likelihood + log_likelihood_z
        constant_factor = constant_factor * (1 / (2 * np.pi * parameters['meas_var_z']) ** 0.5)

    # -----------------------------
    # log_likelihood of velocity
    # -----------------------------
    if parameters['use_velocity']:

        log_likelihood_velocity = torch.sum((particles_kinematic_predict[:, :, :, 2 : 4][:, :, None, :, :] - measurements[:, :, 8 : 10][:, None, :, None, :]) ** 2, dim = -1) * (- 1 / (2 * parameters['meas_var_velocity']))
        log_likelihood_velocity[~log_likelihood_mask, :] = 0


        log_likelihood = log_likelihood + log_likelihood_velocity
        constant_factor = constant_factor * (1 / (2 * np.pi * parameters['meas_var_velocity']))

    likelihood = torch.exp(log_likelihood)
    likelihood[~log_likelihood_mask, :] = 0
    
    if ground_truths_label_new is not None:
        likelihood = likelihood * ground_truths_label_new[:, None, :, None]

    # -----------------------------
    # calculate dist mask
    # ----------------------------- 
    estimations_predict = torch.mean(particles_kinematic_predict, dim = -2)

    dist_mask = torch.ones(batch_size, num_max_targets, num_max_meas, device = log_likelihood.device, dtype = torch.bool)

    # -----------------------------
    # calculate input message for existing targets
    # -----------------------------
    message_in = torch.zeros(batch_size, num_max_targets, num_max_meas + 1, device = log_likelihood.device)
    message_in[:, :, 0] = 1 - parameters['prob_detection']
    message_in[:, :, 1 :] = torch.mean(likelihood, dim = -1) * constant_factor

    assert torch.all(log_likelihood[~log_likelihood_mask, :] == 0)
    assert torch.all(message_in[:, :, 1:][~log_likelihood_mask] == 0)

    message_in = message_in * prob_existence_predict.unsqueeze(-1)
    message_in[:, :, 0] = message_in[:, :, 0] + (1 - prob_existence_predict)

    asso_prob_single = message_in / torch.sum(message_in, dim = -1, keepdim = True)

    if affinity_gt is not None:
        message_in = message_in / torch.sum(message_in, dim = -1, keepdim = True)
        message_in = message_in * 0.5 + affinity_gt * 0.5 + 1e-6
        message_in = message_in / torch.sum(message_in, dim = -1, keepdim = True)

    prob_existence_new_deep = torch.ones_like(measurements_mask, dtype = torch.float)
    h_a, h_b = None, None
    if nebp is not None:
        prob_existence_new_deep = nebp.new_mlp(torch.cat([app_feat_new, measurements[:, :, [7]]], dim = -1)).squeeze(-1)
        
        threshold = parameters['prob_new_deep_threshold']
        scale = parameters['prob_new_deep_scale']
        if mode == 'val':
            if scale is None:
                prob_existence_new_deep[prob_existence_new_deep < threshold] = 0
                prob_existence_new_deep[prob_existence_new_deep >= threshold] = 1
            else:
                shift = np.log(threshold / (1 - threshold))
                prob_existence_new_deep_logit = torch.log(prob_existence_new_deep / (1 - prob_existence_new_deep))
                prob_existence_new_deep = torch.sigmoid(scale * (prob_existence_new_deep_logit - shift))
        
        h_a = torch.cat([motion_feat_existing, app_feat_existing], dim = -1)
        h_b = torch.cat([motion_feat_new, app_feat_new], dim = -1)

    # -----------------------------
    # loopy bp for da
    # -----------------------------
    message_out, message_new_out, asso_prob, asso_prob_new, \
    message_in_nebp, message_in_deep, message_in_deep_scale, \
    h_a, h_b = \
        loopy_bp_da(message_in = message_in,
                    message_new_in = message_new_in,
                    prob_existence_new_deep = prob_existence_new_deep,
                    targets_mask = targets_mask,
                    measurements_mask = measurements_mask,
                    dist_mask = dist_mask,
                    threshold = parameters['threshold_bp'],
                    num_bp_iter = parameters['num_bp_iter'],
                    num_gnn_iter = parameters['num_gnn_iter'],
                    nebp = nebp,
                    h_a = h_a,
                    h_b = h_b)

    asso_prob_single_nebp = message_in_nebp / torch.sum(message_in_nebp, dim = -1, keepdim = True)
    asso_prob_single_deep = message_in_deep


    # -----------------------------
    # update likelihood
    # -----------------------------
    message_in_tmp = torch.zeros(batch_size, num_max_targets, num_max_meas + 1, device = log_likelihood.device)
    message_in_tmp[:, :, 0] = 1 - parameters['prob_detection']
    message_in_tmp[:, :, 1 :] = torch.mean(likelihood, dim = -1) * constant_factor

    message_in_nebp_tmp = message_in_nebp * \
                        (((1 - parameters['prob_detection']) * prob_existence_predict).unsqueeze(-1) + (1 - prob_existence_predict.unsqueeze(-1)) ) / \
                        (message_in_nebp[:, :, [0]] + 1e-6)
    message_in_nebp_tmp[:, :, 0] = message_in_nebp_tmp[:, :, 0] - (1 - prob_existence_predict)
    message_in_nebp_tmp = message_in_nebp_tmp / (prob_existence_predict.unsqueeze(-1) + 1e-6)

    likelihood = likelihood * (message_in_nebp_tmp / (message_in_tmp + 1e-6))[:, :, 1:, None]

    # -----------------------------
    # update existing targets
    # -----------------------------
    weights = torch.sum(message_out.unsqueeze(-1) * likelihood, dim = -2) * constant_factor + (1 - parameters['prob_detection'].unsqueeze(-1)) # [batch_size, num_max_targets, num_particles]
    resample_indices = torch.multinomial(weights[targets_mask, :], parameters['num_particles'], replacement = True)
    particles_kinematic_posterior = torch.zeros_like(particles_kinematic_predict)
    particles_kinematic_posterior[targets_mask, :, :] = torch.gather(particles_kinematic_predict[targets_mask, :, :], dim = 1,
                                                                     index = resample_indices.unsqueeze(-1).expand(-1, -1, dim_state))

    weights_normalized = weights / (torch.sum(weights, dim = -1, keepdim = True))

    estimations_posterior = torch.sum(weights_normalized[..., None] * particles_kinematic_predict, dim = -2)

    alive_update = torch.mean(weights[targets_mask, :], dim = -1)
    alive_tmp = prob_existence_predict[targets_mask] * alive_update
    dead_tmp = 1 - prob_existence_predict[targets_mask]
    prob_existence_posterior = torch.zeros_like(prob_existence_predict)
    prob_existence_posterior[targets_mask] = alive_tmp / (alive_tmp + dead_tmp)



    tracking_score = torch.zeros_like(targets_mask).float()
    prob_detection_update = prob_detection.clone()
    tracking_score_new = measurements[:, :, 7].clone() # mesurement score
    prob_detection_new = measurements[:, :, 7].clone()
    for batch in range(batch_size):
        dist_matrix = torch.sum((estimations_posterior[batch, :, None, 0 : 2] - measurements[batch, None, :, 0 : 2]) ** 2, dim = -1) ** 0.5
        asso_prob_batch = torch.log(asso_prob[batch, :, 1:].clone() + 1e-6)
        asso_prob_batch[dist_matrix > 2] = float('nan')
        asso_prob_batch[prob_existence_posterior[batch, :] < 0.5, :] = float('nan')
        row_inds, col_inds = solve_dense(-asso_prob_batch.detach().cpu().numpy())
        tracking_score[batch, row_inds] = measurements[batch, col_inds, 7]
        tracking_score_new[batch, col_inds] = 0
        prob_detection_update[batch, row_inds] = measurements[batch, col_inds, 7]
    tracking_score[~targets_mask] = 0
    prob_detection_update[~targets_mask] = 0

    # -----------------------------
    # update new targets
    # -----------------------------
    constants = constants * prob_existence_new_deep # update false alarm dist
    prob_existence_new = message_new_out * constants / (message_new_out * constants + 1)
    estimations_new = measurements


    return particles_kinematic_posterior, estimations_posterior, prob_existence_posterior, tracking_score, prob_detection_update, targets_id, \
        particles_kinematic_new, estimations_new, prob_existence_new, tracking_score_new, prob_detection_new, targets_id_new, \
        asso_prob, asso_prob_new, asso_prob_single_nebp, asso_prob_single_deep, message_in_deep_scale, prob_existence_new_deep
