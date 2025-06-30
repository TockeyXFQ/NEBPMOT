# ------------------------------------------------------------------------
# Neural Enhanced Belief Propagation for Multiobject Tracking
# Copyright (c) 2025 MIngchao Liang. All Rights Reserved.
# Licensed under the MIT License [see LICENSE for details]
# ------------------------------------------------------------------------

import os
import sys
sys.path.append(os.path.dirname(__file__))
path_to_c = os.path.abspath(os.path.join(os.path.dirname(__file__), './CenterPoint'))
# Add this path to the beginning of Python's search paths
if path_to_c not in sys.path:
    sys.path.insert(0, path_to_c)

import random
import argparse
import numpy as np
import json
import time
from datetime import datetime
from lapsolver import solve_dense
from copy import deepcopy

import torch
import torch.nn as nn
import torch.nn.functional as func
from torch.utils.data import Dataset, DataLoader
# import torch.multiprocessing
# torch.multiprocessing.set_sharing_strategy('file_system')

from tqdm import tqdm

from nuscenes.utils.splits import create_splits_scenes

from utils.nuScenes_dataset import nuScenes_detection_dataset, collate
from utils.sequential_bp import sequential_bp
from utils.gnn import DA_GNN
from utils.save_estimations_by_scene import save_estimations_by_scene
from utils.location_transform import get_local_pos
from utils.get_feat import get_bilinear_feat, get_neighbor_feat
from utils.ground_truth_assignment import get_ground_truth_affinity, assign_ground_truth_id
from utils.merge_and_prune import merge_and_prune

from CenterPoint.tools.create_model import create_model

TRACKING_NAMES = ['bicycle', 'bus', 'car', 'motorcycle', 'pedestrian', 'trailer', 'truck']


def affinity_loss(affinity_gt,
                  affinity_pred,
                  affinity_pred_single_nebp,
                  affinity_pred_single_deep,
                  parameters):

    batch_size, num_max_targets, num_max_targets_new = affinity_gt.shape
    num_max_targets_new = num_max_targets_new - 1

    loss_affinity_bce_pos_list = []
    loss_affinity_bce_neg_list = []

    for batch in range(batch_size):
        if affinity_gt.shape[1] > 0 and affinity_gt.shape[2] > 1 and torch.sum(affinity_gt) > 0:
            num_gnn_iter = affinity_pred_single_deep.shape[1]
            affinity_pred_single_deep_sigmoid = torch.sigmoid(affinity_pred_single_deep)

            loss_affinity_deep_pos_bce = torch.sum((-torch.log(affinity_pred_single_deep_sigmoid[batch, -1, :, 1:] + 1e-6) * affinity_gt[batch, :, 1:] ) )
            loss_affinity_deep_neg_bce = torch.sum((-torch.log(1 - affinity_pred_single_deep_sigmoid[batch, -1, :, 1:] + 1e-6) * (~affinity_gt[batch, :, 1:].bool()).float() ) )

            loss_affinity_bce_pos_list.append((loss_affinity_deep_pos_bce) / (num_max_targets * num_max_targets_new) )

            loss_affinity_bce_neg_list.append((loss_affinity_deep_neg_bce) / (num_max_targets * num_max_targets_new) ) 
    
    loss_affinity_bce_pos_ = torch.sum(torch.stack(loss_affinity_bce_pos_list)) / batch_size if len(loss_affinity_bce_pos_list) else torch.zeros(1, device = affinity_gt.device)
    loss_affinity_bce_neg_ = torch.sum(torch.stack(loss_affinity_bce_neg_list)) / batch_size if len(loss_affinity_bce_neg_list) else torch.zeros(1, device = affinity_gt.device)


    return loss_affinity_bce_pos_, \
           loss_affinity_bce_neg_, 


def track_init_loss(prob_existence_new_deep, ground_truths_label_new, targets_id_new):

    assert prob_existence_new_deep.shape == ground_truths_label_new.shape

    batch_size, num_max_targets_new = prob_existence_new_deep.shape

    mask_new = targets_id_new != -1
    mask_matched_new = torch.logical_and(mask_new, ground_truths_label_new.bool())
    mask_unmatched_new = torch.logical_and(mask_new, ~ground_truths_label_new.bool())

    loss_matched_log_new_list = []
    loss_unmatched_log_new_list = []

    for batch in range(batch_size):

        weight_neg = 0.1
        weight_pos = 1

        if torch.sum(mask_matched_new[batch, :].float()) > 0:
            loss_matched_log_new_list.append(torch.sum(-torch.log(prob_existence_new_deep[batch, mask_matched_new[batch, :]] + 1e-6)) * weight_pos)
        if torch.sum(mask_unmatched_new[batch, :].float()) > 0:
            loss_unmatched_log_new_list.append(torch.sum(-torch.log(1 - prob_existence_new_deep[batch, mask_unmatched_new[batch, :]] + 1e-6)) * weight_neg)

    loss_matched_log_new = torch.sum(torch.stack(loss_matched_log_new_list)) / batch_size if len(loss_matched_log_new_list) else torch.zeros(1, device = prob_existence_new_deep.device)
    loss_unmatched_log_new = torch.sum(torch.stack(loss_unmatched_log_new_list)) / batch_size if len(loss_unmatched_log_new_list) else torch.zeros(1, device = prob_existence_new_deep.device)
    
    factor = num_max_targets_new if num_max_targets_new != 0 else 1

    if torch.isnan(loss_matched_log_new) or torch.isnan(loss_unmatched_log_new):
        print('\n track_init_loss \n', prob_existence_new_deep, ground_truths_label_new)

    return loss_matched_log_new / factor, \
        loss_unmatched_log_new / factor

if __name__ == '__main__':
  
    torch.manual_seed(10)
    torch.cuda.manual_seed(10)

    parser = argparse.ArgumentParser(description='Run graph-based MOT. Use notebook for data preprocessing first',
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--detection_path',
                        type = str,
                        default = './data/centerPoint_detection_all_range',
                        help = 'Directory of the detections stored by scenes')
    parser.add_argument('--split',
                        type = str,
                        default = 'mini_val',
                        help = 'The split of the dataset to run')
    parser.add_argument('--config_path',
                        type = str,
                        default = './configs/centerPoint_config.json',
                        help = 'The json file that stores the filter parameters')
    parser.add_argument('--submission_path',
                        type = str,
                        default = './data/submission_train.json',
                        help = 'The json file that stores the submission')
    parser.add_argument('--checkpoint_path',
                        type = str,
                        default = None,
                        help = 'The path to load model')
    parser.add_argument('--model_save_dir',
                        type = str,
                        default = './models',
                        help = 'The directory that stores the trained models')
    parser.add_argument('--estimation_dir',
                        type = str,
                        default = None,
                        help = 'The directory to save the estimation results')
    parser.add_argument('--backbone_path',
                        type = str,
                        help = 'The directory that stores the backbone models')
    parser.add_argument('--gt_path',
                        type = str,
                        default = './ground_truth_all_range',
                        help = 'The directory that stores the ground truths')
    parser.add_argument('--centerpoint_config_path',
                        type = str,
                        default = './config',
                        help = 'The directory to save the centerpoint configs')
    parser.add_argument('--voxel_dir',
                        type = str,
                        default = '/content/python/data/voxels',
                        help = 'The directory to voxels')
    parser.add_argument('--lr',
                        type = float,
                        default = 1e-4,
                        help = 'The learning rate')
    parser.add_argument('--num_epochs',
                        type = int,
                        default = 1,
                        help = 'The training epochs')
    parser.add_argument('--batch_size',
                        type = int,
                        default = 1,
                        help = 'The size of batch')
    parser.add_argument('--no_model', action='store_true')

    hyperparameters = {}

    args = parser.parse_args()
    detection_path_ = os.path.expanduser(args.detection_path)
    split_ = args.split
    config_path_ = os.path.expanduser(args.config_path)
    submission_path_ = os.path.expanduser(args.submission_path)
    model_save_dir_ = os.path.expanduser(args.model_save_dir)
    checkpoint_path_ = args.checkpoint_path
    estimation_dir_ = args.estimation_dir
    no_model_ = args.no_model
    backbone_path_ = args.backbone_path
    gt_path_ = args.gt_path
    centerpoint_config_path_ = args.centerpoint_config_path
    voxel_dir_ = args.voxel_dir
    hyperparameters['lr'] = args.lr
    hyperparameters['num_epochs'] = args.num_epochs
    hyperparameters['batch_size'] = args.batch_size

    assert args.batch_size == 1

    if not os.path.exists(model_save_dir_):
        os.mkdir(model_save_dir_)
    if estimation_dir_ is not None:
        if not os.path.exists(estimation_dir_):
            os.mkdir(estimation_dir_)

    use_cuda = torch.cuda.is_available()
    if use_cuda:
        device = torch.device("cuda")
        extras = {"num_workers": 4, "pin_memory": True}
        print("CUDA is supported")
    else: # Otherwise, train on the CPU
        device = torch.device("cpu")
        extras = {"num_workers": 4, "pin_memory": False}
        print("CUDA NOT supported")
    # device = torch.device("cpu")
    # extras['pin_memory'] = False

    scene_splits = create_splits_scenes()
    scene_list = None
    dataset = nuScenes_detection_dataset(detection_path = detection_path_,
                                         ground_truth_path = gt_path_,
                                         split = split_,
                                         scene_list = scene_list)

    dataloader = DataLoader(dataset = dataset,
                            batch_size = hyperparameters['batch_size'],
                            shuffle = True,
                            collate_fn = collate,
                            num_workers = extras['num_workers'],
                            pin_memory = extras['pin_memory']
    )


    parameters = dict(zip(TRACKING_NAMES, [dict() for _ in TRACKING_NAMES]))
    with open(config_path_, 'r') as f:
        parameters = json.load(f)

    hyperparameters['dim_node'] = 128
    hyperparameters['dim_edge'] = 128
    hyperparameters['num_max_prior'] = 84
    nebp_da = DA_GNN(dim_node = hyperparameters['dim_node'],
                     dim_edge = hyperparameters['dim_edge'],
                     num_max_prior = hyperparameters['num_max_prior'])
    nebp_da = nn.ModuleList([DA_GNN(dim_node = hyperparameters['dim_node'],
                                    dim_edge = hyperparameters['dim_edge'],
                                    num_max_prior = hyperparameters['num_max_prior'])
                             for _ in TRACKING_NAMES])
    nebp_da = nebp_da.to(device)
    backbone = create_model(config_path = centerpoint_config_path_,
                            checkpoint_path = backbone_path_)
    backbone = backbone.to(device)
    optimizer = torch.optim.Adam(params = list(nebp_da.parameters()),
                                 lr = hyperparameters['lr'])

    if no_model_:
        print('Model is None! Not training!')
        nebp_da = [None for _ in TRACKING_NAMES]
    else:
        if checkpoint_path_ is not None and os.path.exists(checkpoint_path_):
            print('Model {} loaded'.format(checkpoint_path_))
            record = torch.load(checkpoint_path_)
            nebp_da.load_state_dict(record['nebp_da'])
            optimizer.load_state_dict(record['optim'])

    start_time = time.process_time()
    tracking_names = TRACKING_NAMES
    submission = {}
    submission['results'] = {}

    with torch.autograd.set_detect_anomaly(False):
        for epoch in tqdm(range(hyperparameters['num_epochs'])):
            loss_epoch_list = []
            for minibatch_count, (measurements, measurements_mask, ground_truths, ego_poses, cs_poses, sample_tokens, scenes) in (enumerate(dataloader)):

                batch_size = measurements[TRACKING_NAMES[0]][0].shape[0]
                num_max_steps = len(measurements[TRACKING_NAMES[0]])
                particles_kinematic = dict(zip(TRACKING_NAMES, [[torch.zeros(batch_size, 0, parameters[category]['num_particles'], 6).to(device)] for category in TRACKING_NAMES]))
                prob_existence = dict(zip(TRACKING_NAMES, [[torch.zeros(batch_size, 0).to(device)] for category in TRACKING_NAMES]))
                prob_detection = dict(zip(TRACKING_NAMES, [[torch.zeros(batch_size, 0).to(device)] for category in TRACKING_NAMES]))
                track_length = dict(zip(TRACKING_NAMES, [[torch.zeros(batch_size, 0).to(device)] for category in TRACKING_NAMES]))
                tracking_score = dict(zip(TRACKING_NAMES, [[] for category in TRACKING_NAMES]))
                targets_id = dict(zip(TRACKING_NAMES, [[torch.zeros(batch_size, 0, dtype = torch.long).to(device)] for category in TRACKING_NAMES]))
                ground_truths_id = dict(zip(TRACKING_NAMES, [[torch.zeros(batch_size, 0, dtype = torch.long).to(device)] for category in TRACKING_NAMES]))
                estimations = dict(zip(TRACKING_NAMES, [[] for _ in TRACKING_NAMES]))
                backbone_feat_list = [torch.zeros(batch_size, 180, 180, 512).to(device)]
                ego_poses = ego_poses.to(device)
                cs_poses = cs_poses.to(device)

                loss_list = []
                loss_matched_pos_existing_list = []
                loss_matched_vel_existing_list = []
                loss_matched_log_existing_list = []
                loss_unmatched_log_existing_list = []
                loss_matched_log_new_list = []
                loss_unmatched_log_new_list = []
                loss_affinity_pos_list = []
                loss_affinity_neg_list = []
                loss_pos_track_init_list = []
                loss_neg_track_init_list = []

                count_id = 0 # For assigning ids to targets

                for step in range(num_max_steps):
                    loss = torch.zeros(1, device = device)

                    # --------------------------------
                    # extract voxel feature
                    # --------------------------------
                    backbone_feat_prev = backbone_feat_list[-1]

                    voxel_data = torch.load(os.path.join(voxel_dir_, sample_tokens[0][step] + '.pt'))
                    for k in voxel_data.keys():
                        if isinstance(voxel_data[k], torch.Tensor):
                            voxel_data[k] = voxel_data[k].to(device)
                    with torch.no_grad():
                        backbone_feat, _ = backbone.extract_feat(voxel_data)
                        backbone_feat = backbone_feat.permute(0, 3, 2, 1)

                    _, _, _, dim_feat = backbone_feat.shape

                    backbone_feat_list[0] = backbone_feat.detach().clone()

                    # --------------------------------
                    # gt features
                    # --------------------------------
                    TRACKING_NAMES_zipped = list(zip(range(len(TRACKING_NAMES)), TRACKING_NAMES))
                    for category_ind, category in TRACKING_NAMES_zipped:
                        if category not in tracking_names:
                            continue

                        particles_kinematic_prior = particles_kinematic[category][-1]
                        prob_existence_prior = prob_existence[category][-1]
                        prob_detection_prior = prob_detection[category][-1]
                        track_length_existing = track_length[category][-1] + 1
                        measurements_step = measurements[category][step].to(device)
                        measurements_mask_step = measurements_mask[category][step].to(device)
                        ground_truths_step = ground_truths[category][step].to(device)
                        ground_truths_id_existing = ground_truths_id[category][-1].to(device)

                        batch_size, num_max_meas, dim_meas = measurements_step.shape
                        _, num_max_targets, _, _ = particles_kinematic_prior.shape
                        _, num_max_gt, dimdiff_loss_targets = ground_truths_step.shape


                        motion_feat_existing, app_feat_existing, motion_feat_new, app_feat_new = (None,) * 4
                        if nebp_da[category_ind] is not None:

                            # -----------------------------
                            # existing features
                            # -----------------------------
                            estimations_existing = torch.mean(particles_kinematic_prior, dim = -2)
                            particles_kinematic_prior_centered = particles_kinematic_prior - estimations_existing[:, :, None, :]
                            cov_prior = torch.mean(torch.matmul(particles_kinematic_prior_centered[:, :, :, 0 : 4, None], 
                                                                particles_kinematic_prior_centered[:, :, :, None, 0 : 4]), dim = -3)
                            local_pos_existing = get_local_pos(global_pos = estimations_existing[:, :, 0 : 2],
                                                            ego_poses = ego_poses[:, step, :],
                                                            cs_poses = cs_poses[:, step, :],
                                                            rotate_only = False)
                            local_vel_existing = get_local_pos(global_pos = estimations_existing[:, :, 2 : 4],
                                                            ego_poses = ego_poses[:, step, :],
                                                            cs_poses = cs_poses[:, step, :],
                                                            rotate_only = True)

                            
                            if step > 0:
                                local_pos_existing_prev = get_local_pos(global_pos = estimations_existing[:, :, 0 : 2],
                                                                    ego_poses = ego_poses[:, step - 1, :],
                                                                    cs_poses = cs_poses[:, step - 1, :],
                                                                    rotate_only = False)
                                backbone_feat_existing = get_neighbor_feat(backbone_feat = backbone_feat_prev,
                                                                        local_pos = local_pos_existing_prev)
                            else:
                                backbone_feat_existing = get_neighbor_feat(backbone_feat = backbone_feat_prev,
                                                                        local_pos = local_pos_existing)

                            motion_feat_existing = nebp_da[category_ind].init_motion(torch.cat([local_pos_existing,
                                                                                                local_vel_existing,
                                                                                                local_pos_existing + local_vel_existing,
                                                                                                prob_existence_prior[:, :, None],
                                                                                                cov_prior.reshape(batch_size, num_max_targets, 16)], dim = -1))
                            app_feat_existing = nebp_da[category_ind].init_app(backbone_feat_existing.permute(0, 1, 4, 3, 2).reshape(batch_size * num_max_targets, dim_feat, 3, 3).contiguous())
                            app_feat_existing = app_feat_existing.reshape(batch_size, num_max_targets, nebp_da[category_ind].dim_node // 2)

                            # -----------------------------
                            # new features
                            # -----------------------------
                            cov_meas = torch.eye(4, device = measurements_step.device)
                            cov_meas[0, 0] = cov_meas[1, 1] = parameters[category]['meas_var_xy']
                            cov_meas[2, 2] = cov_meas[3, 3] = parameters[category]['meas_var_velocity']
                            local_pos_new = get_local_pos(global_pos = measurements_step[:, :, 0 : 2],
                                                            ego_poses = ego_poses[:, step, :],
                                                            cs_poses = cs_poses[:, step, :],
                                                            rotate_only = False)
                            local_vel_new = get_local_pos(global_pos = measurements_step[:, :, 8 : 10],
                                                            ego_poses = ego_poses[:, step, :],
                                                            cs_poses = cs_poses[:, step, :],
                                                            rotate_only = True)
                            backbone_feat_new = get_neighbor_feat(backbone_feat = backbone_feat,
                                                                local_pos = local_pos_new)
                            motion_feat_new = nebp_da[category_ind].init_motion(torch.cat([local_pos_new - local_vel_new,
                                                                                           local_vel_new,
                                                                                           local_pos_new,
                                                                                           measurements_step[:, :, [7]],
                                                                                           cov_meas.reshape(16,)[None, None, :].expand(batch_size, num_max_meas, -1)], dim = -1))
                            app_feat_new = nebp_da[category_ind].init_app(backbone_feat_new.permute(0, 1, 4, 3, 2).reshape(batch_size * num_max_meas, dim_feat, 3, 3).contiguous())
                            app_feat_new = app_feat_new.reshape(batch_size, num_max_meas, nebp_da[category_ind].dim_node // 2)
                            
                            # --------------------------------
                            # gt features
                            # --------------------------------
                            ground_truths_tmp = ground_truths_step.clone()
                            ground_truths_tmp = ground_truths_tmp[:, ~torch.isnan(ground_truths_tmp[0, :, 0]), :]
                            local_pos_gt = get_local_pos(global_pos = ground_truths_tmp[:, :, 0 : 2],
                                                        ego_poses = ego_poses[:, step, :],
                                                        cs_poses = cs_poses[:, step, :],
                                                        rotate_only = False)
                            local_pos_gt = local_pos_gt[:, torch.logical_and(torch.abs(local_pos_gt[0, :, 0]) < 54, torch.abs(local_pos_gt[0, :, 1]) < 54), :]
                            backbone_feat_gt= get_neighbor_feat(backbone_feat = backbone_feat,
                                                                local_pos = local_pos_gt)
                            app_feat_gt = nebp_da[category_ind].init_app(backbone_feat_gt.permute(0, 1, 4, 3, 2).reshape(batch_size * local_pos_gt. shape[1], dim_feat, 3, 3).contiguous())
                            app_feat_gt = app_feat_gt.reshape(batch_size, local_pos_gt.shape[1], nebp_da[category_ind].dim_node // 2)
                                                

                        # --------------------------------
                        # sequential Bayesian tracking
                        # --------------------------------
                        particles_kinematic_posterior, estimations_posterior, prob_existence_posterior, tracking_score_posterior, prob_detection_update, targets_id_posterior, \
                        particles_kinematic_new, estimations_new, prob_existence_new, tracking_score_new, prob_detection_new, targets_id_new, \
                        asso_prob, asso_prob_new, asso_prob_single_nebp, asso_prob_single_deep, message_in_deep_scale, prob_existence_new_deep = \
                            sequential_bp(particles_kinematic_prior = particles_kinematic_prior,
                                        prob_existence_prior = prob_existence_prior,
                                        prob_detection = prob_detection_prior,
                                        targets_id = targets_id[category][-1],
                                        measurements = measurements_step,
                                        measurements_mask = measurements_mask_step,
                                        motion_feat_existing = motion_feat_existing, 
                                        app_feat_existing = app_feat_existing, 
                                        motion_feat_new = motion_feat_new, 
                                        app_feat_new = app_feat_new,
                                        scan_time = 0.5,
                                        count_id = count_id,
                                        parameters = deepcopy(parameters[category]),
                                        nebp = nebp_da[category_ind],
                                        dynamic_pd = False,
                                        mode = 'train')


                        batch_size, num_max_targets, _, _ = particles_kinematic_posterior.shape
                        batch_size, num_max_meas, _, _ = particles_kinematic_new.shape

                        # --------------------------------
                        # compute ground truth affinity
                        # --------------------------------
                        pruning_threshold = parameters[category]['threshold_pruning']
                        targets_id[prob_existence_posterior < pruning_threshold] = -1
                        ground_truths_id_existing[prob_existence_posterior < pruning_threshold] = -1

                        ground_truths_label_existing, ground_truths_label_new, ground_truths_id_existing, ground_truths_id_new = \
                            assign_ground_truth_id(estimations_existing = estimations_posterior,
                                                targets_id_existing = targets_id_posterior,
                                                ground_truths_id_existing = ground_truths_id_existing,
                                                estimations_new = estimations_new,
                                                targets_id_new = targets_id_new,
                                                ground_truths = ground_truths_step)

                        affinity_gt = \
                            get_ground_truth_affinity(estimations_existing = estimations_posterior,
                                                    targets_id_existing = targets_id_posterior,
                                                    ground_truths_id_existing = ground_truths_id_existing,
                                                    estimations_new = estimations_new,
                                                    targets_id_new = targets_id_new,
                                                    ground_truths = ground_truths_step)


                        # --------------------------------
                        # compute loss
                        # --------------------------------
                        loss_affinity_pos_, loss_affinity_neg_ = affinity_loss(affinity_gt = affinity_gt,
                                    affinity_pred = asso_prob,
                                    affinity_pred_single_nebp = asso_prob_single_nebp,
                                    affinity_pred_single_deep = asso_prob_single_deep,
                                    parameters = parameters[category])

                        
                        loss_pos_track_init, loss_neg_track_init = \
                            track_init_loss(prob_existence_new_deep = prob_existence_new_deep,
                                            ground_truths_label_new = ground_truths_label_new,
                                            targets_id_new = targets_id_new)

                        
                        loss_ = loss_affinity_pos_ + loss_affinity_neg_ + loss_pos_track_init + loss_neg_track_init


                        loss = loss + loss_
                        loss_list.append(loss_.item())
                        loss_epoch_list.append(loss_.item())
                        
                        particles_kinematic_all, prob_existence_all, track_length_all, \
                        tracking_score_all, prob_detection_all, targets_id_all, ground_truths_id_all, _ = \
                            merge_and_prune(particles_kinematic = particles_kinematic_posterior,
                                            estimations = estimations_posterior,
                                            prob_existence = prob_existence_posterior,
                                            track_length = track_length_existing,
                                            asso_prob = asso_prob,
                                            tracking_score = tracking_score_posterior,
                                            prob_detection = prob_detection_update,
                                            targets_id = targets_id_posterior,
                                            ground_truths_id = ground_truths_id_existing,
                                            particles_kinematic_new = particles_kinematic_new,
                                            estimations_new = estimations_new,
                                            prob_existence_new = prob_existence_new,
                                            track_length_new = torch.ones_like(prob_existence_new),
                                            asso_prob_new = asso_prob_new,
                                            tracking_score_new = tracking_score_new,
                                            prob_detection_new = prob_detection_new,
                                            targets_id_new = targets_id_new,
                                            ground_truths_id_new = ground_truths_id_new,
                                            prob_existence_new_deep = prob_existence_new_deep,
                                            parameters = parameters[category])


                        particles_kinematic[category][0] = particles_kinematic_all.detach()
                        prob_existence[category].append(prob_existence_all.detach())
                        prob_detection[category].append(prob_detection_all.detach())
                        track_length[category].append(track_length_all)
                        tracking_score[category].append(tracking_score_all.detach())
                        targets_id[category].append(targets_id_all.detach())
                        ground_truths_id[category].append(ground_truths_id_all.detach())
                        estimations[category].append(torch.mean(particles_kinematic_all, dim = -2).detach())


                        count_id = count_id + measurements_mask_step.shape[1]

                    if loss.requires_grad:
                        optimizer.zero_grad()
                        loss.backward()
                        optimizer.step()

                if estimation_dir_ is not None:
                    estimations_tensor_list = []
                    estimations_category_list = []
                    for category in tracking_names:
                        estimation_tensor = \
                            save_estimations_by_scene(estimations = estimations[category],
                                                    prob_existence = prob_existence[category],
                                                    tracking_score = tracking_score[category],
                                                    targets_id = targets_id[category],
                                                    ground_truths_id = ground_truths_id[category])
                        estimations_tensor_list.append(estimation_tensor)
                        num_est, _, _ = estimation_tensor.shape
                        estimations_category_list = estimations_category_list + [category] * num_est

                    estimations_list = torch.cat(estimations_tensor_list, dim = 0).permute(2, 1, 0).numpy().tolist()
                    with open(os.path.join(estimation_dir_, scenes[0] + '.json'), 'w') as f:
                        json.dump({'estimated_tracks': estimations_list,
                                'estimated_categories': estimations_category_list}, f)


                print('Minibatch {} loss: {:.4f}'.format(minibatch_count, np.mean(loss_list)), scenes[0])
                torch.save({'nebp_da': nebp_da.state_dict(),
                            'optim': optimizer.state_dict(),
                            'parameters': parameters,
                            'hyperparameters': hyperparameters,
                            'epoch': (epoch, minibatch_count)},
                            os.path.join(model_save_dir_, 'model-tmp.pt'))
            print('Epoch {} loss: {:.4f}'.format(epoch, np.mean(loss_epoch_list)))


    end_time = time.process_time()
    print('elapsed time: {:.4f}'.format(end_time - start_time))

    torch.save({'nebp_da': nebp_da.state_dict(),
                'optim': optimizer.state_dict(),
                'parameters': parameters,
                'hyperparameters': hyperparameters},
               os.path.join(model_save_dir_, 'model-{}.pt').format(datetime.now().strftime('%Y-%m-%d-%H:%M:%S')))

