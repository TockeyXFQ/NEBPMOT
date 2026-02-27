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

import argparse
import numpy as np
import json
import time


import torch
import torch.nn as nn
import torch.nn.functional as func
from torch.utils.data import Dataset, DataLoader
import torch.multiprocessing
torch.multiprocessing.set_sharing_strategy('file_system')
from copy import deepcopy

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


if __name__ == '__main__':

    torch.manual_seed(11)
    torch.cuda.manual_seed(11)

    torch.set_printoptions(sci_mode = False)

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
                        default = './data/submission.json',
                        help = 'The json file that stores the submission')
    parser.add_argument('--model_path',
                        type = str,
                        default = './model_saved/model.pt',
                        help = 'The directory that stores the trained models')
    parser.add_argument('--estimation_dir',
                        type = str,
                        default = None,
                        help = 'The directory to save the estimation results')
    parser.add_argument('--backbone_path',
                        type = str,
                        default = './model_saved',
                        help = 'The directory that stores the backbone models')
    parser.add_argument('--gt_path',
                        type = str,
                        default = './ground_truth_all_range',
                        help = 'The directory that stores the ground truths')
    parser.add_argument('--centerpoint_config_path',
                        type = str,
                        default = None,
                        help = 'The directory to save the centerpoint configs')
    parser.add_argument('--voxel_dir',
                        type = str,
                        default = '/content/python/data/voxels',
                        help = 'The directory to voxels')

    args = parser.parse_args()
    detection_path_ = os.path.expanduser(args.detection_path)
    split_ = args.split
    config_path_ = os.path.expanduser(args.config_path)
    submission_path_ = os.path.expanduser(args.submission_path)
    model_path_ = os.path.expanduser(args.model_path)
    estimation_dir_ = args.estimation_dir
    backbone_path_ = args.backbone_path
    gt_path_ = args.gt_path
    centerpoint_config_path_ = args.centerpoint_config_path
    voxel_dir_ = args.voxel_dir

    if estimation_dir_ is not None:
        if not os.path.exists(estimation_dir_):
            os.makedirs(estimation_dir_, exist_ok=True)

    use_cuda = torch.cuda.is_available()
    if use_cuda:
        device = torch.device("cuda")
        extras = {"num_workers": 4, "pin_memory": True}
        print("CUDA is supported")
    else: # Otherwise, train on the CPU
        device = torch.device("cpu")
        extras = {"num_workers": 4, "pin_memory": False}
        print("CUDA NOT supported")

    
    scene_splits = create_splits_scenes()
    scene_list = None
    dataset = nuScenes_detection_dataset(detection_path = detection_path_,
                                         ground_truth_path = gt_path_,
                                         split = split_,
                                         scene_list = scene_list)

    dataloader = DataLoader(dataset = dataset,
                            batch_size = 1,
                            shuffle = False,
                            collate_fn = collate,
                            num_workers = extras['num_workers'],
                            pin_memory = extras['pin_memory']
    )


    parameters = dict(zip(TRACKING_NAMES, [dict() for _ in TRACKING_NAMES]))
    with open(config_path_, 'r') as f:
        parameters = json.load(f)

    if not os.path.exists(model_path_):
        nebp_da = [None for _ in TRACKING_NAMES]
    else:
        print('Model {} loaded'.format(model_path_))
        record = torch.load(model_path_)
        hyperparameters = record['hyperparameters']
        nebp_da = nn.ModuleList([DA_GNN(dim_edge = hyperparameters['dim_edge'],
                                        dim_node = hyperparameters['dim_node'],
                                        num_max_prior = hyperparameters['num_max_prior'])
                                 for _ in TRACKING_NAMES])
        nebp_da = nebp_da.to(device)
        nebp_da.load_state_dict(record['nebp_da'])

    backbone = create_model(config_path = centerpoint_config_path_,
                            checkpoint_path = backbone_path_)
    backbone = backbone.to(device)

    start_time = time.process_time()
    tracking_names = TRACKING_NAMES
    submission = {}
    submission['results'] = {}

    if nebp_da[0] is not None:
        nebp_da.eval()
    with torch.no_grad():
        for minibatch_count, (measurements, measurements_mask, ground_truths, ego_poses, cs_poses, sample_tokens, scenes) in enumerate(dataloader):
            
            batch_size = measurements[TRACKING_NAMES[0]][0].shape[0]
            num_max_steps = len(measurements[TRACKING_NAMES[0]])
            particles_kinematic = dict(zip(TRACKING_NAMES, [[torch.zeros(batch_size, 0, parameters[category]['num_particles'], 6).to(device)] for category in TRACKING_NAMES]))
            prob_existence = dict(zip(TRACKING_NAMES, [[torch.zeros(batch_size, 0).to(device)] for category in TRACKING_NAMES]))
            prob_detection = dict(zip(TRACKING_NAMES, [[torch.zeros(batch_size, 0).to(device)] for category in TRACKING_NAMES]))
            track_length = dict(zip(TRACKING_NAMES, [[torch.zeros(batch_size, 0).to(device)] for category in TRACKING_NAMES]))
            tracking_score = dict(zip(TRACKING_NAMES, [[] for category in TRACKING_NAMES]))
            asso_prob_dict = dict(zip(TRACKING_NAMES, [[] for category in TRACKING_NAMES]))
            targets_id = dict(zip(TRACKING_NAMES, [[torch.zeros(batch_size, 0, dtype = torch.int).to(device)] for category in TRACKING_NAMES]))
            ground_truths_id = dict(zip(TRACKING_NAMES, [[torch.zeros(batch_size, 0, dtype = torch.long).to(device)] for category in TRACKING_NAMES]))
            estimations = dict(zip(TRACKING_NAMES, [[] for _ in TRACKING_NAMES]))
            backbone_feat_list = [torch.zeros(batch_size, 180, 180, 512).to(device)]
            ego_poses = ego_poses.to(device)
            cs_poses = cs_poses.to(device)



            count_id = 0 # For assigning ids to targets
            for step in tqdm(range(num_max_steps)):
                backbone_feat_prev = backbone_feat_list[-1]

                if nebp_da[0] is None:
                    backbone_feat = torch.ones(1, 180, 180, 512)
                else:
                    # --------------------------------
                    # extract voxel feature
                    # --------------------------------
                    voxel_data = torch.load(os.path.join(voxel_dir_, sample_tokens[0][step] + '.pt'))
                    for k in voxel_data.keys():
                        if isinstance(voxel_data[k], torch.Tensor):
                            voxel_data[k] = voxel_data[k].to(device)
                    backbone_feat, _ = backbone.extract_feat(voxel_data)
                    backbone_feat = backbone_feat.permute(0, 3, 2, 1)

                    _, _, _, dim_feat = backbone_feat.shape

                    backbone_feat_list[0] = backbone_feat.clone()

                for category_ind, category in enumerate(TRACKING_NAMES):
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
                    _, num_max_est, _, _ = particles_kinematic_prior.shape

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
                        app_feat_existing = nebp_da[category_ind].init_app(backbone_feat_existing.permute(0, 1, 4, 3, 2).reshape(batch_size * num_max_est, dim_feat, 3, 3).contiguous())
                        app_feat_existing = app_feat_existing.reshape(batch_size, num_max_est, nebp_da[category_ind].dim_node // 2)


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
                    # sequential Bayesian tracking
                    # --------------------------------
                    particles_kinematic_posterior, estimations_posterior, prob_existence_posterior, tracking_score_posterior, prob_detection_updated, targets_id_posterior, \
                    particles_kinematic_new, estimations_new, prob_existence_new, tracking_score_new, prob_detection_new, targets_id_new, \
                    asso_prob, asso_prob_new, asso_prob_single_nebp, asso_prob_single_deep, _, prob_existence_new_deep = \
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
                                      mode = 'val')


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

                    particles_kinematic_all, prob_existence_all, track_length_all, \
                    tracking_score_all, prob_detection_all, targets_id_all, ground_truths_id_all, \
                    asso_prob_all = \
                        merge_and_prune(particles_kinematic = particles_kinematic_posterior,
                                        estimations = estimations_posterior,
                                        prob_existence = prob_existence_posterior,
                                        track_length = track_length_existing,
                                        asso_prob = asso_prob,
                                        tracking_score = tracking_score_posterior,
                                        prob_detection = prob_detection_updated,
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


                    particles_kinematic[category][0] = particles_kinematic_all
                    prob_existence[category].append(prob_existence_all)
                    prob_detection[category].append(prob_detection_all)
                    track_length[category].append(track_length_all)
                    tracking_score[category].append(tracking_score_all)
                    targets_id[category].append(targets_id_all)
                    ground_truths_id[category].append(ground_truths_id_all.detach())
                    estimations[category].append(torch.mean(particles_kinematic_all, dim = -2))
                    asso_prob_dict[category].append(asso_prob_all)

                    count_id = count_id + measurements_mask_step.shape[1]

            if estimation_dir_ is not None:
                estimations_tensor_list = []
                estimations_category_list = []
                for category in tracking_names:
                    estimation_tensor = \
                        save_estimations_by_scene(estimations = estimations[category],
                                                  prob_existence = prob_existence[category],
                                                  tracking_score = tracking_score[category],
                                                  targets_id = targets_id[category],
                                                  ground_truths_id = None)
                    estimations_tensor_list.append(estimation_tensor)
                    num_est, _, _ = estimation_tensor.shape
                    estimations_category_list = estimations_category_list + [category] * num_est

                estimations_list = torch.cat(estimations_tensor_list, dim = 0).permute(2, 1, 0).numpy().tolist()
                with open(os.path.join(estimation_dir_, scenes[0] + '.json'), 'w') as f:
                    json.dump({'estimated_tracks': estimations_list,
                               'estimated_categories': estimations_category_list}, f)

            # --------------------------------
            # save estimation to json
            # --------------------------------
            for batch in range(batch_size):
                scene = scenes[batch]
                sample_tokens_scene = sample_tokens[batch]
                num_steps = len(sample_tokens_scene)

                target_id_set = set()
                for step in range(num_steps):
                    submission['results'][sample_tokens_scene[step]] = []
                    for category in tracking_names:
                        targets_mask = targets_id[category][step + 1][batch, :] != -1
                        num_est = torch.sum(targets_mask.int())
                        estimations_step = estimations[category][step][batch, :, :][targets_mask, :]
                        prob_existence_step = prob_existence[category][step + 1][batch, :][targets_mask]
                        tracking_score_step = tracking_score[category][step][batch, :][targets_mask]
                        targets_id_step = targets_id[category][step + 1][batch, :][targets_mask]
                        asso_prob_step = asso_prob_dict[category][step][batch, :][targets_mask]
                        pruning_threshold_new = 1 / (1 + parameters[category]['mean_clutter'] / parameters[category]['mean_newborn']) * 0.5
                        for ind in range(num_est):
                            if (targets_id_step[ind].item() not in target_id_set or prob_existence_step[ind].item() > parameters[category]['threshold_declaration']) \
                               and tracking_score_step[ind].item() > 0:
                                sample_result = {}
                                sample_result['sample_token'] = sample_tokens_scene[step]
                                sample_result['translation'] = estimations_step[ind, [0, 1, 5]].detach().cpu().numpy().tolist()
                                sample_result['size'] = [2] * 3
                                sample_result['rotation'] = [1] + [0] * 3
                                sample_result['velocity'] = estimations_step[ind, [2, 3]].detach().cpu().numpy().tolist()
                                sample_result['tracking_id'] = targets_id_step[ind].item()
                                sample_result['tracking_name'] = category
                                sample_result['tracking_score'] = tracking_score_step[ind].item() * 1 + prob_existence_step[ind].item() * 1
                                    
                                sample_result['prob_existence'] = prob_existence_step[ind].item()
                                submission['results'][sample_tokens_scene[step]].append(sample_result)
                            target_id_set.add(targets_id_step[ind].item())

    end_time = time.process_time()
    print('elapsed time: {:.4f}'.format(end_time - start_time))

    meta = {}
    meta['use_camera'] = False
    meta['use_lidar'] = True
    meta['use_radar'] = False
    meta['use_map'] = False
    meta['use_external'] = False
    submission['meta'] = meta

    with open(submission_path_, 'w') as f:
        json.dump(submission, f)
