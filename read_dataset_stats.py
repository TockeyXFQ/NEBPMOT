# ------------------------------------------------------------------------
# Neural Enhanced Belief Propagation for Multiobject Tracking
# Copyright (c) 2025 MIngchao Liang. All Rights Reserved.
# Licensed under the MIT License [see LICENSE for details]
# ------------------------------------------------------------------------


import os
import sys
sys.path.append(os.path.dirname(__file__))

import argparse
import numpy as np
import scipy
import matplotlib.pyplot as plt
import json
from math import ceil, floor

from lapsolver import solve_dense

# import torch
# import torch.nn as nn
# import torch.nn.functional as func
# from torch.utils.data import Dataset, DataLoader

from nuscenes import NuScenes
from nuscenes.eval.common.data_classes import EvalBoxes
from nuscenes.eval.detection.data_classes import DetectionBox
from nuscenes.utils.splits import create_splits_scenes
# from nuscenes.eval.tracking.constants import TRACKING_NAMES

TRACKING_NAMES = [
  'bicycle',
  'bus',
  'car',
  'motorcycle',
  'pedestrian',
  'trailer',
  'truck'
]

def get_mean_clutter_and_prob_detection(detection_path, ground_truth_path, ego_path, split = 'train'):
    '''
    '''

    scene_splits = create_splits_scenes()
    num_clutters = dict([(tracking_name, []) for tracking_name in TRACKING_NAMES])
    prob_detection = dict([(tracking_name, []) for tracking_name in TRACKING_NAMES])
    tp_ratio = dict([(tracking_name, []) for tracking_name in TRACKING_NAMES])

    range_max = {
        'bicycle': 40,
        'bus': 50,
        'car': 50,
        'motorcycle': 40,
        'pedestrian': 40,
        'trailer': 50,
        'truck': 50,
    }
    
    for scene in scene_splits[split]:
        detection_filename = os.path.join(detection_path, scene + '.json')
        ground_truth_filename = os.path.join(ground_truth_path, scene + '.json')
        ego_filename = os.path.join(ego_path, scene + '.json')

        with open(detection_filename, 'r') as f:
            detection_records = json.load(f)
        with open(ground_truth_filename, 'r') as f:
            ground_truth_records = json.load(f)
        with open(ego_filename, 'r') as f:
            ego_records = json.load(f)

        detections = detection_records['all_measurements']
        detection_categories = detection_records['all_classes']
        ground_truths = np.array(ground_truth_records['ground_truths'])
        ground_truth_categories = ground_truth_records['categories']
        ego_positions = np.array(ego_records['ego_poses']) + np.array(ego_records['calibrated_sensor_poses'])

        _, num_steps, _ = ground_truths.shape

        for tracking_name in TRACKING_NAMES:
            ground_truth_category_list = [category == tracking_name for category in ground_truth_categories]
            for step in range(num_steps):
                ego_position = ego_positions[step, : 2]
                num_targets_tmp = np.sum(~np.isnan(ground_truths[0, step, ground_truth_category_list]))

                detection_category_list = [category == tracking_name for category in detection_categories[step]]
                ground_truth_bool = np.logical_and(~np.isnan(ground_truths[0, step, :]), np.array(ground_truth_category_list))
                ground_truth_per_category = ground_truths[:, step, ground_truth_bool]

                detection_per_category = (np.array(detections[step])[detection_category_list, :]).T

                range_detections = np.sum((detection_per_category[: 2, :] - ego_position[:, np.newaxis]) ** 2, axis = 0) ** 0.5
                range_gts = np.sum((ground_truth_per_category[: 2, :] - ego_position[:, np.newaxis]) ** 2, axis = 0) ** 0.5

                detection_per_category = detection_per_category[:, range_detections <= range_max[tracking_name]]
                ground_truth_per_category = ground_truth_per_category[:, range_gts <= range_max[tracking_name]]
                
                dim_meas, num_meas = detection_per_category.shape
                
                if len(detections[step]) and ground_truth_per_category.shape[1] != 0:

                    distance_threshold = np.amax(ground_truth_per_category[3 : 5, :], axis = 0)
                    distance_threshold[distance_threshold > 2] = 2
                    distance_threshold[distance_threshold < 0.6] = 0.6

                    distance_matrix = np.sum((detection_per_category[: 2, :, np.newaxis] - ground_truth_per_category[: 2, np.newaxis, :]) ** 2, axis = 0) ** 0.5
                    # distance_matrix[distance_matrix > 2] = float('nan')
                    distance_matrix[distance_matrix > distance_threshold[np.newaxis, :]] = float('nan')                    


                    row_inds, col_inds = solve_dense(distance_matrix)
                    distance_list = [distance_matrix[r, c] for (r, c) in zip(row_inds, col_inds)]

                    if dim_meas > 10:
                        num_clutters[tracking_name].append(np.sum(detection_category_list) - len(distance_list) - np.sum(detection_per_category[10, :]))
                    else:
                        num_clutters[tracking_name].append(np.sum(detection_category_list) - len(distance_list))

                    prob_detection[tracking_name].append((len(distance_list), ground_truth_per_category.shape[1]))
                    if np.sum(detection_category_list) > 0:
                        tp_ratio[tracking_name].append((np.sum(~np.isnan(distance_matrix)), np.sum(detection_category_list)))
                        
                elif len(detections[step]) == 0:
                    num_clutters[tracking_name].append(0)
                    prob_detection[tracking_name].append((len(detections[step]), ground_truth_per_category.shape[1]))
                    
                elif ground_truth_per_category.shape[1] == 0:

                    if dim_meas > 10:
                        num_clutters[tracking_name].append(np.sum(detection_category_list) - np.sum(detection_per_category[10, :]))
                    else:
                        num_clutters[tracking_name].append(np.sum(detection_category_list))

                else:
                    num_clutters[tracking_name].append(0)


    mean_clutters = {}
    for tracking_name in TRACKING_NAMES:
        mean_clutters[tracking_name] = np.mean(num_clutters[tracking_name])

    mean_prob_detection = {}
    mean_prob_detection2 = {}
    for tracking_name in TRACKING_NAMES:
        mean_prob_tmp = np.array(prob_detection[tracking_name])
        mean_prob_detection[tracking_name] = np.mean(mean_prob_tmp[:, 0] / (mean_prob_tmp[:, 1] + 1e-6))
        mean_prob_detection2[tracking_name] = np.sum(mean_prob_tmp[:, 0]) / np.sum(mean_prob_tmp[:, 1])

    mean_tp_ratio = {}
    mean_tp_ratio2 = {}
    for tracking_name in TRACKING_NAMES:
        mean_tp_tmp = np.array(tp_ratio[tracking_name])
        mean_tp_ratio[tracking_name] = np.mean(mean_tp_tmp[:, 0] / (mean_tp_tmp[:, 1] + 1e-6))
        mean_tp_ratio2[tracking_name] = np.sum(mean_tp_tmp[:, 0]) / np.sum(mean_tp_tmp[:, 1])

    return mean_clutters, mean_prob_detection, mean_prob_detection2, mean_tp_ratio, mean_tp_ratio2

def get_driving_varaince(ground_truth_path, split = 'train'):
    '''
    '''

    scene_splits = create_splits_scenes()
    pos_var = dict([(tracking_name, []) for tracking_name in TRACKING_NAMES])
    vel_var = dict([(tracking_name, []) for tracking_name in TRACKING_NAMES])

    for scene in scene_splits[split]:
        ground_truth_filename = os.path.join(ground_truth_path, scene + '.json')
        with open(ground_truth_filename, 'r') as f:
            ground_truth_records = json.load(f)

        ground_truths = np.array(ground_truth_records['ground_truths'])
        ground_truth_categories = ground_truth_records['categories']

        _, num_steps, _ = ground_truths.shape

        for tracking_name in TRACKING_NAMES:
            ground_truth_category_list = [category == tracking_name for category in ground_truth_categories]
            
            pos_diff = ground_truths[0 : 2, 1 : num_steps, ground_truth_category_list] - ground_truths[0 : 2, 0 : num_steps - 1, ground_truth_category_list]
            pos_var[tracking_name] = pos_var[tracking_name] + (pos_diff[~np.isnan(pos_diff)] ** 2).tolist()

            vel_diff = ground_truths[8 : 10, 1 : num_steps, ground_truth_category_list] - ground_truths[8 : 10, 0 : num_steps - 1, ground_truth_category_list]
            vel_var[tracking_name] = vel_var[tracking_name] + (vel_diff[~np.isnan(vel_diff)] ** 2).tolist()

    for tracking_name in TRACKING_NAMES:
        pos_var[tracking_name] = np.mean(pos_var[tracking_name])
        vel_var[tracking_name] = np.mean(vel_var[tracking_name])
            
    return pos_var, vel_var

def get_mean_newborn(ground_truth_path, split = 'train'):
    '''
    '''

    scene_splits = create_splits_scenes()
    num_newborns = dict([(tracking_name, []) for tracking_name in TRACKING_NAMES])

    for scene in scene_splits[split]:
        ground_truth_filename = os.path.join(ground_truth_path, scene + '.json')
        with open(ground_truth_filename, 'r') as f:
            ground_truth_records = json.load(f)

        ground_truths = np.array(ground_truth_records['ground_truths'])
        ground_truth_categories = ground_truth_records['categories']

        _, num_steps, _ = ground_truths.shape

        for tracking_name in TRACKING_NAMES:
            ground_truth_category_list = [category == tracking_name for category in ground_truth_categories]
            appeared_indices = set()
            for step in range(1, num_steps):
                num_targets_current = np.sum(~np.isnan(ground_truths[0, step, ground_truth_category_list]))
                num_targets_last = np.sum(~np.isnan(ground_truths[0, step - 1, ground_truth_category_list]))

                num_newborn = 0
                current_indices = np.argwhere(~np.isnan(ground_truths[0, step - 1, ground_truth_category_list])).reshape(-1).tolist()
                for ind in current_indices:
                    if not ind in appeared_indices:
                        num_newborn += 1
                    appeared_indices.add(ind)

                num_newborns[tracking_name].append(num_newborn)

    mean_newborns = {}
    for tracking_name in TRACKING_NAMES:
        mean_newborns[tracking_name] = np.mean(num_newborns[tracking_name])

    return mean_newborns

def get_max_range(detection_path,
                  ground_truth_path,
                  ego_path,
                  split = 'train'):

    scene_splits = create_splits_scenes()
    detection_max_range = dict([(tracking_name, []) for tracking_name in TRACKING_NAMES])
    ground_truth_max_range = dict([(tracking_name, []) for tracking_name in TRACKING_NAMES])

    for scene in scene_splits[split]:
        detection_filename = os.path.join(detection_path, scene + '.json')
        ground_truth_filename = os.path.join(ground_truth_path, scene + '.json')
        ego_filename = os.path.join(ego_path, scene + '.json')

        with open(detection_filename, 'r') as f:
            detection_records = json.load(f)
        with open(ground_truth_filename, 'r') as f:
            ground_truth_records = json.load(f)
        with open(ego_filename, 'r') as f:
            ego_records = json.load(f)

        detections = detection_records['all_measurements']
        detection_categories = detection_records['all_classes']
        ground_truths = np.array(ground_truth_records['ground_truths'])
        ground_truth_categories = ground_truth_records['categories']
        ego_positions = np.array(ego_records['ego_poses']) + np.array(ego_records['calibrated_sensor_poses'])

        # print(ego_positions.shape)

        _, num_steps, _ = ground_truths.shape

        for tracking_name in TRACKING_NAMES:
            ground_truth_category_list = [category == tracking_name for category in ground_truth_categories]
            for step in range(num_steps):
                ego_position = ego_positions[step, : 2]
                # print(ego_position.shape)
                detection_category_list = [category == tracking_name for category in detection_categories[step]]

                if len(detections[step]):
                    detection_per_category = np.array(detections[step])[detection_category_list, :]
                    if detection_per_category.shape[0] != 0:
                        range_ = np.max(np.sum((detection_per_category[:, : 2] - ego_position[np.newaxis, :]) ** 2, axis = 1) ** 0.5)
                        detection_max_range[tracking_name].append(range_)

                ground_truth_bool = np.logical_and(~np.isnan(ground_truths[0, step, :]), np.array(ground_truth_category_list))
                ground_truth_per_category = ground_truths[:, step, ground_truth_bool]

                if ground_truth_per_category.shape[1] != 0:
                    # ranges = np.sum((ground_truth_per_category[: 2, :] - ego_position[:, np.newaxis]) ** 2, axis = 0) ** 0.5
                    range_ = np.max(np.sum((ground_truth_per_category[: 2, :] - ego_position[:, np.newaxis]) ** 2, axis = 0) ** 0.5)
                    ground_truth_max_range[tracking_name].append(range_)

    for tracking_name in TRACKING_NAMES:
        detection_max_range[tracking_name] = max(detection_max_range[tracking_name]) if len(detection_max_range[tracking_name]) > 0 else 0
        ground_truth_max_range[tracking_name] = max(ground_truth_max_range[tracking_name]) if len(ground_truth_max_range[tracking_name]) > 0 else 0

    return detection_max_range, ground_truth_max_range


def get_meas_variance(detection_path,
                      ground_truth_path,
                      split = 'train'):

    scene_splits = create_splits_scenes()
    all_hungarian_dist = dict([(tracking_name, []) for tracking_name in TRACKING_NAMES])
    all_hungarian_vel_dist = dict([(tracking_name, []) for tracking_name in TRACKING_NAMES])

    for scene in scene_splits[split]:
        detection_filename = os.path.join(detection_path, scene + '.json')
        ground_truth_filename = os.path.join(ground_truth_path, scene + '.json')

        with open(detection_filename, 'r') as f:
            detection_records = json.load(f)
        with open(ground_truth_filename, 'r') as f:
            ground_truth_records = json.load(f)

        detections = detection_records['all_measurements']
        detection_categories = detection_records['all_classes']
        ground_truths = np.array(ground_truth_records['ground_truths'])
        ground_truth_categories = ground_truth_records['categories']

        _, num_steps, _ = ground_truths.shape

        for tracking_name in TRACKING_NAMES:
            ground_truth_category_list = [category == tracking_name for category in ground_truth_categories]
            for step in range(1, num_steps):

                detection_category_list = [category == tracking_name for category in detection_categories[step]]

                ground_truth_bool = np.logical_and(~np.isnan(ground_truths[0, step, :]), np.array(ground_truth_category_list))
                ground_truth_per_category = ground_truths[:, step, ground_truth_bool]
                dim_gt, _ = ground_truth_per_category.shape

                if len(detections[step]) and ground_truth_per_category.shape[1] != 0:
                    detection_per_category = (np.array(detections[step])[detection_category_list, :]).T

                    distance_matrix = np.sum((detection_per_category[: 2, :, np.newaxis] - ground_truth_per_category[: 2, np.newaxis, :]) ** 2, axis = 0) ** 0.5
                    distance_matrix[distance_matrix > 2] = float('nan')
                    
                    row_inds, col_inds = solve_dense(distance_matrix)
                    distance_list = [distance_matrix[r, c] for (r, c) in zip(row_inds, col_inds)]
                    
                    # row_inds, col_inds = scipy.optimize.linear_sum_assignment(distance_matrix)
                    # distance_list = [dist for dist in distance_matrix[row_inds, col_inds].tolist() if dist < 2]
                    all_hungarian_dist[tracking_name] = all_hungarian_dist[tracking_name] + distance_list

                    if dim_gt >= 9:
                        distance_vel_matrix = np.sum((detection_per_category[8 : 10, :, np.newaxis] - ground_truth_per_category[7 : 9, np.newaxis, :]) ** 2, axis = 0) ** 0.5
                        distance_vel_list = [distance_vel_matrix[r, c] for (r, c) in zip(row_inds, col_inds) if not np.isnan(distance_vel_matrix[r, c])]
                        all_hungarian_vel_dist[tracking_name] = all_hungarian_vel_dist[tracking_name] + distance_vel_list

    all_variance = {}
    all_vel_variance = {}
    all_dist = {}
    for tracking_name in TRACKING_NAMES:
        tmp = [x ** 2 for x in all_hungarian_dist[tracking_name]]
        all_variance[tracking_name] = np.mean(tmp)
        tmp_vel = [x ** 2 for x in all_hungarian_vel_dist[tracking_name]]
        all_vel_variance[tracking_name] = np.mean(tmp_vel)
        
    return all_variance, all_vel_variance

if __name__ == '__main__':

    # Settings.
    parser = argparse.ArgumentParser(description='Read statistics from dataset. Run the jupyter notebook first to preprocess the dataset',
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--detection_path',
                        type = str,
                        help = 'The path of the detection results',
                        default = './data/centerPoint_detection_nms')
    parser.add_argument('--ground_truth_path',
                        type = str,
                        help = 'The path of the ground truths',
                        default = './data/ground_truth')
    parser.add_argument('--ego_path',
                        type = str,
                        help = 'The path of the ego poses',
                        default = './data/ego')
    parser.add_argument('--eval_set',
                        type=str,
                        default='train',
                        help='Which dataset split to evaluate on, train, val or test.')
    parser.add_argument('--verbose',
                        type = bool,
                        default = False,
                        help = 'Whether to print to stdout')

    args = parser.parse_args()
    detection_path_ = os.path.expanduser(args.detection_path)
    ground_truth_path_ = os.path.expanduser(args.ground_truth_path)
    ego_path_ = os.path.expanduser(args.ego_path)
    eval_set_ = args.eval_set
    verbose_ = args.verbose

    print('------------------------')
    print('max range')
    print('------------------------')
    detection_max_range, ground_truth_max_range = get_max_range(detection_path = detection_path_,
                                                                ground_truth_path = ground_truth_path_,
                                                                ego_path = ego_path_,
                                                                split = eval_set_)
    print(detection_max_range)
    print(ground_truth_max_range)
    
    print('------------------------')
    print('mean clutters')
    print('------------------------')
    mean_clutters, mean_prob_detection, mean_prob_detection2, mean_tp_ratio, mean_tp_ratio2 \
        = get_mean_clutter_and_prob_detection(detection_path = detection_path_,
                                              ground_truth_path = ground_truth_path_,
                                              ego_path = ego_path_,
                                              split = eval_set_)

    print(mean_clutters)

    print('------------------------')
    print('probability of detection')
    print('------------------------')
    print(mean_prob_detection)

    print('------------------------')
    print('probability of detection2')
    print('------------------------')
    print(mean_prob_detection2)

    print('------------------------')
    print('ratio of true positives')
    print('------------------------')
    print(mean_tp_ratio)

    print('------------------------')
    print('ratio of true positives2')
    print('------------------------')
    print(mean_tp_ratio2)

    print('------------------------')
    print('mean newborns')
    print('------------------------')
    mean_newborns = get_mean_newborn(ground_truth_path = ground_truth_path_,
                                     split = eval_set_)

    print(mean_newborns)

    print('------------------------')
    print('driving var')
    print('------------------------')
    pos_var, vel_var = get_driving_varaince(ground_truth_path = ground_truth_path_,
                                            split = eval_set_)

    print(pos_var)
    print(vel_var)

    # print('------------------------')
    # print('meas variance')
    # print('------------------------')
    # pos_var, vel_var = get_meas_variance(detection_path = detection_path_,
    #                              ground_truth_path = ground_truth_path_,
    #                              split = eval_set_)
    # print('position variance')
    # print(pos_var)
    # print('velocity variance')
    # print(vel_var)
