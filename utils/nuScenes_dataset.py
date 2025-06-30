# ------------------------------------------------------------------------
# Neural Enhanced Belief Propagation for Multiobject Tracking
# Copyright (c) 2025 MIngchao Liang. All Rights Reserved.
# Licensed under the MIT License [see LICENSE for details]
# ------------------------------------------------------------------------


import os
import sys
sys.path.append(os.path.dirname(__file__))

import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
import json

import torch
import torch.nn as nn
import torch.nn.functional as func
from torch.utils.data import Dataset, DataLoader

from nuscenes import NuScenes
from nuscenes.eval.common.data_classes import EvalBoxes
from nuscenes.eval.detection.data_classes import DetectionBox
from nuscenes.utils.splits import create_splits_scenes
# from nuscenes.eval.tracking.constants import TRACKING_NAMES

TRACKING_NAMES = ['bicycle', 'bus', 'car', 'motorcycle', 'pedestrian', 'trailer', 'truck']

def collate(samples):

    measurements, ground_truths, ego_poses, cs_poses, sample_tokens, scenes = map(list, zip(*samples))

    measurements_batched = dict(zip(TRACKING_NAMES, [[] for _ in TRACKING_NAMES]))
    measurements_mask_batched = dict(zip(TRACKING_NAMES, [[] for _ in TRACKING_NAMES]))
    ground_truths_batched = dict(zip(TRACKING_NAMES, [[] for _ in TRACKING_NAMES]))

    batch_size = len(measurements)
    num_max_steps = np.max([ego_poses[batch].shape[0] for batch in range(batch_size)])
    ego_poses_batched = torch.empty(batch_size, num_max_steps, 4)
    ego_poses_batched[:, :, :] = float('nan')
    cs_poses_batched = torch.empty(batch_size, num_max_steps, 4)
    cs_poses_batched[:, :, :] = float('nan')
    for batch in range(batch_size):
        num_steps = ego_poses[batch].shape[0]
        ego_poses_batched[batch, : num_steps, :] = ego_poses[batch]
        cs_poses_batched[batch, : num_steps, :] = cs_poses[batch]

    for category in TRACKING_NAMES:
        # num_max_steps = np.max([len(measurements[batch][category]) for batch in range(batch_size)])
        num_max_steps = np.max([len(ground_truths[batch][category]) for batch in range(batch_size)])
        for step in range(num_max_steps):
            num_max_gt = np.max([ground_truths[batch][category][step].shape[0] for batch in range(batch_size) if step < len(ground_truths[batch][category])])
            num_max_meas = np.max([measurements[batch][category][step].shape[0] for batch in range(batch_size) if step < len(measurements[batch][category])])
            measurements_step_tensor = torch.zeros(batch_size, num_max_meas, 10)
            measurements_step_mask = torch.zeros(batch_size, num_max_meas, dtype=torch.bool)
            ground_truths_step_tensor = torch.empty(batch_size, num_max_gt, 9)
            ground_truths_step_tensor[:, :, :] = float('nan')
            for batch in range(batch_size):
                if step < len(measurements[batch][category]) and measurements[batch][category][step].shape[0] > 0:
                    num_meas = measurements[batch][category][step].shape[0]
                    measurements_step_tensor[batch, : num_meas, :] = measurements[batch][category][step]
                    measurements_step_mask[batch, : num_meas] = True
                # else:
                #     measurements_step_per_category = torch.zeros(0, 10)

                if step < len(ground_truths[batch][category]) and ground_truths[batch][category][step].shape[0] > 0:
                    num_gt = ground_truths[batch][category][step].shape[0]
                    ground_truths_step_tensor[batch, :  num_gt, :] = ground_truths[batch][category][step]

            measurements_batched[category].append(measurements_step_tensor)
            measurements_mask_batched[category].append(measurements_step_mask)
            ground_truths_batched[category].append(ground_truths_step_tensor)

    return measurements_batched, measurements_mask_batched, \
        ground_truths_batched, \
        ego_poses_batched, \
        cs_poses_batched, \
        sample_tokens, scenes

class nuScenes_detection_dataset(Dataset):

    def __init__(self,
                 detection_path = './data/megvii_detection',
                 ground_truth_path = './data/ground_truth_all_range',
                 ego_path = './data/ego',
                 split = 'mini_val',
                 scene_list = None):
        super().__init__()

        assert split in ['train', 'val', 'test', 'mini_train', 'mini_val', 'train_detect', 'train_track']

        self.detection_path = detection_path
        self.ground_truth_path = ground_truth_path
        self.ego_path = ego_path
        self.split = split

        if scene_list is None:
            scene_splits = create_splits_scenes()
            self.scene_list = scene_splits[split]
        else:
            self.scene_list = scene_list

        # self.detections = self.read_data(self.scene_list)
        self.data = [(self.read_data(scene), scene) for scene in self.scene_list]


    def __getitem__(self, ind):
        (detections_record, ground_truths_record, ego_poses, cs_poses), scene = self.data[ind]

        measurements_per_category = detections_record['measurements_per_category']
        sample_tokens = detections_record['sample_tokens']
        ground_truths_per_category = ground_truths_record['ground_truths_per_category']

        return measurements_per_category, ground_truths_per_category, ego_poses, cs_poses, sample_tokens, scene

    def __len__(self):
        return len(self.data)

    def read_data(self, scene):
        detection_filename = os.path.join(self.detection_path, scene + '.json')
        ground_truth_filename = os.path.join(self.ground_truth_path, scene + '.json')
        ego_filename = os.path.join(self.ego_path, scene + '.json')
        with open(detection_filename, 'r') as f:
            detections_record = json.load(f)

        with open(ego_filename, 'r') as f:
            ego_record = json.load(f)

        detections_record['measurements_per_category'] = dict(zip(TRACKING_NAMES, [[] for _ in TRACKING_NAMES]))


        ego_poses = torch.tensor(ego_record['ego_poses'])
        cs_poses = torch.tensor(ego_record['calibrated_sensor_poses'])

        num_steps = len(detections_record['all_measurements'])

        if 'test' in self.split:
            ground_truths_record = {}
            ground_truths_record['categories'] = []
            ground_truths_record['ground_truths_per_category'] = dict(zip(TRACKING_NAMES, [[] for _ in TRACKING_NAMES]))
            ground_truths = torch.zeros(num_steps, 0, 9)
        else:
            with open(ground_truth_filename, 'r') as f:
                ground_truths_record = json.load(f)
            ground_truths_record['ground_truths_per_category'] = dict(zip(TRACKING_NAMES, [[] for _ in TRACKING_NAMES]))
            ground_truths = torch.tensor(ground_truths_record['ground_truths']).permute(1, 2, 0)
        for step in range(num_steps):
            if len(detections_record['all_measurements'][step]) == 0:
                measurements_step = torch.zeros(0, 10)
            else:
                measurements_step = torch.tensor(detections_record['all_measurements'][step])

            ground_truths_step = ground_truths[step, :, :]
            categories_step = detections_record['all_classes'][step]
            num_meas, dim_meas = measurements_step.shape
            for category in TRACKING_NAMES:
                detection_category_mask = [category == x for x in categories_step]
                measurements_step_per_category = measurements_step[detection_category_mask, :]
                detections_record['measurements_per_category'][category].append(measurements_step_per_category)

                ground_truth_category_mask = [category == x for x in ground_truths_record['categories']]
                ground_truths_step_per_category = ground_truths_step[ground_truth_category_mask, :]
                ground_truths_record['ground_truths_per_category'][category].append(ground_truths_step_per_category)


        return detections_record, ground_truths_record, ego_poses, cs_poses

if __name__ == '__main__':

    scene_list = ['scene-0103']
    val_dataset = nuScenes_detection_dataset(detection_path = '../data/centerPoint_detection_all_range_nms',
                                             ground_truth_path = '../data/ground_truth_square_withvelo',
                                             ego_path = '../data/ego',
                                             split = 'val',
                                             scene_list = scene_list)

    print(len(val_dataset))
    val_loader = DataLoader(dataset = val_dataset,
                            batch_size = 1,
                            collate_fn = collate)

    num_meas_list = []
    pos_list = []
    for minibatch_count, (measurements, measurements_mask, ground_truths, ego_poses, cs_poses, sample_tokens, scenes) in enumerate(val_loader):

        if minibatch_count == 0:
            print(type(measurements))
            print('measurements[car][0].shape', measurements['car'][0].shape)
            print('measurements[car][38].shape', measurements['car'][38].shape)
            print('ground_truths[car][0].shape', ground_truths['car'][0].shape)
            print('ground_truths[bicycle][0].shape', ground_truths['bicycle'][0].shape)
            print('ego_poses', ego_poses.shape)
            print(torch.sum(measurements_mask['car'][38], dim = 1))

        pos_list.append(torch.cat(measurements['bicycle'], dim = -2))
        for category in TRACKING_NAMES:
            num_steps = len(measurements[category])
            for step in range(num_steps):
                measurements_step = measurements[category][step]
                batch_size, num_meas, dim_meas = measurements_step.shape
                num_meas_list.append(num_meas)

        if minibatch_count == 0:
            fig, ax = plt.subplots()
            num_steps = len(measurements['car'])
            all_measurements = torch.cat(measurements['car'], axis = 1)
            xy_min, _ = torch.min(all_measurements[0, :, : 2], dim = 0)
            xy_max, _ = torch.max(all_measurements[0, :, : 2], dim = 0)
            print(xy_min)
            for step in range(num_steps):
                measurements_step = measurements['car'][step]
                batch_size, num_meas, dim_meas = measurements_step.shape
                for ind in range(num_meas):
                    t = mpl.transforms.Affine2D().rotate_around(measurements_step[0, ind, 0].item(), measurements_step[0, ind, 1].item(), measurements_step[0, ind, 5]) + ax.transData

                    rect = mpl.patches.Rectangle((measurements_step[0, ind, 0].item(),
                                                  measurements_step[0, ind, 1].item()),
                                                 measurements_step[0, ind, 3].item(),
                                                 measurements_step[0, ind, 4].item(),
                                                 edgecolor = 'k',
                                                 facecolor = 'none',
                                                 transform = t)

                    ax.add_patch(rect)

                ground_truths_step = ground_truths['car'][step]
                mask_nan = torch.isnan(ground_truths_step[0, :, 0])
                ground_truths_step = ground_truths_step[:, ~mask_nan, :]
                _, num_gt, _ = ground_truths_step.shape
                for ind in range(num_gt):
                    t = mpl.transforms.Affine2D().rotate_around(ground_truths_step[0, ind, 0].item(), ground_truths_step[0, ind, 1].item(), ground_truths_step[0, ind, 5]) + ax.transData

                    rect = mpl.patches.Rectangle((ground_truths_step[0, ind, 0].item(),
                                                  ground_truths_step[0, ind, 1].item()),
                                                 ground_truths_step[0, ind, 3].item(),
                                                 ground_truths_step[0, ind, 4].item(),
                                                 edgecolor = 'r',
                                                 facecolor = 'none',
                                                 transform = t)
                    ax.add_patch(rect)

                ax.set(xlim=(xy_min[0] - 10, xy_max[0] + 10),
                       ylim=(xy_min[1] - 10, xy_max[1] + 10))
                ax.set_title('step = {}'.format(step))
                plt.ion()
                plt.show()
                plt.pause(0.001)

        plt.ioff()
        plt.show()
