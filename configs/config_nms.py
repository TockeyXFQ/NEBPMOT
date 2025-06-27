import os
import sys
sys.path.append(os.path.dirname(__file__))

import argparse
import json
import numpy as np

TRACKING_NAMES = ['bicycle', 'bus', 'car', 'motorcycle', 'pedestrian', 'trailer', 'truck']

if __name__ == '__main__':

    parser = argparse.ArgumentParser(description='Set up config file',
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--config_path',
                        type = str,
                        default = '../configs/centerPoint_config.json',
                        help = 'The json file that stores the filter parameters')

    args = parser.parse_args()
    config_path_ = args.config_path

    parameters = dict(zip(TRACKING_NAMES, [dict() for _ in TRACKING_NAMES]))
    for category in parameters.keys():
        parameters[category]['num_gnn_iter'] = 1
        parameters[category]['num_bp_iter'] = 1000
        parameters[category]['threshold_bp'] = 1e-5
        parameters[category]['num_particles'] = 10000
        parameters[category]['driving_var_xy'] = 1
        parameters[category]['driving_var_turnrate'] = 0.05 ** 2
        parameters[category]['prob_survival'] = 0.999
        parameters[category]['meas_var_z'] = 0.5 ** 2
        parameters[category]['prior_var_velocity'] = 5 ** 2
        parameters[category]['linear_prediction'] = True
        parameters[category]['use_z'] = False
        parameters[category]['use_velocity'] = True
        if category == 'bicycle':

            # parameters[category]['mean_clutter'] = 2.38
            parameters[category]['mean_clutter'] = 4.01
            parameters[category]['mean_newborn'] = 0.02
            parameters[category]['prob_detection'] = 0.855
            # parameters[category]['prob_detection'] = 0.847
            parameters[category]['meas_var_xy'] = 0.122
            parameters[category]['meas_var_velocity'] = 0.216

            parameters[category]['max_vel_err'] = 2.5
            parameters[category]['max_range'] = 40
            parameters[category]['driving_var_xy2'] = [1.98e-2, 1.36e-2, 7.92e-2, 5.44e-2]

            parameters[category]['prob_new_deep_threshold'] = 0.15
            parameters[category]['prob_new_deep_scale'] = None
        elif category == 'bus':

            # parameters[category]['mean_clutter'] = 0.13
            parameters[category]['mean_clutter'] = 0.39
            parameters[category]['mean_newborn'] = 0.0156
            parameters[category]['prob_detection'] = 0.970
            # parameters[category]['prob_detection'] = 0.964
            parameters[category]['meas_var_xy'] = 0.096
            parameters[category]['meas_var_velocity'] = 0.624

            parameters[category]['max_vel_err'] = 5.5
            parameters[category]['max_range'] = 50
            parameters[category]['driving_var_xy2'] = [1.172e-1, 8.84e-2, 4.688e-1, 3.536e-1]

            parameters[category]['prob_new_deep_threshold'] = 0.02
            parameters[category]['prob_new_deep_scale'] = None
        elif category == 'car':

            # parameters[category]['mean_clutter'] = 3.24
            parameters[category]['mean_clutter'] = 2.44
            parameters[category]['mean_newborn'] = 0.757
            parameters[category]['prob_detection'] = 0.912
            # parameters[category]['prob_detection'] = 0.902
            parameters[category]['meas_var_xy'] = 0.160
            parameters[category]['meas_var_velocity'] = 0.496

            parameters[category]['max_vel_err'] = 3
            parameters[category]['max_range'] = 50
            parameters[category]['driving_var_xy2'] = [1.58e-1, 1.24e-1, 6.32e-1, 4.96e-1]

            parameters[category]['prob_new_deep_threshold'] = 0.2
            parameters[category]['prob_new_deep_scale'] = 1
        elif category == 'motorcycle':

            # parameters[category]['mean_clutter'] = 1.575
            parameters[category]['mean_clutter'] = 0.95
            parameters[category]['mean_newborn'] = 0.022
            parameters[category]['prob_detection'] = 0.879
            # parameters[category]['prob_detection'] = 0.874
            parameters[category]['meas_var_xy'] = 0.110
            parameters[category]['meas_var_velocity'] = 0.683

            parameters[category]['max_vel_err'] = 4
            parameters[category]['max_range'] = 40
            parameters[category]['driving_var_xy2'] = [3.23e-2, 3.86e-2, 1.292e-1, 1.544e-1]

            parameters[category]['prob_new_deep_threshold'] = 0.02
            parameters[category]['prob_new_deep_scale'] = None
        elif category == 'pedestrian':

            # parameters[category]['mean_clutter'] = 5.4
            parameters[category]['mean_clutter'] = 7.544
            parameters[category]['mean_newborn'] = 0.022
            parameters[category]['prob_detection'] = 0.931
            # parameters[category]['prob_detection'] = 0.913
            parameters[category]['meas_var_xy'] = 0.066
            parameters[category]['meas_var_velocity'] = 0.136

            parameters[category]['max_vel_err'] = 1
            parameters[category]['max_range'] = 40
            parameters[category]['driving_var_xy2'] = [3.34e-2, 2.47e-2, 1.336e-1, 9.88e-2]

            parameters[category]['prob_new_deep_threshold'] = 0.2
            parameters[category]['prob_new_deep_scale'] = 1
        elif category == 'trailer':

            # parameters[category]['mean_clutter'] = 0.33
            parameters[category]['mean_clutter'] = 0.96
            parameters[category]['mean_newborn'] = 0.028
            parameters[category]['prob_detection'] = 0.95
            # parameters[category]['prob_detection'] = 0.918
            parameters[category]['meas_var_xy'] = 0.149
            parameters[category]['meas_var_velocity'] = 0.208

            parameters[category]['max_vel_err'] = 2
            parameters[category]['max_range'] = 50
            parameters[category]['driving_var_xy2'] = [4.19e-2, 3.68e-2, 1.676e-1, 1.472e-1]

            parameters[category]['prob_new_deep_threshold'] = 0.01
            parameters[category]['prob_new_deep_scale'] = 8
        elif category == 'truck':

            # parameters[category]['mean_clutter'] = 1.3
            parameters[category]['mean_clutter'] = 1.3
            parameters[category]['mean_newborn'] = 0.107
            parameters[category]['prob_detection'] = 0.906
            # parameters[category]['prob_detection'] = 0.889
            parameters[category]['meas_var_xy'] = 0.170
            parameters[category]['meas_var_velocity'] = 0.424

            parameters[category]['max_vel_err'] = 4
            parameters[category]['max_range'] = 50
            parameters[category]['driving_var_xy2'] = [9.45e-2, 9.45e-2, 3.78e-1, 3.78e-1]

            parameters[category]['prob_new_deep_threshold'] = 0.01
            parameters[category]['prob_new_deep_scale'] = 0.5

        parameters[category]['max_range'] = 108
        parameters[category]['false_alarm_distribution'] =  1 / (parameters[category]['max_range'] ** 2)
        parameters[category]['birth_distribution'] =  1 / (parameters[category]['max_range'] ** 2)

        parameters[category]['meas_var_xy'] /= 2
        parameters[category]['meas_var_velocity'] /= 2

        parameters[category]['threshold_pruning'] = 1e-3
        parameters[category]['threshold_pruning_new_ratio'] = 0.8
        parameters[category]['threshold_declaration'] = 0.5

        parameters[category]['mean_newborn'] = parameters[category]['mean_newborn'] * parameters[category]['prob_detection']
        
        parameters[category]['new_deep_shape_only'] = True

    with open(config_path_, 'w') as f:
        json.dump(parameters, f, indent = 4)
