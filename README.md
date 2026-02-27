# Neural Enhanced Belief Propagation for Multiobject Tracking (NEBPMOT)
This repository is the implementation of the following paper.测试而已啦

- Minghcao Liang and Florian Meyer, "Neural Enhanced Belief Propagation for Multiobject Tracking", IEEE Trans. Signal Process., vol. 72, pp. 15–30,
Sept. 2023. [[IEEE](https://ieeexplore.ieee.org/document/10258113)]


# Requirements
The code has been tested on ubuntu 22.04, python 3.8, pytorch 2.0.1, and cuda 11.8. This project is based on the opensource codebase [CenterPoint](https://github.com/tianweiy/CenterPoint).

## Install Dependent Packages

```{bash}
git clone git@github.com:Peterbotliang/NEBPMOT.git
cd NEBPMOT
pip install torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
cd CenterPoint
pip install -r requirements.txt
sh setup.py
cd ..
```

## Install spconv
```{bash}
sudo apt-get install libboost-all-dev
sudo apt-get install cmake
git clone -b v1.1 https://github.com/traveller59/spconv.git --recursive
cd spconv
python setup.py bdist_wheel
cd dist
pip install *
```

# Data Preperation

- Download the nuScenes tracking challenge dataset from [https://www.nuscenes.org/nuscenes](https://www.nuscenes.org/nuscenes). Proprocess with the two notebooks "extract_ego_pose.ipynb" and "extract_ground_truth.ipynb"
- Download object detection json file (e.g., by [CenterPoint Detector](https://drive.google.com/drive/folders/1tst_GuG8-AlGZw1NnkZ3CCNXpvWRQ1dS?usp=sharing)) and preprocess it with the ipython notebook "extract_detection_centerPoint.ipynb"

After preprocessing, the following folders are expected under the "data" dir.

```       
└── NEBPMOT
    └── data
        ├── centerPoint_detection_nms
        ├── ego
        ├── ground_truth_all_range_withvelo    

```

- Process the raw LiDAR point cloud data using 
``` {bash}
cd CenterPoint
python tools/create_data.py nuscenes_data_prep \
    --root_path=<path_to_nuscenes_dataset> \
    --version="v1.0-trainval" \
    --nsweeps=10
```
which generates "infos_train_10sweeps_withvelo_filter_True.pkl", "infos_val_10sweeps_withvelo_filter_True.pkl", "dbinfos_train_10sweeps_withvelo_filter_True.pkl", and "gt_database_10sweeps_withvelo" under the nuscenes dataset path.

- Change "db_info_path", "train_anno", "val_anno" in the config file (e.g. "./configs/nusc/voxelnet/nusc_centerpoint_voxelnet_extract.py") to the path of the generated files.
```
python tools/create_voxels.py ./configs/nusc/voxelnet/nusc_centerpoint_voxelnet_extract.py \
    --voxel_dir ./work_dir/voxels \
    --output_path ./work_dir/output_mini.pt \
    --work_dir ./work_dir \
    --split <split_of_dataset, e.g., train, val, mini_val, etc.> \
    --speed_test
cd ..
```
After processing the voxel are stored under `./CenterPoint/work_dir` and filenames are the keyframe ids. The processed voxel data for the "mini_val" split can be found [here](https://drive.google.com/file/d/1kBgaejI7EaRep3dU36MXmC5bxr5RUkyz/view?usp=drive_link).

# Run Algorithm

## Create Config File

Create the config file that stores BP and network parameters.
```
python configs/config_nms.py --config_path configs/centerPoint_config.json
```

The statistics of the dataset can be computed using
```
python read_dataset_stats.py
```

## Train

```
python train.py --split train --config_path configs/centerPoint_config.json \
    --detection_path ./data/centerPoint_detection_nms \
    --model_save_dir ./models \
    --backbone_path <path_to_CenterPoint_model> \
    --gt_path ./data/ground_truth_all_range_withvelo \
    --centerpoint_config_path ./CenterPoint/configs/nusc/voxelnet/nusc_centerpoint_voxelnet_latest_extract.py \
    --voxel_dir <path_to_voxel_data> \
    --num_epochs 8 --lr 1e-4 --batch_size 1 \
    --estimation_dir ./results/centerPoint_tracking_train
```

## Validate

```
python validate.py --split val --config_path configs/centerPoint_config.json \
    --detection_path ./data/centerPoint_detection_nms \
    --model_path <path_to_NEBP_model> \
    --estimation_dir ./results/centerPoint_tracking_val \
    --backbone_path <path_to_CenterPoint_model> \
    --gt_path ./data/ground_truth_all_range_withvelo \
    --centerpoint_config_path ./CenterPoint/configs/nusc/voxelnet/nusc_centerpoint_voxelnet_latest_extract.py \
    --voxel_dir <path_to_voxel_data> \
    --submission_path ./results/submission.json
```

Pre-trained NEBPMOT model can be found [here](https://drive.google.com/file/d/1ar3EYkMSSZPMfu4naLAjwXG9GONqYPea/view?usp=drive_link). Pre-trained CenterPoint model can be found in the [CenterPoint repo](https://github.com/tianweiy/CenterPoint) or [here](https://drive.google.com/file/d/1Bx_BQf3DNWo5mBSgu34S7CvBaRdZt4de/view?usp=drive_link).

# BibTeX Citation

If you use NEBPMOT in a scientific publication, we would appreciate using the following citations:
```
@article{LiaMey:J23,
  author={Liang, Mingchao and Meyer, Florian},
  journal={IEEE Transactions on Signal Processing}, 
  title={Neural enhanced belief propagation for multiobject tracking}, 
  year={2023},
  volume={72},
  number={},
  pages={15-30},
  month=sep,
  doi={10.1109/TSP.2023.3314275}
}
```
