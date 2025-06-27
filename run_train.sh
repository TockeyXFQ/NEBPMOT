python3 train.py --split train --config_path configs/centerPoint_config.json \
    --detection_path ./data/centerPoint_detection_nms \
    --model_save_dir ./models \
    --backbone_path ./models/voxelnet_latest.pth \
    --gt_path ./data/ground_truth_all_range_withvelo \
    --centerpoint_config_path ./CenterPoint/configs/nusc/voxelnet/nusc_centerpoint_voxelnet_latest_extract.py \
    --voxel_dir ../../voxeldata/voxels_train_data \
    --num_epochs 8 --lr 1e-4 --batch_size 1 \
    --estimation_dir ./results/centerPoint_tracking_train