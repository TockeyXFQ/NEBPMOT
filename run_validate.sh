python3 validate.py --split val --config_path configs/centerPoint_config.json \
    --detection_path ./data/centerPoint_detection_nms \
    --model_path ./models/model-tmp.pt1 \
    --estimation_dir ./results/centerPoint_tracking_val \
    --backbone_path ./models/voxelnet_latest.pth \
    --gt_path ./data/ground_truth_all_range_withvelo \
    --centerpoint_config_path ./CenterPoint/configs/nusc/voxelnet/nusc_centerpoint_voxelnet_latest_extract.py \
    --voxel_dir ../../voxeldata/voxels_val_data \
    --submission_path ./results/submission.json