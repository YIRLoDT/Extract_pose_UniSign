python3 pose_extraction_vtv19h_noWholebody.py \
    --src_dir batch_0001/vtv19h/ \
    --tgt_dir batch_0001/vtv19h_pose/ \
    --device cuda \
    --backend onnxruntime \
    --max_workers 8 