This is the modified code for clam
1. We are adding regression task to find tumor immune factors and then find brca cellularity
2. Current command is CUDA_VISIBLE_DEVICES=0 python main_w_reg_UR.py \
  --drop_out 0.25 \
  --early_stopping \
  --lr 2e-4 \
  --k 10 \
  --exp_code b_cell_qnorm \
  --task task_3_regression \
  --model_type clam_sb_regression \
  --log_data \
  --data_root_dir /home/project/cellularity/results/ \
  --embed_dim 1024 \
  --remove_svs \
  --split_dir task_3_regression_100_Bcells \
  --csv_path /home/project/cellularity/results/qnorm/mapped_qnorm_renamed/mapped_B_Cells_Memory_qnorm.csv\
  --max_epochs 100
