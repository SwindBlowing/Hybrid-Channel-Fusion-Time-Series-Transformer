#!/bin/bash


if [ ! -d "./logs" ]; then
    mkdir ./logs
fi

if [ ! -d "./logs/LongForecasting" ]; then
    mkdir ./logs/LongForecasting
fi

if [ ! -d "./logs/LongForecasting/Hybrid" ]; then
    mkdir ./logs/LongForecasting/Hybrid
fi

seq_len=336
model_name=PatchTST_Hybrid

root_path_name=./dataset
data_path_name=traffic.csv
model_id_name=traffic
data_name=custom

random_seed=2021


echo "===== Running Hybrid Channel-Fusion Experiments on Traffic Dataset ====="
echo "Total Layers: 3, Cross-Channel Layers: 1"
echo "Testing prediction horizons: 96, 192, 336, 720"
echo ""

for pred_len in 96 192 336 720
do
    echo "Running experiment with pred_len=$pred_len"
    python -u run_longExp.py \
      --random_seed $random_seed \
      --is_training 1 \
      --root_path $root_path_name \
      --data_path $data_path_name \
      --model_id $model_id_name'_'$seq_len'_'$pred_len \
      --model $model_name \
      --data $data_name \
      --features M \
      --seq_len $seq_len \
      --pred_len $pred_len \
      --enc_in 862 \
      --e_layers 3 \
      --n_heads 16 \
      --d_model 128 \
      --d_ff 256 \
      --dropout 0.2 \
      --fc_dropout 0.2 \
      --head_dropout 0 \
      --patch_len 16 \
      --stride 8 \
      --n_cc_layers 1 \
      --freeze_ci_layers 0 \
      --des 'Hybrid_1CC' \
      --train_epochs 100 \
      --patience 10 \
      --lradj 'TST' \
      --pct_start 0.2 \
      --itr 1 \
      --batch_size 24 \
      --learning_rate 0.0001 \
      --use_multi_gpu \
      --devices '0,1,2,3' \
      # >logs/LongForecasting/Hybrid/$model_name'_'$model_id_name'_'$seq_len'_'$pred_len'_1CC.log'
done

# echo ""
# echo "===== Experiment with 2 Cross-Channel Layers ====="
# echo "Total Layers: 3, Cross-Channel Layers: 2"
# echo ""

# for pred_len in 96 192 336 720
# do
#     echo "Running experiment with pred_len=$pred_len and 2 CC layers"
#     python -u run_longExp.py \
#       --random_seed $random_seed \
#       --is_training 1 \
#       --root_path $root_path_name \
#       --data_path $data_path_name \
#       --model_id $model_id_name'_'$seq_len'_'$pred_len \
#       --model $model_name \
#       --data $data_name \
#       --features M \
#       --seq_len $seq_len \
#       --pred_len $pred_len \
#       --enc_in 862 \
#       --e_layers 3 \
#       --n_heads 16 \
#       --d_model 128 \
#       --d_ff 256 \
#       --dropout 0.2 \
#       --fc_dropout 0.2 \
#       --head_dropout 0 \
#       --patch_len 16 \
#       --stride 8 \
#       --n_cc_layers 2 \
#       --freeze_ci_layers 0 \
#       --des 'Hybrid_2CC' \
#       --train_epochs 100 \
#       --patience 10 \
#       --lradj 'TST' \
#       --pct_start 0.2 \
#       --itr 1 \
#       --batch_size 24 \
#       --learning_rate 0.0001 \
#       >logs/LongForecasting/Hybrid/$model_name'_'$model_id_name'_'$seq_len'_'$pred_len'_2CC.log'
# done

# echo ""
# echo "===== All Traffic experiments completed ====="
