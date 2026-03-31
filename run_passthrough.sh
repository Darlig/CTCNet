DISPLAY=:2 XAUTHORITY=/run/user/1008/gdm/Xauthority python realtime_demo.py \
  -c local/vox2_10w_conf_64_64_3_adamw_1e-1_blocks16_pretrain_test.yml \
  --model_path pretrained_model/vox2_best_model.pt \
  --camera_id 0 --mic_device 17 --out_device 27 \
  --passthrough --show_preview
