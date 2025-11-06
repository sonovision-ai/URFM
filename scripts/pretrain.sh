python ../main_pretrain.py \
    --batch_size 32 \
    --model mae_vit_base_patch16 \
    --epochs 2400 \
    --start_epoch 800 \
    --resume /qingbo/URFM_weights/mae_imagenet_weights/mae_pretrain_vit_base.pth \
    --learn_feature_loss biomedclip \
    --clip_path /qingbo/URFM_weights/clip_biomedclip_weights/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224/open_clip_pytorch_model.bin \
    --data_path /qingbo/data/us_all/train_1/ \
    --output_dir  /qingbo/URFM_weights/output_dir/pretrain \
    --log_dir   /qingbo/URFM_weights/output_dir/pretrain 

