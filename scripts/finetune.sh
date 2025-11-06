python ../main_finetune.py \
    --batch_size 48 \
    --model vit_base_patch16 \
    --finetune /qingbo/URFM_weights/URFM/URFM/mae_vit_base_patch16_dec768d8b_all_biomedclip_1199.pth \
    --data_path /qingbo/data/us/downstram/cls/breast_busi_3/ \
    --nb_classes 3 \
    --seed 0 \
    --output_dir  ./output_dir/finetune 
