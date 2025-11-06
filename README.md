# URFM: Ultrasound Representation Foundation Model

> **URFM: A General Ultrasound Representation Foundation Model for Advancing Ultrasound Image Diagnosis**  
> Authors: Qingbo Kang, Qicheng Lao, Jun Gao, Wuyongga Bao, Zhu He, Chenlin Du, Qiang Lu, Kang Li  
> Venue: *iScience (2025)* | DOI: 10.1016/j.isci.2025.112917

---

## Overview

**URFM** is a modality-specific foundation model for ultrasound.  
It learns generalizable representations via **representation-based masked image modeling (MIM)** that reconstructs **high-level semantic embeddings (e.g., BiomedCLIP)** instead of pixels, and is then **fine-tuned** on diverse clinical tasks.

<div align="center">
  <img src="images/main.png" width="50%">
  <p><em>Figure. URFM pipeline: large-scale multi-organ pre-training → supervised downstream fine-tuning.</em></p>
</div>

---

## Highlights

- **Representation-based MIM** with semantic reconstruction targets.
- **Multi-organ coverage** designed for cross-organ transfer.
- **Label-efficient adaptation** to varied ultrasound applications.

---

## Installation

```bash
# Create environment
conda create -n urfm python=3.10 -y
conda activate urfm

# Core dependencies
pip install torch torchvision timm numpy tqdm opencv-python scikit-learn

# For BiomedCLIP integration during pre-training
pip install transformers open_clip_torch
```

## Pre-training

URFM is pre-trained with a **representation-based Masked Image Modeling (MIM)** framework that reconstructs **semantic embeddings from BiomedCLIP** instead of raw pixels.  
This design mitigates the limitations of low signal-to-noise ratio (SNR) in ultrasound imaging and enhances the model’s generalizability across organs.

```bash
python main_pretrain.py \
    --batch_size 32 \
    --model mae_vit_base_patch16 \
    --epochs 2400 \
    --start_epoch 800 \
    --resume /path/to/pre-trained/weights/mae_pretrain_vit_base.pth \
    --learn_feature_loss biomedclip \
    --clip_path /path/to/biomedclip_pretrained_weights \
    --data_path /path/to/pretraining_data/ \
    --output_dir /path/to/output_dir/pretrain \
    --log_dir /path/to/output_dir/pretrain
```
**Notes**

- `--learn_feature_loss biomedclip`: enables reconstruction using BiomedCLIP features.  
- `--clip_path`: path to BiomedCLIP checkpoint.  
- `--data_path`: root directory containing unlabeled ultrasound images.  
- Pre-training uses a Vision Transformer (**ViT-B/16**) backbone with **AdamW** optimizer and **cosine decay** learning rate scheduling.


## Fine-tuning
After pre-training, URFM is fine-tuned on labeled downstream tasks such as breast lesion classification, thyroid nodule diagnosis, or liver lesion recognition.
Fine-tuning adopts full model optimization using supervised learning.

```bash
python ../main_finetune.py \
    --batch_size 48 \
    --model vit_base_patch16 \
    --finetune /path/to/urfm_checkpoint/mae_vit_base_patch16_biomedclip_pretrain.pth \
    --data_path /path/to/downstream_dataset/ \
    --nb_classes 3 \
    --seed 0 \
    --output_dir /path/to/output_dir/finetune
```
**Notes**

- `--finetune`: path to a pre-trained URFM checkpoint.
- `--nb_classes`: number of classes for the downstream task (e.g., 2 for binary classification).



## Pre-trained Weights

The official URFM pre-trained checkpoints are available on **Hugging Face**:

| Model | Backbone | Download Link |
|:--|:--|:--|
| **URFM (ViT-Base)** | ViT-B/16 | [mae_vit_base_patch16_dec768d8b_all_biomedclip_1199.pth](https://huggingface.co/QingboKang/URFM/blob/main/mae_vit_base_patch16_dec768d8b_all_biomedclip_1199.pth) |
| **URFM (ViT-Large)** | ViT-L/16 | [mae_vit_large_patch16_dec768d8b_all_biomedclip_1199.pth](https://huggingface.co/QingboKang/URFM/blob/main/mae_vit_large_patch16_dec768d8b_all_biomedclip_1199.pth) |
| **URFM (ViT-Huge)** | ViT-H/14 | [mae_vit_huge_patch16_dec768d8b_all_biomedclip_1199.pth](https://huggingface.co/QingboKang/URFM/blob/main/mae_vit_huge_patch16_dec768d8b_all_biomedclip_1199.pth) |

📦 Repository: [https://huggingface.co/QingboKang/URFM](https://huggingface.co/QingboKang/URFM)

Each checkpoint corresponds to a URFM model pre-trained with **representation-based MIM** using **BiomedCLIP** targets.  
These weights can be directly loaded for fine-tuning with `main_finetune.py`.



## Citation

If you find **URFM** useful in your research, please cite:

```bibtex
@article{kang2025urfm,
  title={URFM: A general Ultrasound Representation Foundation Model for advancing ultrasound image diagnosis},
  author={Kang, Qingbo and Lao, Qicheng and Gao, Jun and Bao, Wuyongga and He, Zhu and Du, Chenlin and Lu, Qiang and Li, Kang},
  journal={iScience},
  volume={28},
  number={8},
  year={2025},
  publisher={Elsevier}
}
```