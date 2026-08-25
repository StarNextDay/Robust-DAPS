# Outlier-Robust Diffusion Solvers for Inverse Problems (CVPR 2026)

This is the official implementation of "Outlier-Robust Diffusion Solvers for Inverse Problems
". This paper has been accpeted by [CVPR 2026](https://cvpr.thecvf.com/). 

## Abstract

Methods based on diffusion models (DMs) for solving inverse problems (IPs) have recently achieved remarkable performance. However, DM-based methods typically struggle against outliers, which are common in real-world measurements. In this work, to tackle IPs with outliers, we first refine the measurement via explicit noise estimation to mitigate the effect of noise. Subsequently, we formulate an iteratively reweighted least squares objective based on the Huber loss to address the outliers. We propose a method utilizing gradient descent to approximately solve the corresponding optimization problem for the robust objective. To avoid delicate tuning of the learning rate required by the gradient descent method, we further employ the conjugate gradient method with an efficient strategy for updating. Extensive experiments on multiple image datasets for linear and nonlinear tasks under various conditions demonstrate that our proposed methods exhibit robustness to outliers and outperform recent DM-based methods in most cases.

![title](images/pipeline.png)

## Getting started 

### (1) Clone the repository

```
git clone https://github.com/StarNextDay/Robust-DAPS.git

cd Robust-DAPS
```


### (2) Download pretrained checkpoint

From the [link](https://drive.google.com/drive/folders/1bcWh3XuQzdct4-UPTrIX-lvs47OiLaOM), download the checkpoint "celebahq_p2.pt" and paste it to ./models/;

From the [link](https://drive.google.com/drive/folders/1RMLqG_c7tWVzQlQrFA8bL0rRGQrEmPEh?usp=drive_link), download the checkpoint "ffhq_10m.pt" and paste it to ./models/;

From the [link](https://drive.google.com/drive/folders/1RMLqG_c7tWVzQlQrFA8bL0rRGQrEmPEh?usp=drive_link), download the checkpoint "imagenet256.pt" and paste it to ./models/;
```
mkdir models
mv {DOWNLOAD_DIR}/celebahq_p2.pt ./models/celebahq_p2.pt
mv {DOWNLOAD_DIR}/ffhq_10m.pt ./models/ffhq_10m.pt
mv {DOWNLOAD_DIR}/imagenet256.pt ./models/imagenet.pt
```
{DOWNLOAD_DIR} is the directory that you downloaded checkpoint to.


### (3) Set environment

We use the external codes for motion-blurring and non-linear deblurring.

```
git clone https://github.com/VinAIResearch/blur-kernel-space-exploring bkse

git clone https://github.com/LeviBorodenko/motionblur motionblur
```

From the [link](https://drive.google.com/file/d/1vRoDpIsrTRYZKsOMPNbPcMtFDpCT6Foy/view), download the checkpoint "GOPRO_wVAE.pth" and paste it to ./bkse/experiments/pretrained/.
```
mv {DOWNLOAD_DIR}/GOPRO_wVAE.pt ./bkse/experiments/pretrained/
```
{DOWNLOAD_DIR} is the directory that you downloaded checkpoint to.

Install dependencies

```
conda env create -f environment.yml
conda activate robustdaps
```

## Inference
```
### example for Motion deblurring task
### Robust-GD
python robust_gd_pipeline.py --dataset "ffhq" --cuda 0 --task "motion_deblur" -n 300 -bn 0 -en 5 --noise_level 0.05 --rate -1 --epsilon 0.1
### Robust-CG
python robust_pipeline.py --dataset "ffhq" --cuda 0 --task "motion_deblur" -n 300 -bn 0 -en 5 --noise_level 0.05 --rate -1 --epsilon 0.1
```

## Citation

If you find our work interesting, please consider citing
```
@inproceedings{zheng2026image,
  title = {Outlier-Robust Diffusion Solvers for Inverse Problems},
  author={Zheng, Yang and Liu, Jiahua and Pang, Tongyao and Li, Wen and Liu, Zhaoqiang},
  booktitle={CVPR},
  year={2026}
}
```