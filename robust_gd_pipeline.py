import argparse, os, yaml
import torch
import torch.nn as nn
import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
import matplotlib.pyplot as plt
from functools import partial
import shutil
import lpips
import glob
import gc
import json
from tqdm import tqdm
from robust_gd_sampler import get_sampler
from forward_operator import get_operator
from guided_diffusion.unet import create_model
from model.precond import VPPrecond
from noise import *

class DiffusionModel(nn.Module):
    """
    A class representing a diffusion model.
    Methods:
        score(x, sigma): Calculates the score function of time-varying noisy distribution:

                \nabla_{x_t}\log p(x_t;\sigma_t)

        tweedie(x, sigma): Calculates the expectation of clean data (x0) given noisy data (xt):

             \mathbb{E}_{x_0 \sim p(x_0 \mid x_t)}[x_0 \mid x_t]
    """

    def __init__(self):
        super(DiffusionModel, self).__init__()
        # Check if either `score` or `tweedie` is overridden
        if (self.score.__func__ is DiffusionModel.score and
                self.tweedie.__func__ is DiffusionModel.tweedie):
            raise NotImplementedError(
                "Either `score` or `tweedie` method must be implemented."
            )

    def score(self, x, sigma):
        """
            x       : noisy state at time t, torch.Tensor([B, *data.shape])
            sigma   : noise level at time t, scaler
        """
        d = self.tweedie(x, sigma)
        return (d - x) / sigma ** 2

    def tweedie(self, x, sigma):
        """
            x       : noisy state at time t, torch.Tensor([B, *data.shape])
            sigma   : noise level at time t, scaler
        """
        return x + self.score(x, sigma) * sigma ** 2

class DDPM(DiffusionModel):
    """
    DDPM (Diffusion Denoising Probabilistic Model)
    Attributes:
        model (VPPrecond): The neural network used for denoising.

    Methods:
        __init__(self, model_config, device='cuda'): Initializes the DDPM object.
        tweedie(self, x, sigma=2e-3): Applies the DDPM model to denoise the input, using VP preconditioning from EDM.
    """

    def __init__(self, model_config, device='cuda', requires_grad=False):
        super().__init__()
        self.model = VPPrecond(model=create_model(**model_config), learn_sigma=model_config['learn_sigma'],
                               conditional=model_config['class_cond']).to(device)
        self.model.eval()
        self.model.requires_grad_(requires_grad)

    def tweedie(self, x, sigma=2e-3):
        return self.model(x, torch.as_tensor(sigma).to(x.device))


def load_yaml(file_path: str) -> dict:
    with open(file_path) as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
    return config

def normalize_np(img):
    """ Normalize img in arbitrary range to [0, 1] """
    img -= -1
    img /= 2
    img = np.clip(img, a_min=0, a_max=1)
    return img

def clear_color(x: torch.Tensor) -> np.ndarray:
    if torch.is_complex(x):
        x = torch.abs(x)
    if x.shape[1] == 3:
        x = x.detach().cpu().squeeze().numpy()
        return normalize_np(np.transpose(x, (1,2,0)))
    elif x.shape[1] == 1:
        x = x.detach().cpu().squeeze().numpy()
        return normalize_np(x)
    else:
        raise NotImplementedError

def batch(model, logdir, dataset='celeba', n = 100, task = None, device='cuda', begin = 0, end = -1, noise_level = 0.1, rate = 0.5, epsilon = 0.2, kernel_size = 61):
    ### Preparation
    dtype = torch.float32
    image_paths = sorted(glob.glob(f'./data/{dataset}/*.png'))[:n]
    total_psnrs, total_ssims, total_lpipss = [], [], []
    tasks = ['inpainting', 'super_resolution', 'nonlinear_deblur', 'gaussian_deblur', 'motion_deblur', 'phase_retrieval', 'id']
    assert(task in tasks)
    log = os.path.join(logdir, 'log.txt')
    record = os.path.join(logdir, "record")
    os.makedirs(record, exist_ok=True)
    imgdir = os.path.join(logdir, "images")
    os.makedirs(imgdir, exist_ok=True)
    codedir = os.path.join(logdir, 'code')
    os.makedirs(codedir, exist_ok=True)
    code_names = ['robust_gd_pipeline.py', 'robust_gd_sampler.py']
    for code_name in code_names:
        shutil.copyfile(code_name, os.path.join(codedir, code_name)) 
    with open(log, "a") as f:
        print(f'Robust-DIFF-GD: {n} Pictures', file = f)
        if rate > 0:
            print(f'Poisson Noise Level: {rate}', file = f)
        else:
            rate = None
        print(f'Gaussian Noise Level: {noise_level}', file = f)
        if task in ['gaussian_deblur', 'motion_deblur']:
            print(f'Kernel Size: {kernel_size}x{kernel_size}', file = f)
        print(f'Huber Epsilon Corrupted: {epsilon}', file = f)
    noiser = Noise(sigma = noise_level, rate = rate)
    loss_fn_alex = lpips.LPIPS(net='alex').to(device)
    if end == -1:
        end = n
    image_paths = image_paths[begin:end]
    ###
    ### End Preparation
    ###
    for img_path in tqdm(image_paths, desc="Processing Images", unit="image"):
        ### record tmp information
        seed = int(os.path.splitext(os.path.basename(img_path))[0])
        torch_seed(seed)
        psnrs, ssims, lpipss = [], [], []
        model.eval()
        dtype = torch.float32
        gt_img_path = img_path
        gt_img = Image.open(gt_img_path).convert("RGB")
        ref_numpy = np.array(gt_img) / 255.0
        x_orig = ref_numpy * 2 - 1
        x_orig = x_orig.transpose(2, 0, 1)
        ref_img = torch.Tensor(x_orig).to(dtype).to(device).unsqueeze(0)
        ref_img.requires_grad = False
        # Prepare Operator and noise
        ### Sampler Config
        sampler_config = {
                "latent": False,
                "annealing_scheduler_config": {
                    "num_steps": 200,
                    "sigma_max": 100,
                    "sigma_min": 0.1,
                    "sigma_final": 0,
                    "schedule": 'linear',
                    "timestep": 'poly-7'
                },
                "diffusion_scheduler_config": {
                    "num_steps": 5,
                    "sigma_min": 0.05,
                    "sigma_final": 0,
                    "schedule": 'linear',
                    "timestep": 'poly-7',
                }
            }
        ################################################################
        if task == 'inpainting':
            lgvd_config = {
                "num_steps": 100 ,
                "lr": 1e-4 ,
                "tau": 0.01 ,
                "lr_min_ratio": 0.01,
                "noise_level": noise_level,
                "rate": rate,
                "gamma": 0.4,
                "epsilon": epsilon,
                "threshold": 0.01,
                "phi": 1e-3
            }
            operator_config = {
                "name": "inpainting" ,
                "mask_type": "random" ,
                "mask_prob_range": [ 0.70, 0.71 ] ,  # for random
                "resolution": 256 ,
                "sigma": noise_level
            }
        ################################################################
        elif task == 'super_resolution':
            lgvd_config = {
                "num_steps": 100 ,
                "lr": 1e-4 ,
                "tau": 0.01 ,
                "lr_min_ratio": 0.01,
                "noise_level": noise_level,
                "rate": rate,
                'gamma': 2,
                "epsilon": epsilon,
                "threshold": 0.02,
                "phi": 1e-3
            }
            operator_config = {
                "name": "down_sampling" ,
                "resolution": 256 ,
                "scale_factor": 4 ,
                "sigma": noise_level
            }
        elif task == 'gaussian_deblur':
            lgvd_config = {
                "num_steps": 100 ,
                "lr": 1e-4 ,
                "tau": 0.01 ,
                "lr_min_ratio": 0.01,
                "noise_level": noise_level,
                "rate": rate,
                'gamma': 2,
                "epsilon": epsilon,
                "threshold": 0.02,
                "phi": 1e-3
            }
            operator_config = {
                "name": "gaussian_blur" ,
                "kernel_size": kernel_size ,
                "intensity": 3.0 ,
                "sigma": noise_level,
                "device": device
            }
        ################################################################
        elif task == 'motion_deblur':
            lgvd_config = {
                "num_steps": 100 ,
                "lr": 5e-5 ,
                "tau": 0.01 ,
                "lr_min_ratio": 0.01,
                "noise_level": noise_level,
                "rate": rate,
                'gamma': 2,
                "epsilon": epsilon,
                "threshold": 0.02,
                "phi": 1e-3
            }
            operator_config = {
                "name": "motion_blur" ,
                "kernel_size": kernel_size ,
                "intensity": 0.5 ,
                "sigma": noise_level,
                "device": device
            }
        ################################################################
        elif task == 'nonlinear_deblur':
            lgvd_config = {
                "num_steps": 100 ,
                "lr": 5e-5 ,
                "tau": 0.01 ,
                "lr_min_ratio": 0.01,   
                "noise_level": noise_level,
                "rate": rate,
                'gamma': 4,
                "epsilon": epsilon,
                "threshold": 0.01,
                "phi": 1e-4
            }
            operator_config = {
                "name": "nonlinear_blur" ,
                "opt_yml_path": "forward_operator/bkse/options/generate_blur/default.yml" ,
                "sigma": noise_level,
                "device": device
            }
        ################################################################
        elif task == 'phase_retrieval':
            lgvd_config = {
                "num_steps": 100,
                "lr": 5e-5,
                "tau": 0.01,
                "lr_min_ratio": 0.01,
                "noise_level": noise_level,
                "rate": rate,
                'gamma': 4
            }
            operator_config = {
                "name": "phase_retrieval",
                "oversample": 2.0,
                "sigma": noise_level,
                "device": device
            }
        elif task == 'id':
            sampler_config = {
                "latent": False,
                "annealing_scheduler_config": {
                    "num_steps": 100,
                    "sigma_max": 100,
                    "sigma_min": 0.1,
                    "sigma_final": 0,
                    "schedule": 'linear',
                    "timestep": 'poly-7'
                },
                "diffusion_scheduler_config": {
                    "num_steps": 1,
                    "sigma_min": 0.05,
                    "sigma_final": 0,
                    "schedule": 'linear',
                    "timestep": 'poly-7',
                }
            }
            lgvd_config = {
                "num_steps": 100 ,
                "lr": 1e-4 ,
                "tau": 0.01 ,
                "lr_min_ratio": 0.01,
                "noise_level": noise_level,
                "rate": rate,
                'gamma': 4,
                "epsilon": epsilon,
                "threshold": 0.002,
                "phi": 1e-3
            }
            operator_config = {
                "name": "identical",
                "sigma": noise_level,
                "device": device
            }
        operator = get_operator(**operator_config)    
        y_n = operator.forward(ref_img)
        y_n = noiser(y_n)
        if epsilon > 0:
            y_n = epsilon_outlier(y_n, epsilon)  # Epsilon outlier
        if task == "inpainting":
            y_n = operator.forward(y_n)
        ###
        picture_name = os.path.basename(img_path)
        tmp_imgdir = os.path.join(imgdir, os.path.splitext(picture_name)[0])
        os.makedirs(tmp_imgdir, exist_ok=True)
        plt.imsave(os.path.join(tmp_imgdir, 'measurement.png'), clear_color(y_n.clone()))
        plt.imsave(os.path.join(tmp_imgdir, 'origin.png'), clear_color(ref_img.clone()))
        ###
        sampler = get_sampler(**sampler_config, lgvd_config = lgvd_config)
        x_start = sampler.get_start(ref_img)
        sample = sampler.sample(model, x_start, operator, y_n, evaluator=None, verbose=True, record=False)
        #### Record Information
        with torch.no_grad():
            output = torch.clamp(sample.detach().clone(), -1, 1)
            output_numpy = output.detach().cpu().squeeze().numpy()
            output_numpy = (output_numpy + 1) / 2
            output_numpy = np.transpose(output_numpy, (1, 2, 0))
            # calculate psnr
            tmp_psnr = peak_signal_noise_ratio(ref_numpy, output_numpy)
            # calculate ssim
            tmp_ssim = structural_similarity(ref_numpy, output_numpy, channel_axis=2, data_range=1)
            # calculate lpips
            rec_img_torch = torch.from_numpy(output_numpy).permute(2, 0, 1).unsqueeze(0).float().to(device)
            gt_img_torch = torch.from_numpy(ref_numpy).permute(2, 0, 1).unsqueeze(0).float().to(device)
            rec_img_torch = rec_img_torch * 2 - 1
            gt_img_torch = gt_img_torch * 2 - 1
            lpips_alex = loss_fn_alex(gt_img_torch, rec_img_torch).item()
            psnrs.append(tmp_psnr)
            ssims.append(tmp_ssim)
            lpipss.append(lpips_alex)
        max_idx = np.argmax(psnrs)
        tmp_psnr = psnrs[max_idx]      
        tmp_ssim = ssims[max_idx]        
        lpips_alex = lpipss[max_idx]
        with open(log, "a") as f:
            picture_name = os.path.basename(img_path)
            tmp_imgdir = os.path.join(imgdir, os.path.splitext(picture_name)[0])
            os.makedirs(tmp_imgdir, exist_ok=True)
            plt.imsave(os.path.join(tmp_imgdir, 'result.png'), clear_color(sample.clone()))
            print(f'{picture_name}: psnr: {tmp_psnr}, ssims: {tmp_ssim}, lpips: {lpips_alex}', file = f)
        ### Save record as Json
        record_dir = os.path.join(record, os.path.splitext(picture_name)[0] + '.json')
        with open(record_dir, "w") as f:
            json.dump({
                "psnr": psnrs,
                "ssim": ssims,
                "lpips_alex": lpipss
            }, f)
        total_psnrs.append(tmp_psnr)
        total_ssims.append(tmp_ssim)
        total_lpipss.append(lpips_alex)
    # Calculate avg and std
    avg_psnr = np.mean(total_psnrs)
    avg_ssim = np.mean(total_ssims)
    avg_lpips = np.mean(total_lpipss)
    with open(log, "a") as f:
        print(f'avg psnr: {avg_psnr}, avg ssims: {avg_ssim}, avg lpips: {avg_lpips}', file = f)
    std_psnr = np.std(total_psnrs)
    std_ssim = np.std(total_ssims)
    std_lpips = np.std(total_lpipss)
    with open(log, "a") as f:
        print(f'std psnr: {std_psnr}, std ssims: {std_ssim}, std lpips: {std_lpips}', file = f)
    return avg_psnr, avg_ssim, avg_lpips


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-e",
        "--eta",
        type=float,
        nargs="?",
        help="eta for ddim sampling (0.0 yields deterministic sampling)",
        default=0.0
    )

    parser.add_argument(
        "-l",
        "--logdir",
        type=str,
        nargs="?",
        help="logdir",
        default="./robust_diff_gd"
    )

    parser.add_argument(
        "--dataset",
        type=str,
        nargs="?",
        help="dataset",
        default="celeba"
    )

    parser.add_argument(
        "-t",
        "--task",
        type=str,
        nargs="?",
        help="inpainting, super_resolution, gaussian_deblur, motion_deblur, nonlinear_deblur, phase_retrieval",
        default='inpainting'
    )

    parser.add_argument(
        "-n",
        "--number",
        type=int,
        nargs="?",
        help="number of test images",
        default=1
    )

    parser.add_argument(
        "-bn",
        "--begin_number",
        type=int,
        nargs="?",
        help="begin number",
        default=0
    )

    parser.add_argument(
        "-en",
        "--end_number",
        type=int,
        nargs="?",
        help="end number",
        default=-1
    )

    parser.add_argument(
        "--cuda",
        type=int,
        nargs="?",
        help="cuda device ID",
        default=1
    )
    
    parser.add_argument(
        "--noise_level",
        type=float,
        nargs="?",
        help="Noise Level",
        default=0.1
    )
    
    parser.add_argument(
        "--rate",
        type=float,
        nargs="?",
        help="Poisson Noise Level",
        default=0.5
    )
    
    parser.add_argument(
        "--epsilon",
        type=float,
        nargs="?",
        help="Huber Epsilon Corrupted",
        default=0.2
    )
    return parser

def torch_seed(seed=0):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.cuda.manual_seed_all(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)

if __name__ == "__main__":
    torch_seed(123) ### Set the random Seed
    # Load configurations
    parser = get_parser()
    opt, unknown = parser.parse_known_args()
    # os.environ["CUDA_VISIBLE_DEVICES"] = f"{opt.cuda}"
    img_model_config = 'model_configs/model_config_{}.yaml'.format(opt.dataset)
    device = torch.device(f"cuda:{opt.cuda}" if torch.cuda.is_available() else "cpu")
    img_model_config = load_yaml(img_model_config)
    model = DDPM(**img_model_config, device=device)
    ###
    # Define the DDIM scheduler
    import time
    timestamp = time.strftime("%Y-%m-%d_%H-%M-%S")
    # Put timeStep into the Log directory
    logdir = os.path.join(opt.logdir, opt.dataset, opt.task, timestamp)
    os.makedirs(logdir,exist_ok=True)
    # Intermediate Layer Optimization
    batch(model, logdir, dataset=opt.dataset, n=opt.number, task=opt.task, device=device, begin=opt.begin_number, end=opt.end_number, noise_level=opt.noise_level, rate=opt.rate, epsilon=opt.epsilon)