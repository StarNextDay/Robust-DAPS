from abc import ABC, abstractmethod
from .resizer import Resizer
import torch.nn.functional as F
from .fastmri_utils import fft2c_new
from .motionblur.motionblur import Kernel

import torch
import torch.nn as nn
import scipy
import numpy as np
import yaml
import warnings

__OPERATOR__ = {}


def register_operator(name: str):
    def wrapper(cls):
        if __OPERATOR__.get(name, None):
            if __OPERATOR__[name] != cls:
                warnings.warn(f"Name {name} is already registered!", UserWarning)
        __OPERATOR__[name] = cls
        cls.name = name
        return cls
    return wrapper


def get_operator(name: str, **kwargs):
    if __OPERATOR__.get(name, None) is None:
        raise NameError(f"Name {name} is not defined.")
    return __OPERATOR__[name](**kwargs)


class Operator(ABC):
    def __init__(self, sigma=0.05):
        self.sigma = sigma

    @abstractmethod
    def __call__(self, x):
        pass

    def measure(self, x):
        y0 = self(x)
        return y0 + self.sigma * torch.randn_like(y0)
    
    def forward(self, x):
        return self(x)

    def error(self, x, y):
        return ((self(x) - y) ** 2).flatten(1).sum(-1)

    def log_likelihood(self, x, y):
        return -self.error(x, y) / 2 / self.sigma ** 2

    def likelihood(self, x, y):
        return torch.exp(self.log_likelihood(x, y))

@register_operator(name='compressed_sensing')
class CS(Operator):
    def __init__(self, channels=3, img_dim=256, ratio=0.25, device='cuda', sigma=0.0): #ratio = 2 or 4
        super().__init__(sigma)
        self.img_dim = img_dim
        self.channels = channels
        self.total_dims = channels * img_dim * img_dim
        self.measurement_dim = int(self.img_dim * np.sqrt(ratio))
        self.measurement_dims = self.measurement_dim * self.measurement_dim * channels
        # Measurement Matrix A
        self.A_martix = torch.randn(self.measurement_dims, self.total_dims).to('cpu')

    def forward(self, x):
        """
        y = Ax
        x: [batch_size, channels, height, width]
        return: [batch_size, measurement_dims]
        """
        A_martix = self.A_martix.to(x.device)
        batch_size = x.shape[0]
        # Flatten x
        x_flat = x.reshape(batch_size, -1)  # [batch_size, total_dims]
        # Measurement
        y = torch.mm(x_flat, A_martix.t())  # [batch_size, measurement_dims]
        y = y.reshape(batch_size, self.channels, self.measurement_dim, self.measurement_dim)
        return y
    
    def __call__(self, x: torch.Tensor):
        """
        Standard call interface for the Operator
        """
        return self.forward(x)


@register_operator(name='block_compressed_sensing')
class BlockCompressedSensing(Operator):
    """
    Block Compressed Sensing (BCS) measurement operator.
    Uses a small Phi_block matrix for fast, memory-efficient measurement.
    Phi_block is stored on the CPU and moved to the GPU for computation.
    """
    def __init__(self, 
                 resolution=256, 
                 channels=3,
                 sampling_rate=0.25,      # Overall sampling rate M/N
                 block_size=64,           # Block side length (e.g., 16x16)
                 device='cuda',           # Target computation device
                 sigma=0.0):              # Noise parameter
        
        super().__init__(sigma)
        
        # --- 1. Define Global Dimensions ---
        self.H = resolution
        self.W = resolution
        self.C = channels
        self.N = self.H * self.W * self.C  # Total signal dimension
        self.target_device = device

        # --- 2. Define Block Dimensions ---
        self.block_size = block_size
        self.num_blocks_h = self.H // block_size
        self.num_blocks_w = self.W // block_size
        self.blocks_num = int(self.H / block_size)
        
        # Total number of blocks in the image (per channel)
        self.num_blocks = self.num_blocks_h * self.num_blocks_w
        
        # Signal dimension within one block (n)
        self.n_block = self.block_size * self.block_size * self.C  
        
        # Measurement dimension within one block (m)
        self.sampling_rate = sampling_rate
        self.h = int(block_size * (sampling_rate ** 0.5))
        self.w = int(block_size * (sampling_rate ** 0.5))
        self.H_n = self.h * self.blocks_num
        self.W_n = self.w * self.blocks_num
        self.m_block = self.h * self.w * self.C
        
        # Total measurement dimension (M = m * Total Blocks)
        self.M_total = self.m_block * self.num_blocks
        
        # Error check for block size
        if self.H % block_size != 0 or self.W % block_size != 0:
            raise ValueError(f"Resolution {resolution} must be divisible by block_size {block_size}.")
        
        # --- 3. Create the Small Measurement Matrix Phi_block on the CPU ---
        # This is a small matrix, generation is instant and memory is low.
        # Using a random Gaussian matrix
        self.Phi_block = torch.randn(self.m_block, self.n_block, 
                                         dtype=torch.float32, device=device)

    def forward(self, x: torch.Tensor):
        """
        Executes the Block Compressed Sensing measurement operation.
        
        Args:
            x (torch.Tensor): Input image tensor, shape [B, C, H, W]
        
        Returns:
            torch.Tensor: Measurement vector y, shape [B, M_total]
        """
        B = x.shape[0]
        
        # 1. Move Phi_block to the target device (GPU)
        # For small matrices, the transfer overhead is minimal.
        Phi_block = self.Phi_block
        
        # 2. Reshape and Permute the input image for efficient block processing
        
        # Unfold (Tiling): Convert [B, C, H, W] to [B, C*H/b, W/b, b, b]
        # Then reshape to [B * Num_Blocks, C*b*b]
        
        # Step 2a: Split into patches using F.unfold (Kernel size = block_size)
        # patches shape: [B, C*b*b, Num_Blocks]
        patches = F.unfold(x, kernel_size=self.block_size, stride=self.block_size)
        
        # Step 2b: Reshape patches for batch matrix multiplication
        # block_vectors shape: [B * Num_Blocks, n_block]
        # n_block = C * b * b
        num_blocks = patches.shape[2] # Total number of blocks (H/b * W/b)
        block_vectors = patches.permute(0, 2, 1).reshape(B * num_blocks, self.n_block)
        
        # 3. Perform Block Measurement on GPU
        # Measurement: y_block = Phi_block @ x_block
        # Phi_block shape: [m_block, n_block]
        # x_block shape:   [B*Num_Blocks, n_block]
        # output shape:    [B*Num_Blocks, m_block]
        
        # Matmul: [B*Num_Blocks, n_block] @ [n_block, m_block] -> [B*Num_Blocks, m_block]
        # We use x_block @ Phi_block.T
        measured_blocks = torch.matmul(block_vectors, Phi_block.T)
        
        # 4. Concatenate and Final Reshape
        # Reshape to [B, M_total] where M_total = Num_Blocks * m_block
        measured_y = measured_blocks.reshape(B, self.C, self.H_n, self.W_n) / np.sqrt(self.n_block)
        
        print(measured_y.max(), measured_y.min())
        assert False
        # Result is kept on the GPU
        return measured_y

    def __call__(self, x: torch.Tensor):
        """
        Standard call interface for the Operator
        """
        return self.forward(x)

# Linear Operator
@register_operator(name='down_sampling')
class DownSampling(Operator):
    def __init__(self, resolution=256, scale_factor=4, device='cuda', sigma=0.05):
        super().__init__(sigma)
        # in_shape = [1, 3, resolution, resolution]
        # self.down_sample = Resizer(in_shape, 1 / scale_factor).to(device)
        
        scale = round(scale_factor)
        self.down_sample = torch.nn.AdaptiveAvgPool2d((resolution//scale,resolution//scale))

    def __call__(self, x):
        return self.down_sample(x)


def random_sq_bbox(img, mask_shape, image_size=256, margin=(16, 16)):
    """Generate a random sqaure mask for inpainting
    """
    B, C, H, W = img.shape
    h, w = mask_shape
    margin_height, margin_width = margin
    maxt = image_size - margin_height - h
    maxl = image_size - margin_width - w

    # bb
    t = np.random.randint(margin_height, maxt)
    l = np.random.randint(margin_width, maxl)

    # make mask
    mask = torch.ones([B, C, H, W], device=img.device)
    mask[..., t:t + h, l:l + w] = 0

    return mask, t, t + h, l, l + w


class mask_generator:
    def __init__(self, mask_type, mask_len_range=None, mask_prob_range=None,
                 image_size=256, margin=(32, 32)):
        """
        (mask_len_range): given in (min, max) tuple.
        Specifies the range of box size in each dimension
        (mask_prob_range): for the case of random masking,
        specify the probability of individual pixels being masked
        """
        assert mask_type in ['box', 'random', 'both', 'extreme']
        self.mask_type = mask_type
        self.mask_len_range = mask_len_range
        self.mask_prob_range = mask_prob_range
        self.image_size = image_size
        self.margin = margin

    def _retrieve_box(self, img):
        l, h = self.mask_len_range
        l, h = int(l), int(h)
        mask_h = np.random.randint(l, h)
        mask_w = np.random.randint(l, h)
        mask, t, tl, w, wh = random_sq_bbox(img,
                                            mask_shape=(mask_h, mask_w),
                                            image_size=self.image_size,
                                            margin=self.margin)
        return mask, t, tl, w, wh

    def _retrieve_random(self, img):
        total = self.image_size ** 2
        # random pixel sampling
        l, h = self.mask_prob_range
        prob = np.random.uniform(l, h)
        mask_vec = torch.ones([1, self.image_size * self.image_size])
        samples = np.random.choice(self.image_size * self.image_size, int(total * prob), replace=False)
        mask_vec[:, samples] = 0
        mask_b = mask_vec.view(1, self.image_size, self.image_size)
        mask_b = mask_b.repeat(3, 1, 1)
        mask = torch.ones_like(img, device=img.device)
        mask[:, ...] = mask_b
        return mask

    def __call__(self, img):
        if self.mask_type == 'random':
            mask = self._retrieve_random(img)
            return mask
        elif self.mask_type == 'box':
            mask, t, th, w, wl = self._retrieve_box(img)
            return mask
        elif self.mask_type == 'extreme':
            mask, t, th, w, wl = self._retrieve_box(img)
            mask = 1. - mask
            return mask


@register_operator(name='inpainting')
class Inpainting(Operator):
    def __init__(self, mask_type, mask_len_range=None, mask_prob_range=None, resolution=256, device='cuda',
                 sigma=0.05):
        super().__init__(sigma)
        self.mask_gen = mask_generator(mask_type, mask_len_range, mask_prob_range, resolution)
        self.mask = None  # [B, 1, H, W]

    def __call__(self, x):
        if self.mask is None:
            self.mask = self.mask_gen(x)
            self.mask = self.mask[0:1, 0:1, :, :]
        return x * self.mask


@register_operator(name='identical')
class Inpainting(Operator):
    def __init__(self, device='cuda', sigma=0.05):
        super().__init__(sigma)

    def __call__(self, x):
        return x


class Blurkernel(nn.Module):
    def __init__(self, blur_type='gaussian', kernel_size=31, std=3.0, device=None):
        super().__init__()
        self.blur_type = blur_type
        self.kernel_size = kernel_size
        self.std = std
        self.device = device
        self.seq = nn.Sequential(
            nn.ReflectionPad2d(self.kernel_size // 2),
            nn.Conv2d(3, 3, self.kernel_size, stride=1, padding=0, bias=False, groups=3)
        )

        self.weights_init()

    def forward(self, x):
        return self.seq(x)

    def weights_init(self):
        if self.blur_type == "gaussian":
            n = np.zeros((self.kernel_size, self.kernel_size))
            n[self.kernel_size // 2, self.kernel_size // 2] = 1
            k = scipy.ndimage.gaussian_filter(n, sigma=self.std)
            k = torch.from_numpy(k)
            self.k = k
            for name, f in self.named_parameters():
                f.data.copy_(k)
        elif self.blur_type == "motion":
            k = Kernel(size=(self.kernel_size, self.kernel_size), intensity=self.std).kernelMatrix
            k = torch.from_numpy(k)
            self.k = k
            for name, f in self.named_parameters():
                f.data.copy_(k)

    def update_weights(self, k):
        if not torch.is_tensor(k):
            k = torch.from_numpy(k).to(self.device)
        for name, f in self.named_parameters():
            f.data.copy_(k)

    def get_kernel(self):
        return self.k


@register_operator(name='gaussian_blur')
class GaussianBlur(Operator):
    def __init__(self, kernel_size, intensity, device='cuda', sigma=0.05):
        super().__init__(sigma)
        self.device = device
        self.kernel_size = kernel_size
        self.conv = Blurkernel(blur_type='gaussian',
                               kernel_size=kernel_size,
                               std=intensity,
                               device=device).to(device)
        self.kernel = self.conv.get_kernel()
        self.conv.update_weights(self.kernel.type(torch.float32))
        self.conv.requires_grad_(False)

    def __call__(self, data):
        return self.conv(data)


@register_operator(name='motion_blur')
class MotionBlur(Operator):
    def __init__(self, kernel_size, intensity, device='cuda', sigma=0.05):
        super().__init__(sigma)
        self.device = device
        self.kernel_size = kernel_size
        self.conv = Blurkernel(blur_type='motion',
                               kernel_size=kernel_size,
                               std=intensity,
                               device=device).to(device)  # should we keep this device term?

        self.kernel = Kernel(size=(kernel_size, kernel_size), intensity=intensity)
        kernel = torch.tensor(self.kernel.kernelMatrix, dtype=torch.float32)
        self.conv.update_weights(kernel)
        self.conv.requires_grad_(False)

    def __call__(self, data):
        # A^T * A
        return self.conv(data)


# Non-linear Operator
@register_operator(name='phase_retrieval')
class PhaseRetrieval(Operator):
    def __init__(self, oversample=0.0, resolution=256, sigma=0.05):
        super().__init__(sigma)
        self.pad = int((oversample / 8.0) * resolution)

    def __call__(self, x):
        x = x * 0.5 + 0.5  # [-1, 1] -> [0, 1]
        x = F.pad(x, (self.pad, self.pad, self.pad, self.pad))
        if not torch.is_complex(x):
            x = x.type(torch.complex64)
        fft2_m = torch.view_as_complex(fft2c_new(torch.view_as_real(x)))
        amplitude = fft2_m.abs()
        # amplitude = (amplitude - amplitude.min()) / (amplitude.max() - amplitude.min())
        return amplitude


@register_operator(name='nonlinear_blur')
class NonlinearBlur(Operator):
    def __init__(self, opt_yml_path, device='cuda', sigma=0.05):
        super().__init__(sigma)
        self.device = device
        self.blur_model = self.prepare_nonlinear_blur_model(opt_yml_path)
        self.blur_model.requires_grad_(False)

        np.random.seed(0)
        kernel_np = np.random.randn(1, 512, 2, 2) * 1.2
        random_kernel = (torch.from_numpy(kernel_np)).float().to(self.device)
        self.random_kernel = random_kernel
        self.random_kernel.requires_grad_(False)

    def prepare_nonlinear_blur_model(self, opt_yml_path):
        from .bkse.models.kernel_encoding.kernel_wizard import KernelWizard

        with open(opt_yml_path, "r") as f:
            opt = yaml.safe_load(f)["KernelWizard"]
            model_path = opt["pretrained"]
        blur_model = KernelWizard(opt)
        blur_model.eval()
        blur_model.load_state_dict(torch.load(model_path))
        blur_model = blur_model.to(self.device)
        self.random_kernel = torch.randn(1, 512, 2, 2).to(self.device) * 1.2
        return blur_model

    def call_old(self, data):
        # random_kernel = torch.randn(1, 512, 2, 2).to(self.device) * 1.2
        data = (data + 1.0) / 2.0  # [-1, 1] -> [0, 1]
        blurred = []
        for i in range(data.shape[0]):
            single_blurred = self.blur_model.adaptKernel(data[i:i + 1], kernel=self.random_kernel)
            blurred.append(single_blurred)
        blurred = torch.cat(blurred, dim=0)
        blurred = (blurred * 2.0 - 1.0).clamp(-1, 1)  # [0, 1] -> [-1, 1]
        return blurred

    def __call__(self, data):
        data = (data + 1.0) / 2.0  # [-1, 1] -> [0, 1]
        # random_kernel = self.random_kernel.repeat(data.shape[0], 1, 1, 1)
        blurred = self.blur_model.adaptKernel(data, kernel=self.random_kernel)
        blurred = (blurred * 2.0 - 1.0).clamp(-1, 1)  # [0, 1] -> [-1, 1]
        # blurred = []
        # for i in range(data.shape[0]):
        #     single_blurred = self.blur_model.adaptKernel(data[i:i + 1], kernel=self.random_kernel)
        #     blurred.append(single_blurred)
        # blurred = torch.cat(blurred, dim=0)
        # blurred = (blurred * 2.0 - 1.0).clamp(-1, 1)  # [0, 1] -> [-1, 1]
        return blurred


@register_operator(name='high_dynamic_range')
class HighDynamicRange(Operator):
    def __init__(self, device='cuda', scale=2, sigma=0.05):
        super().__init__(sigma)
        self.device = device
        self.scale = scale

    def __call__(self, data):
        return torch.clip((data * self.scale), -1, 1)
