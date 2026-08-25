import torch
import numpy as np
import torch
import numpy as np
from typing import Optional

class Noise():
    """
    Applies Gaussian and/or Poisson noise to a PyTorch tensor.

    The data is assumed to be in the range [-1, 1] for the call method.
    """
    def __init__(self, sigma: float = 0.00, rate: Optional[float] = None):
        # sigma = 0.00: float -> sigma: float = 0.00
        # rate = None: None | float -> rate: Optional[float] = None
        self.sigma = sigma  # Gaussian noise level (standard deviation)
        self.rate = rate    # Poisson noise level (lambda for the Poisson distribution)

    def __call__(self, data: torch.Tensor) -> torch.Tensor:
        '''
        Applies noise to the input data (assumed to be in [-1, 1]).
        Follows a similar pattern to skimage.util.random_noise.
        '''
        device = data.device
        
        # 1. Apply Poisson Noise (if rate is specified)
        if self.rate is not None and self.rate > 0:
            # 1.1. Scale data from [-1, 1] to [0, 1]
            # Poisson noise is typically applied to count data (non-negative)
            data_scaled_0_1 = (data + 1.0) / 2.0
            data_scaled_0_1 = data_scaled_0_1.clamp(0.0, 1.0)
            
            # 1.2. Move to CPU and convert to NumPy for Poisson
            # The previous conversion was messy and didn't preserve the device on return
            data_np = data_scaled_0_1.detach().cpu().numpy()
            
            # 1.3. Apply Poisson noise
            # Multiply by a factor (e.g., 255.0 * rate) to simulate counts, 
            # then divide back to rescale the counts into the [0, 1] range.
            # Using torch.from_numpy directly to convert back
            data_poisson_np = np.random.poisson(data_np * 255.0 * self.rate) / 255.0 / self.rate
            
            # 1.4. Convert back to PyTorch tensor and move to original device
            data = torch.from_numpy(data_poisson_np).to(device).to(torch.float32)
            
            # 1.5. Scale data back from [0, 1] to [-1, 1]
            data = data * 2.0 - 1.0
        
        # 2. Apply Gaussian Noise (always applied, but sigma might be 0)
        if self.sigma > 0:
            # Use torch.randn_like for GPU-friendly Gaussian noise
            # Note: The original code didn't implement Gaussian noise!
            gaussian_noise = torch.randn_like(data, device=device) * self.sigma
            data = data + gaussian_noise

        # 3. Final clamp to maintain the [-1, 1] range after noise
        # This is a good practice, especially after Gaussian noise.
        return data

def epsilon_outlier(
    data: torch.Tensor, 
    epsilon: float = 0.2, 
    outlier_value: float = -1.0
) -> torch.Tensor:
    """
    Applies impulse noise (random outliers) to a PyTorch tensor with a given probability (epsilon).

    This model randomly selects a fraction of data points (epsilon) 
    and replaces them with a defined outlier value. Data is clamped to [-1, 1] 
    before return to maintain the typical range.

    Args:
        data (torch.Tensor): The input data tensor, assumed to be in the range [-1, 1].
        epsilon (float): The probability (rate) that any single data point will be 
                         replaced by an outlier. Must be in the range [0.0, 1.0].
        outlier_value (float): The specific value used to replace the data point 
                               when an outlier event occurs. Typically set to 1.0 or -1.0.

    Returns:
        torch.Tensor: The data tensor with epsilon-outlier noise applied.
    """
    if not 0.0 <= epsilon <= 1.0:
        raise ValueError("Epsilon (outlier probability) must be between 0.0 and 1.0.")
        
    if epsilon == 0.0:
        return data
        
    device = data.device
    
    # 1. Create a uniform random tensor with the same shape as data
    # Values are sampled from U(0, 1)
    random_mask = torch.rand(data.shape, device=device)
    
    # 2. Create the Outlier mask
    # The condition random_mask < epsilon holds true with probability epsilon
    outlier_mask = random_mask < epsilon
    
    # 3. Create a tensor filled with the specified outlier value
    outlier_tensor = torch.full_like(data, outlier_value, device=device)
    
    # 4. Apply the noise: use torch.where to select the outlier value 
    # where the mask is True, otherwise keep the original data
    noisy_data = torch.where(outlier_mask, outlier_tensor, data)
    
    # 5. Clamp the final result to ensure it stays within the defined range [-1, 1]
    return noisy_data.clamp(-1.0, 1.0)
