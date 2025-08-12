# utils.py
import torch
from PIL import Image
import random
import numpy as np
from torchvision.utils import make_grid, save_image
import os
import matplotlib.pyplot as plt
from tqdm import tqdm

from diffusion_schedule import sigma, alpha


def set_seed(seed):
    """Sets the seed for reproducibility."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def save_checkpoint(model, optimizer, epoch, path):
    """Saves model and optimizer state."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
    }, path)


@torch.no_grad()
def save_samples(model, device, img_size, in_channels, filepath, num_samples=16, timesteps=100):
    """
    Generates and saves samples from an unconditional diffusion model using a DDIM sampler.
    This function is corrected to not pass labels to an unconditional model.
    """
    model.eval()
    # Start with pure random noise
    x = torch.randn(num_samples, in_channels, img_size, img_size, device=device)

    # Define the DDIM timesteps
    time_steps = torch.linspace(1.0, 1e-3, timesteps + 1, device=device)

    for i in tqdm(range(timesteps), desc="DDIM Sampling", leave=False):
        t_now = time_steps[i]
        t_next = time_steps[i + 1]

        # Create a tensor of the current timestep for the whole batch
        t_tensor = torch.full((num_samples,), t_now, device=device)

        # Predict the noise using the UNet model (unconditionally)
        eps_hat = model(x, t_tensor)

        # Use the DDIM update rule to take a step backwards
        alpha_t = alpha(t_tensor).view(-1, 1, 1, 1)
        sigma_t = sigma(t_tensor).view(-1, 1, 1, 1)

        # Predict the original image x0
        x0_pred = (x - sigma_t * eps_hat) / alpha_t
        x0_pred.clamp_(-1, 1)

        alpha_t_next = alpha(t_next).view(-1, 1, 1, 1)
        sigma_t_next = sigma(t_next).view(-1, 1, 1, 1)

        # Calculate the next sample x_{t-1}
        x = alpha_t_next * x0_pred + sigma_t_next * eps_hat

    # Create a grid of the generated images
    grid = make_grid(x, nrow=4, normalize=True, value_range=(-1, 1))
    save_image(grid, filepath)
    print(f"Saved {num_samples} samples to {filepath}")
    model.train()

def load_checkpoint(model, optimizer, path, device):
    """Loads model and optimizer state."""
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    if optimizer:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    return checkpoint['epoch']

def visualize_images(
    data,
    num_images: int = 4,
    denormalize: bool = True,
    mean: list = [0.5],
    std: list = [0.5],
    save_path: str = None,
    title: str = None,
    show: bool = True,
):
    # --- Convert input to tensor ---
    if isinstance(data, Image.Image):
        data = torch.from_numpy(np.array(data)).unsqueeze(-1).permute(2, 0,
                                                                      1).float() / 255 if data.mode == 'L' else torch.from_numpy(
            np.array(data)).permute(2, 0, 1).float() / 255
    elif isinstance(data, np.ndarray):
        data = torch.from_numpy(data)

    data = data.clone().detach()  # Avoid modifying original

    # --- Normalize shape ---
    if data.ndim == 2:
        data = data.unsqueeze(0)  # (H, W) → (1, H, W)

    if data.ndim == 3:
        # Could be (C, H, W) or (H, W, C)
        if data.shape[0] <= 4:  # (C, H, W)
            batch = data.unsqueeze(0)  # (1, C, H, W)
        else:  # (H, W, C)
            data = data.permute(2, 0, 1)
            batch = data.unsqueeze(0)
    elif data.ndim == 4:
        batch = data
    else:
        raise ValueError(f"Unsupported input shape: {data.shape}")

    # --- Slice if needed ---
    batch = batch[:num_images]

    # --- De-normalize if required ---
    if denormalize:
        mean = torch.tensor(mean, device=batch.device).view(-1, 1, 1)
        std = torch.tensor(std, device=batch.device).view(-1, 1, 1)
        batch = batch * std + mean

    # --- Create grid ---
    grid_img = make_grid(batch, nrow=min(num_images, int(np.sqrt(num_images))), normalize=False)

    # --- Convert for plotting ---
    img = grid_img.permute(1, 2, 0).cpu().numpy()

    # Grayscale
    if img.shape[2] == 1:
        img = img.squeeze(-1)
        cmap = "gray"
    else:
        cmap = None

    # --- Plot ---
    plt.figure(figsize=(8, 8))
    if title:
        plt.title(title)
    plt.axis("off")
    plt.imshow(img, cmap=cmap)

    # --- Save or Show ---
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, bbox_inches='tight')
    if show:
        plt.show()
    plt.close()

def save_grid(tensor, path, in_channels: int = 3):
    # If grayscale, add a channel dimension for save_image
    if in_channels == 1:
        tensor = tensor.repeat(1, 3, 1, 1)
    # Normalize to [0, 1] for saving
    save_image(tensor.clamp(-1, 1), path, normalize=True, value_range=(-1, 1))
    print(f"Validation grid saved to {path}")

def plot_loss(losses, path, title="Training Loss"):
    """Plots and saves the training loss curve."""
    plt.figure(figsize=(10, 5))
    plt.plot(losses)
    plt.title(title)
    plt.xlabel("Iteration")
    plt.ylabel("Loss")
    plt.grid(True)
    plt.savefig(path)
    plt.close()
