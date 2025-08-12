import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
from pathlib import Path
import argparse
from dataset import ExpertDataset
from tools import tiny_subset
from unet import UNet
from diffusion_schedule import q_t
from utils import set_seed, save_checkpoint, save_samples


def main(args):
    """Main training loop for a single expert model."""
    set_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    epochs = 2 if args.sanity else args.epochs
    log_every_epoch = 1 if args.sanity else 100
    lr = args.lr
    batch_size = 4 if args.sanity else args.batch_size
    sanity = True if args.sanity else False
    sanity_num_examples = 8


    # --- 1. Setup Directories ---
    output_dir = Path(args.output_dir)
    checkpoint_dir = output_dir / "checkpoints"
    samples_dir = output_dir / "samples"

    # Create a specific folder for this expert
    expert_folder_name = f"{args.expert_type}_{args.expert_class}"
    expert_checkpoint_dir = checkpoint_dir / expert_folder_name
    expert_samples_dir = samples_dir / expert_folder_name
    expert_checkpoint_dir.mkdir(parents=True, exist_ok=True)
    expert_samples_dir.mkdir(parents=True, exist_ok=True)

    model_path = expert_checkpoint_dir / f"expert_{args.expert_type}_{args.expert_class}.pth"

    # --- 2. Configure Dataset and Model ---
    print(f"--- Configuring training for EXPERT: {args.expert_type.upper()} - {args.expert_class.upper()} ---")

    # The dataset is configured based on the expert type and class
    dataset = ExpertDataset(
        expert_type=args.expert_type,
        expert_class=args.expert_class,
        size=10000,
        img_size=args.img_size
    )
    if sanity:
        dataset = tiny_subset(dataset, sanity_num_examples)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=4)

    # Determine input channels (1 for grayscale shape, 3 for color)
    in_channels = 1 if args.expert_type == 'shape' else 3

    # Initialize an UNCONDITIONAL model
    model = UNet(in_channels=in_channels, num_classes=None).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    # --- 3. Training Loop ---
    for epoch in range(epochs):
        epoch_loss = 0.0
        for i, x0 in enumerate(tqdm(dataloader, desc=f"Epoch {epoch + 1}/{epochs}")):
            optimizer.zero_grad()
            x0 = x0.to(device)

            # Sample a random time t for each image in the batch
            t = torch.rand(x0.shape[0], device=device) * (1.0 - 1e-3) + 1e-3

            # Apply forward noise process
            xt, eps = q_t(x0, t)

            # Predict noise (unconditionally)
            eps_hat = model(xt, t)

            # Calculate loss and update
            loss = ((eps - eps_hat) ** 2).mean()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        print(f"Epoch {epoch + 1} Average Loss: {epoch_loss / len(dataloader):.4f}")

        # --- 4. Validation Sampling ---
        if (epoch + 1) % log_every_epoch == 0:
            print("--> Generating validation samples...")
            sample_filepath = expert_samples_dir / f"epoch_{epoch + 1}.png"
            save_samples(model, device, args.img_size, in_channels, sample_filepath)

    # --- 5. Save Final Checkpoint ---
    save_checkpoint(model, optimizer, epochs, model_path)
    print(f"--- Training complete. Model saved to {model_path} ---")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Train a single-concept expert diffusion model.")
    parser.add_argument('--expert_type', type=str, required=True, choices=['shape', 'color'],
                        help="The type of expert to train ('shape' or 'color').")
    parser.add_argument('--expert_class', type=str, required=True,
                        help="The specific class for the expert (e.g., 'circle', 'red').")
    parser.add_argument('--output_dir', type=str, default='experts_output',
                        help="Root directory to save checkpoints and samples.")
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=2e-4)
    parser.add_argument('--img_size', type=int, default=64)
    parser.add_argument('--log_every', type=int, default=10,
                        help="Frequency (in epochs) to save validation samples.")
    parser.add_argument("--sanity", action='store_true', help="Run sanity checks to ensure that the model is running")
    args = parser.parse_args()
    main(args)
