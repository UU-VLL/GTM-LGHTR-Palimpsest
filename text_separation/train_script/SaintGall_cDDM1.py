import os
import sys
import math
import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import subprocess
import datetime

from PIL import Image

torch.cuda.empty_cache()

sys.path.append("/proj/berzelius-vll/shared")
from SaintGall_data_loader import DataLoader
from eval_text_separation import evaluate_text_separation


def get_gpu_usage():
    """
    Get current GPU usage information
    """
    try:
        result = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,memory.total', '--format=csv,noheader,nounits'], 
                              capture_output=True, text=True, timeout=5)
        if result.returncode == 0:
            lines = result.stdout.strip().split('\n')
            gpu_info = []
            for i, line in enumerate(lines):
                parts = line.split(', ')
                if len(parts) >= 3:
                    gpu_util = parts[0].strip()
                    mem_used = parts[1].strip()
                    mem_total = parts[2].strip()
                    gpu_info.append(f"GPU{i}: {gpu_util}% util, {mem_used}/{mem_total}MB")
            return gpu_info
        else:
            return ["GPU info unavailable"]
    except Exception as e:
        return [f"GPU monitoring error: {str(e)}"]

def print_gpu_status():
    """
    Print current GPU status
    """
    gpu_info = get_gpu_usage()
    for info in gpu_info:
        print(f"[GPU Status] {info}", flush=True)


class ConditionalDiffusionUNet(nn.Module):
    def __init__(self, time_dim=128, T=30):
        '''
        U-Net setup
        '''
        super().__init__()
        self.time_embedding = nn.Embedding(T, time_dim)
        
        # Encoder
        self.conv1 = nn.Conv2d(3 + time_dim, 64, 3, padding=1)
        self.conv2 = nn.Conv2d(64, 128, 3, padding=1)
        self.conv3 = nn.Conv2d(128, 256, 3, padding=1)
        self.conv4 = nn.Conv2d(256, 512, 3, padding=1)
        
        # Decoder
        self.upconv1 = nn.ConvTranspose2d(512, 256, 3, padding=1)
        self.upconv2 = nn.ConvTranspose2d(256, 128, 3, padding=1)
        self.upconv3 = nn.ConvTranspose2d(128, 64, 3, padding=1)
        
        # Output
        self.out_conv = nn.Conv2d(64, 3, 3, padding=1)


    def forward(self, x, t):
        '''
        Forward pass through U-Net
        '''
        # Time embedding
        t_embed = self.time_embedding(t.long()).unsqueeze(-1).unsqueeze(-1)
        t_embed = t_embed.expand(-1, -1, x.shape[2], x.shape[3])
        
        # Input
        x = torch.cat([x, t_embed], dim=1)

        # Downsampel through the encoder
        x1 = F.relu(self.conv1(x))
        x2 = F.relu(self.conv2(x1))
        x3 = F.relu(self.conv3(x2))
        x4 = F.relu(self.conv4(x3))

        # Upsampel through the decoder
        x = F.relu(self.upconv1(x4))
        x = F.relu(self.upconv2(x))
        x = F.relu(self.upconv3(x))

        # Output
        return torch.tanh(self.out_conv(x))


def get_cosine_schedule(T, device):
    '''
    Cosine noise scheduler
    '''
    # Steps for T
    steps = torch.linspace(0, T, T+1, device=device)

    # Cosine shedule
    f = torch.cos((steps / T + 0.008) / (1 + 0.008) * (math.pi / 2)) ** 2

    # Noise scaling over time
    betas = torch.clip(1 - (f[1:] / f[:-1]), 0.0001, 0.02) 
    return betas


def train_step(model, optimizer, combined_img, undertext_img, T, device):
    '''
    Training process
    '''
    model.train()

    # Get random time step
    t = torch.randint(0, T, (combined_img.size(0),), device=device).long()
    
    # Get noise scaling for T
    betas = get_cosine_schedule(T, device)
    beta_t = betas[t].view(-1, 1, 1, 1)
    alpha_t = torch.sqrt(1.0 - beta_t).view(-1, 1, 1, 1)

    # Noise calculated as everything except the undertext
    noise = combined_img - undertext_img

    # Scale the noise and add it to the clean undertext_img
    noisy_img = undertext_img + noise * alpha_t

    # Predict the noise
    pred_noise = model(noisy_img, t)

    # Calculate loss
    loss = F.l1_loss(pred_noise, noise)

    # Step
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    return loss.item()


def denoise_image1(model, combined_img, T, device):
    '''
    Denoise image by reversing noise process according to noise schedule
    '''
    model.eval() 
    
    # Get noise scaling for 
    betas = get_cosine_schedule(T, device)

    # Initial image is combined_img
    denoised_img = combined_img.clone()
    
    with torch.no_grad():

        # Start from T, max noise
        for t_step in reversed(range(T)): 
            
            # Create tensor for current T
            t = torch.full((combined_img.size(0),), t_step, device=device).float()

            # Predict current noise
            pred_noise = model(denoised_img, t)
            
            # Compute alpha_t for current beta
            beta_t = betas[t_step].view(-1, 1, 1, 1)
            alpha_t = torch.sqrt(1.0 - beta_t).view(-1, 1, 1, 1)

            # Denoise image
            if t_step > 0:
                denoised_img = (denoised_img - torch.sqrt(1.0 - alpha_t**2) * pred_noise) / alpha_t
            else:
                denoised_img = denoised_img - pred_noise
    # Return cleaned image when T=0
    return denoised_img


def denoise_image2(model, combined_img, T, device):
    '''
    Denoise image using one-step heuristic denoising approach
    '''
    model.eval() 

    # Create tensor for current T
    t = torch.full((combined_img.size(0),), T-1, device=device).float()

    # Predict current noise
    pred_noise = model(combined_img, t)
 
    denoised_img = combined_img - pred_noise
    threshold = 0.8  # Set threshold for heuristic denoising sensitivity
    mask = pred_noise.abs().mean(dim=1, keepdim=True) > threshold  # (B, 1, H, W)

    mask = mask.expand_as(denoised_img)

    # Set noisy regions to white (1.0), keep the rest unchanged
    denoised_img = torch.where(mask, torch.ones_like(denoised_img), denoised_img)
    return denoised_img


def plot_progress(combined_img, undertext_img, output_dir, epoch):
    '''
    Create and save plots from the models current performance (during training)
    '''
    model.eval() 

    output_dir = output_dir + "_progress"
    os.makedirs(output_dir, exist_ok=True)

    with torch.no_grad(): 
        fig, axes = plt.subplots(1, 3, figsize=(16, 16))

        # Slice for batch
        combined_img = combined_img[0:1]

        # Denoise combined_img
        denoised_img = denoise_image1(model, combined_img, T, device)

        # Reverse normalization, detach, move to cpu, transpose and squeeze before saving
        combined_img = (0.5 * combined_img.detach().cpu().numpy() + 0.5)
        undertext_img = (0.5 * undertext_img.detach().cpu().numpy() + 0.5)
        output_img = (0.5 * denoised_img.detach().cpu().numpy() + 0.5)
        output_img = np.clip(output_img, 0, 1)

        axes[0].imshow(np.transpose(combined_img.squeeze(), (1, 2, 0)))  
        axes[0].set_title("Generated Undertext")
        axes[1].imshow(np.transpose(undertext_img[0], (1, 2, 0)))  
        axes[1].set_title("GT Undertext")

        axes[2].imshow(np.array(Image.fromarray((np.transpose(output_img.squeeze(), (1, 2, 0)) * 255).astype(np.uint8)).convert("L")), cmap='gray')
        axes[2].set_title("Input Image")
    
    # Save plot
    plt.savefig(f'{output_dir}/{epoch}.png')
    plt.close()  

def generate_and_save_set(output_dir, is_testing=False):
    '''
    Generate cleaned up under-text images from combined set
    '''
    model.eval()
    os.makedirs(output_dir, exist_ok=True)
    print(f"Generating and saving set to {output_dir}", flush=True)

    # Load dataset
    total_batches = 0
    for idx, (combined_img, _, labels, indices) in enumerate(data_loader.load_batch(is_testing=is_testing)):
        total_batches += 1
        combined_img = torch.tensor(combined_img, dtype=torch.float32).permute(0, 3, 1, 2).to(device)

        with torch.no_grad():

            # Denoise images
            denoised_img = denoise_image1(model, combined_img, T, device)
            output_img = (0.5 * denoised_img.detach().cpu().numpy() + 0.5)
            output_img = np.clip(output_img, 0, 1)
            denoised_img_output = (output_img * 255).astype(np.uint8)
            
            # Save images
            for i in range(len(combined_img)):
                img_name = os.path.join(output_dir, f"{indices[i]}-{labels[i]}.png")
                img = denoised_img_output[i]
                img = img.transpose(1, 2, 0) 
                img_pil = Image.fromarray(img, mode="RGB")
                img_gray = img_pil.convert("L")
                img_gray.save(img_name)

    print(f"Processed {total_batches} batches", flush=True)
    
    # Create labels
    create_gt_file(output_dir, "gt.txt")


def create_gt_file(output_dir, gt_filename):
    '''
    Generate .gt file with labels related to the generated under-text images (for AttehtionHTR)
    '''
    gt_path = os.path.join(output_dir, gt_filename)

    with open(gt_path, "w") as gt_file:
        for filename in os.listdir(output_dir):
            if filename.endswith(".png"):
                label = filename.split('-')[1].split(".")[0]
                gt_file.write(f"{filename} {label}\n")
    print(f".gt file created: {gt_path}", flush=True)



if __name__ == "__main__":
    T, num_epochs, lr = 30, 200, 0.001
    scheduler_eta_min = 2e-7
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir_test = '/proj/berzelius-vll/shared/GenHTSR/cDDM1_SaintGall_ep%d_test'%num_epochs
    output_dir_train = '/proj/berzelius-vll/shared/GenHTSR/cDDM1_SaintGall_ep%d_train'%num_epochs
    model_save_dir = '/proj/berzelius-vll/shared/GenHTSR_models/cDDM1_SaintGall'

    # Create model save directory
    os.makedirs(model_save_dir, exist_ok=True)
    os.makedirs(output_dir_test, exist_ok=True)
    os.makedirs(output_dir_train, exist_ok=True)

    print(f"Start training cDDM1 on synthetic_SaintGall, epochs={num_epochs}, T={T}, lr={lr}, scheduler_eta_min={scheduler_eta_min}", flush=True)

    # Initilize model
    model = ConditionalDiffusionUNet(T=T).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=scheduler_eta_min)

    # Load data
    data_loader = DataLoader(dataset_name='synthetic_SaintGall', img_res=(224, 224), batch_size=64)

    # Initialize best loss tracking
    best_loss = float('inf')
    best_epoch = 0

    # Print initial GPU status
    print("=" * 50)
    print("Initial GPU Status:")
    print_gpu_status()
    print("=" * 50)

    # Train model
    start_time = datetime.datetime.now()
    for epoch in range(num_epochs):
        epoch_losses = []
        # Load batch (6514/64 = 101.78125 batches)
        for idx, (combined_img, undertext_img, labels, original_idx) in enumerate(data_loader.load_batch(is_testing=False)):
            combined_img = torch.tensor(combined_img, dtype=torch.float32).permute(0, 3, 1, 2).to(device)
            undertext_img = torch.tensor(undertext_img, dtype=torch.float32).permute(0, 3, 1, 2).to(device)
            
            # Train on batch
            loss = train_step(model, optimizer, combined_img, undertext_img, T, device)
            epoch_losses.append(loss)
            
            # if idx % 25 == 0:
            #     print(f"Epoch {epoch+1} Batch {idx}/{data_loader.n_batches} Loss: {loss:.6f}", flush=True)

        # Calculate average epoch loss
        avg_epoch_loss = sum(epoch_losses) / len(epoch_losses)
        
        # Save best model if current epoch has better loss
        if avg_epoch_loss < best_loss:
            best_loss = avg_epoch_loss
            best_epoch = epoch + 1
            
            # Save best model
            model_save_path = os.path.join(model_save_dir, 'best_model_cDDM1_SaintGall.pth')
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'loss': avg_epoch_loss,
                'T': T,
                'lr': lr
            }, model_save_path)
            print(f"New best model saved at epoch {epoch+1} with loss: {avg_epoch_loss:.6f}", flush=True)

        # Plot progress
        plot_progress(combined_img, undertext_img, output_dir_train, epoch)
        # Learnig rate scheduler takes a step
        scheduler.step()
        print(f"Epoch {epoch+1} Average Loss: {avg_epoch_loss:.6f}, Learning Rate: {scheduler.get_last_lr()[0]} Time: {datetime.datetime.now() - start_time}", flush=True)

        # Print GPU status every 20 epoch
        if epoch % 20 == 0:
            print_gpu_status()

    # Print training summary
    print(f"Training completed! Best model was at epoch {best_epoch} with loss: {best_loss:.6f}", flush=True)
    print(f"Models saved to: {model_save_dir}", flush=True)

    # Generate and save test set and train set using the best model
    model.load_state_dict(torch.load(os.path.join(model_save_dir, 'best_model_cDDM1_SaintGall.pth'))['model_state_dict'])
    generate_and_save_set(output_dir_test, is_testing=True)
    generate_and_save_set(output_dir_train, is_testing=False)

    # Evaluate the text separation performance
    evaluate_text_separation(output_dir_test, "/proj/berzelius-vll/shared/synthetic_SaintGall/test/undertext")