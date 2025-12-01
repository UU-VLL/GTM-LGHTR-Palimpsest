import os
import sys
import gc
import math
import time
import datetime
import subprocess
import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.append("/proj/berzelius-vll/shared")
from Georgian_data_loader import DataLoader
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


def check_torch_gpu():
    print("=" * 50)
    print("PyTorch GPU Configuration:")
    print(f"Torch version: {torch.__version__}", flush=True)
    print(f"CUDA available: {torch.cuda.is_available()}", flush=True)
    if torch.cuda.is_available():
        print(f"CUDA device count: {torch.cuda.device_count()}", flush=True)
        for i in range(torch.cuda.device_count()):
            print(f"  GPU {i}: {torch.cuda.get_device_name(i)}", flush=True)
    print("=" * 50)


class ConvBlockDown(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=4, stride=2, padding=1, use_bn=True):
        super().__init__()
        layers = [
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding, bias=not use_bn),
            nn.LeakyReLU(0.2, inplace=True),
        ]
        if use_bn:
            layers.insert(1, nn.BatchNorm2d(out_channels, momentum=0.8))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class DeconvBlockUp(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=4, dropout_rate=0.0):
        super().__init__()
        self.upsample = nn.Upsample(scale_factor=2, mode='nearest')
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=1, padding='same')
        self.dropout = nn.Dropout2d(dropout_rate) if dropout_rate and dropout_rate > 0 else nn.Identity()
        self.bn = nn.BatchNorm2d(out_channels, momentum=0.8)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x, skip):
        x = self.upsample(x)
        x = self.conv(x)
        x = self.dropout(x)
        x = self.bn(x)
        x = self.relu(x)
        x = torch.cat([x, skip], dim=1)
        return x


class UNetGenerator(nn.Module):
    """
    U-Net generator mirroring Georgian_Pix2pix.py (Keras)
    Channels: input 3, output 3, depth 5 downsamples + bottleneck
    """
    def __init__(self, base_channels=64):
        super().__init__()
        gf = base_channels

        # Encoder
        self.d1 = ConvBlockDown(3, gf, use_bn=False)          # 224 -> 112
        self.d2 = ConvBlockDown(gf, gf * 2)                    # 112 -> 56
        self.d3 = ConvBlockDown(gf * 2, gf * 4)                # 56 -> 28
        self.d4 = ConvBlockDown(gf * 4, gf * 8)                # 28 -> 14
        self.d5 = ConvBlockDown(gf * 8, gf * 8)                # 14 -> 7

        # Decoder (use upsample + conv, then concat skip)
        self.u4 = DeconvBlockUp(gf * 8, gf * 8)
        self.u3 = DeconvBlockUp(gf * 8 + gf * 8, gf * 8)
        self.u2 = DeconvBlockUp(gf * 8 + gf * 4, gf * 4)
        self.u1 = DeconvBlockUp(gf * 4 + gf * 2, gf * 2)
        self.u0 = DeconvBlockUp(gf * 2 + gf, gf)

        self.out_conv = nn.Conv2d(gf + 3, 3, kernel_size=4, stride=1, padding='same')
        self.out_act = nn.Tanh()

    def forward(self, x):
        d0 = x
        d1 = self.d1(d0)
        d2 = self.d2(d1)
        d3 = self.d3(d2)
        d4 = self.d4(d3)
        d5 = self.d5(d4)

        u4 = self.u4(d5, d4)
        u3 = self.u3(u4, d3)
        u2 = self.u2(u3, d2)
        u1 = self.u1(u2, d1)
        u0 = self.u0(u1, d0)

        out = self.out_conv(u0)
        return self.out_act(out)


class PatchDiscriminator(nn.Module):
    """
    PatchGAN discriminator mirroring Georgian_Pix2pix.py (Keras)
    Input: concat(img_A, img_B) along channels
    Output: 1-channel patch validity map
    """
    def __init__(self, base_channels=64):
        super().__init__()
        df = base_channels

        self.l1 = ConvBlockDown(3 * 2, df, use_bn=False)
        self.l2 = ConvBlockDown(df, df * 2)
        self.l3 = ConvBlockDown(df * 2, df * 4)
        self.l4 = ConvBlockDown(df * 4, df * 8)
        self.out = nn.Conv2d(df * 8, 1, kernel_size=4, stride=1, padding='same')

    def forward(self, a, b):
        x = torch.cat([a, b], dim=1)
        x = self.l1(x)
        x = self.l2(x)
        x = self.l3(x)
        x = self.l4(x)
        x = self.out(x)
        return x


class Pix2Pix:
    def __init__(self, learning_rate=0.0001, lambda_l1=10.0, base_channels=64, device=None):
        self.img_rows = 224
        self.img_cols = 224
        self.channels = 3
        self.img_shape = (self.channels, self.img_rows, self.img_cols)
        self.dataset_name = 'synthetic_Georgian'
        self.data_loader = DataLoader(dataset_name=self.dataset_name, img_res=(self.img_rows, self.img_cols))

        self.lambda_l1 = lambda_l1
        self.device = device or (torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu'))

        self.generator = UNetGenerator(base_channels=base_channels).to(self.device)
        self.discriminator = PatchDiscriminator(base_channels=base_channels).to(self.device)

        self.opt_g = torch.optim.Adam(self.generator.parameters(), lr=learning_rate, betas=(0.5, 0.999))
        self.opt_d = torch.optim.Adam(self.discriminator.parameters(), lr=learning_rate, betas=(0.5, 0.999))

        self.adv_criterion = nn.MSELoss()
        self.l1_criterion = nn.L1Loss()

        # Patch size: 224 / 2^4 = 14 -> disc_patch = (14, 14)
        patch = int(self.img_rows / (2 ** 4))
        self.disc_patch = (1, patch, patch)

    def train(self, epochs, batch_size=128, sample_interval=128, progress_dir='pix2pix_Georgian_progress', model_dir='GenHTSR_models/pix2pix_Georgian'):
        start_time = datetime.datetime.now()

        print("=" * 50)
        print("Start training - Initial GPU Status:")
        print_gpu_status()
        print("=" * 50)

        self.scheduler_g = torch.optim.lr_scheduler.CosineAnnealingLR(self.opt_g, T_max=epochs, eta_min=1e-7) # learning rate scheduler for generator
        self.scheduler_d = torch.optim.lr_scheduler.CosineAnnealingLR(self.opt_d, T_max=epochs, eta_min=1e-7) # learning rate scheduler for discriminator

        best_loss = float('inf')
        os.makedirs(progress_dir, exist_ok=True)
        os.makedirs(model_dir, exist_ok=True)

        for epoch in range(epochs):
            epoch_g_losses = []
            epoch_d_losses = []

            # Sampling preview
            self.sample_images(epoch, progress_dir)

            for batch_i, (combined_img, undertext_img, indices) in enumerate(self.data_loader.load_batch()):
                if combined_img.size == 0:
                    continue

                # To tensor NCHW in [-1,1]
                a = torch.tensor(combined_img, dtype=torch.float32).permute(0, 3, 1, 2).to(self.device)
                b = torch.tensor(undertext_img, dtype=torch.float32).permute(0, 3, 1, 2).to(self.device)

                valid = torch.ones((a.size(0),) + self.disc_patch, dtype=torch.float32, device=self.device)
                fake = torch.zeros((a.size(0),) + self.disc_patch, dtype=torch.float32, device=self.device)

                # ---------------------
                #  Train Discriminator
                # ---------------------
                with torch.no_grad():
                    fake_b = self.generator(a)

                self.opt_d.zero_grad(set_to_none=True)
                pred_real = self.discriminator(a, b)
                pred_fake = self.discriminator(a, fake_b)
                d_loss_real = self.adv_criterion(pred_real, valid)
                d_loss_fake = self.adv_criterion(pred_fake, fake)
                d_loss = (d_loss_real + d_loss_fake) * 0.5
                d_loss.backward()
                self.opt_d.step()

                # ---------------
                #  Train Generator
                # ---------------
                self.opt_g.zero_grad(set_to_none=True)
                gen_b = self.generator(a)
                pred = self.discriminator(a, gen_b)
                g_adv = self.adv_criterion(pred, valid)
                g_l1 = self.l1_criterion(gen_b, b)
                g_loss = g_adv + self.lambda_l1 * g_l1
                g_loss.backward()
                self.opt_g.step()

                epoch_g_losses.append(g_loss.detach().item())
                epoch_d_losses.append(d_loss.detach().item())

                elapsed_time = datetime.datetime.now() - start_time
                if batch_i % 160 == 0:
                    print(f"[Epoch {epoch}/{epochs}] [Batch {batch_i}/{self.data_loader.n_batches}] [D loss: {d_loss.item():.6f}] [G loss: {g_loss.item():.6f}] [G,D lr: {self.scheduler_d.get_last_lr()[0]}] time: {elapsed_time}")

                del a, b, gen_b, pred, pred_real, pred_fake, valid, fake
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            # End of epoch
            self.scheduler_g.step()
            self.scheduler_d.step()
            avg_epoch_g_loss = sum(epoch_g_losses) / max(1, len(epoch_g_losses))
            avg_epoch_d_loss = sum(epoch_d_losses) / max(1, len(epoch_d_losses))
            avg_epoch_loss = (avg_epoch_g_loss + avg_epoch_d_loss) / 2
            print(f"[Epoch {epoch}], Average G/D loss: {avg_epoch_loss:.6f}", flush=True)
            if avg_epoch_loss < best_loss:
                best_loss = avg_epoch_loss
                self.save_models(model_dir)
                print(f"New best model saved at epoch {epoch+1} with loss: {avg_epoch_loss:.6f}", flush=True)

            if epoch % 10 == 0:
                print_gpu_status()
                gc.collect()

        print("=" * 50)
        print("Training completed - Final GPU Status:")
        print_gpu_status()
        print("=" * 50)

    def sample_images(self, epoch, progress_dir):
        os.makedirs(progress_dir, exist_ok=True)
        try:
            batch_data = next(self.data_loader.load_batch())
        except StopIteration:
            return

        combined_img, undertext_img, indices = batch_data
        a = torch.tensor(combined_img, dtype=torch.float32).permute(0, 3, 1, 2).to(self.device)
        with torch.no_grad():
            fake_b = self.generator(a).detach().cpu().numpy()
        a_np = combined_img
        b_np = undertext_img

        fake_b = 0.5 * fake_b + 0.5
        fake_b = np.clip(fake_b, 0, 1)
        # NCHW -> NHWC
        fake_b = np.transpose(fake_b, (0, 2, 3, 1))

        r, c = 3, 3
        imgs = np.concatenate([b_np[:3], fake_b[:3], a_np[:3]])
        imgs = np.clip(imgs, 0, 1)
        try:
            import matplotlib.pyplot as plt
            titles = ['Ground Truth'] * 3 + ['Generated'] * 3 + ['Input'] * 3
            fig, axs = plt.subplots(r, c)
            cnt = 0
            for i in range(r):
                for j in range(c):
                    if i == 1:
                        # gray_img = Image.fromarray((imgs[cnt] * 255).astype(np.uint8)).convert("L")
                        # axs[i, j].imshow(gray_img, cmap="gray")
                        img = Image.fromarray((imgs[cnt] * 255).astype(np.uint8), mode="RGB")
                        axs[i, j].imshow(img)
                    else:
                        axs[i, j].imshow(imgs[cnt])
                    axs[i, j].set_title(titles[cnt])
                    axs[i, j].axis('off')
                    cnt += 1
            fig.savefig(f"{progress_dir}/{epoch}.png")
            plt.close()
        except Exception:
            pass

    def save_models(self, model_dir):
        os.makedirs(model_dir, exist_ok=True)
        gen_path = os.path.join(model_dir, 'best_model_generator.pth')
        dis_path = os.path.join(model_dir, 'best_model_discriminator.pth')
        torch.save(self.generator.state_dict(), gen_path)
        torch.save(self.discriminator.state_dict(), dis_path)
        print(f"Generator saved to {gen_path}")
        print(f"Discriminator saved to {dis_path}")

    def load_models(self, model_dir):
        gen_path = os.path.join(model_dir, 'best_model_generator.pth')
        dis_path = os.path.join(model_dir, 'best_model_discriminator.pth')

        ok = True
        if os.path.exists(gen_path):
            self.generator.load_state_dict(torch.load(gen_path, map_location=self.device))
            print(f"Generator loaded from {gen_path}")
        else:
            print(f"Generator model not found at {gen_path}")
            ok = False

        if os.path.exists(dis_path):
            self.discriminator.load_state_dict(torch.load(dis_path, map_location=self.device))
            print(f"Discriminator loaded from {dis_path}")
        else:
            print(f"Discriminator model not found at {dis_path}")
            ok = False

        return ok

    def generate_and_save_set(self, output_dir, is_testing=False):
        os.makedirs(output_dir, exist_ok=True)
        print(f"Generating and saving set to {output_dir}", flush=True)

        total_batches = 0
        with torch.no_grad():
            for idx, (combined_img, _, indices) in enumerate(self.data_loader.load_batch(is_testing=is_testing)):
                total_batches += 1
                a = torch.tensor(combined_img, dtype=torch.float32).permute(0, 3, 1, 2).to(self.device)
                fake_b = self.generator(a)
                fake_b = (0.5 * fake_b + 0.5).clamp(0, 1)
                fake_b = fake_b.detach().cpu().numpy()
                fake_b = np.transpose(fake_b, (0, 2, 3, 1))  # NHWC

                for i in range(fake_b.shape[0]):
                    img_name = os.path.join(output_dir, f"{indices[i]}.png")
                    img = (fake_b[i] * 255).astype(np.uint8)
                    # img_gray = Image.fromarray(img).convert('L')
                    # img_gray.save(img_name)
                    Image.fromarray(img, mode="RGB").save(img_name)

        print(f"Processed {total_batches} batches", flush=True)


def create_gt_file(output_dir, gt_filename):
    gt_path = os.path.join(output_dir, gt_filename)
    with open(gt_path, "w") as gt_file:
        for filename in os.listdir(output_dir):
            if filename.endswith(".png"):
                # Georgian images have no labels in the filename
                label = filename.split(".")[0]
                gt_file.write(f"{filename} {label}\n")
    print(f".gt file created: {gt_path}", flush=True)


if __name__ == '__main__':
    check_torch_gpu()

    epochs = 200
    learning_rate = 0.0002
    batch_size = 128
    model_dir = '/proj/berzelius-vll/shared/GenHTSR_models/pix2pix_Georgian'
    output_dir_test = '/proj/berzelius-vll/shared/GenHTSR/pix2pix_Georgian_ep%d_test' % epochs
    output_dir_train = '/proj/berzelius-vll/shared/GenHTSR/pix2pix_Georgian_ep%d_train' % epochs
    progress_dir = '/proj/berzelius-vll/shared/GenHTSR/pix2pix_Georgian_ep%d_train_progress' % epochs

    gan = Pix2Pix(learning_rate=learning_rate)
    print(f"Training Pix2pix (PyTorch), on synthetic_Georgian, epochs={epochs}, learning_rate={learning_rate}, batch_size={batch_size}", flush=True)
    gan.train(epochs, batch_size, sample_interval=batch_size, progress_dir=progress_dir, model_dir=model_dir)

    # Generate using best model
    gan.load_models(model_dir)
    gan.generate_and_save_set(output_dir_test, is_testing=True)
    gan.generate_and_save_set(output_dir_train, is_testing=False)
    create_gt_file(output_dir_test, "gt.txt")
    create_gt_file(output_dir_train, "gt.txt")

    # Evaluate the text separation performance
    evaluate_text_separation(output_dir_test, "/proj/berzelius-vll/shared/synthetic_Georgian/test/undertext")