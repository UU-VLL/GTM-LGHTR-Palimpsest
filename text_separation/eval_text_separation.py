import os
import torch
import numpy as np
import torchvision.models as models
import torchvision.transforms as transforms
import argparse

from PIL import Image
from sklearn.metrics import mean_squared_error
from skimage.metrics import structural_similarity as ssim
from scipy.linalg import sqrtm


def calculate_ssim(image1, image2):
    # Convert to grayscale and compute SSIM
    image1_array = np.array(image1.convert("L"))  
    image2_array = np.array(image2.convert("L"))
        
    ssim_value = ssim(image1_array, image2_array)
    return ssim_value

def calculate_psnr(image1, image2):
    # Convert images to RGB if they are grayscale
    if image1.mode != 'RGB':
        image1 = image1.convert("RGB")
    if image2.mode != 'RGB':
        image2 = image2.convert("RGB")
        
    image1_array = np.array(image1)
    image2_array = np.array(image2)

    # Calculate Mean Squared Error (MSE)
    mse = mean_squared_error(image1_array.flatten(), image2_array.flatten())
    if mse == 0:
        return 100  # perfect match, no error
    max_pixel = 255.0
    psnr_value = 10 * np.log10(max_pixel**2 / mse)
    return psnr_value


def calculate_fid(pred_images, target_images, device):
    """
    Calculate Fréchet Inception Distance (FID) between predicted and target images.
    
    Note: This function fixes the FID formula - the mean difference should be squared L2 norm,
    not L2 norm, to match the standard FID definition.
    """
    inception_model = models.inception_v3(pretrained=True).to(device)
    inception_model.eval()

    # Transform to tensor for Inception V3
    preprocess = transforms.Compose([
        transforms.Resize(299), # Inception V3 uses size 299
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),])

    def get_inception_features(images):
        features = []
        with torch.no_grad():
            for img in images:
                img_tensor = preprocess(img.convert("RGB")).unsqueeze(0).to(device)
                feature = inception_model(img_tensor)
                features.append(feature.squeeze().cpu().numpy())
        return np.array(features)

    pred_features = get_inception_features([img[1] for img in pred_images])
    target_features = get_inception_features([img[1] for img in target_images])

    # Calculate the mean and covariance of the feature vectors
    pred_mean = np.mean(pred_features, axis=0)
    target_mean = np.mean(target_features, axis=0)
    pred_cov = np.cov(pred_features, rowvar=False)
    target_cov = np.cov(target_features, rowvar=False)

    # Calculate FID - fixed formula: mean difference should be squared L2 norm
    mean_diff_squared = np.sum((pred_mean - target_mean) ** 2)
    
    # Calculate matrix square root of (pred_cov * target_cov)
    # Handle potential numerical issues with sqrtm
    try:
        cov_sqrt = sqrtm(np.dot(pred_cov, target_cov))
        # Ensure the result is real (handle small imaginary parts from numerical errors)
        if np.iscomplexobj(cov_sqrt):
            cov_sqrt = cov_sqrt.real
    except:
        # Fallback if sqrtm fails
        cov_sqrt = np.zeros_like(pred_cov)
    
    fid = mean_diff_squared + np.trace(pred_cov + target_cov - 2 * cov_sqrt)
    return fid

def load_images_from_folder(folder_path):
    images = []
    for filename in os.listdir(folder_path):
        if filename.endswith(".png"):
            img_path = os.path.join(folder_path, filename)
            with Image.open(img_path) as img:
                images.append((img_path, img.copy()))
    return images

def group_patches_by_image(images):
    """
    Group patch images by their base image name, for Georgian dataset.
    Handles both prediction patches (Image_XXXX_c_patch_N.png) and target patches (Image_XXXX_a_patch_N.png).
    Extracts base name as Image_XXXX (without _c or _a suffix).
    
    Returns: dict mapping base_image_name -> list of (path, image) tuples
    """
    grouped = {}
    for img_path, img in images:
        filename = os.path.basename(img_path)
        # Extract base image name (e.g., "Image_0900" from "Image_0900_c_patch_0.png" or "Image_0900_a_patch_0.png")
        if "_c_patch_" in filename:
            base_name = filename.rsplit("_c_patch_", 1)[0]
        elif "_a_patch_" in filename:
            base_name = filename.rsplit("_a_patch_", 1)[0]
        elif "_patch_" in filename:
            # Fallback: try to extract before _patch_ and remove any trailing _c or _a
            base_name = filename.rsplit("_patch_", 1)[0]
            # Remove trailing _c or _a if present
            if base_name.endswith("_c") or base_name.endswith("_a"):
                base_name = base_name[:-2]
        else:
            # If not a patch, use filename without extension as base name
            base_name = os.path.splitext(filename)[0]
        
        if base_name not in grouped:
            grouped[base_name] = []
        grouped[base_name].append((img_path, img))
    
    # Sort patches within each group by patch number
    for base_name in grouped:
        grouped[base_name].sort(key=lambda x: os.path.basename(x[0]))
    
    return grouped

def reconstruct_full_image_from_patches(patches, patch_size=(224, 224), original_patch_size=(350, 350), num_cols=6, num_rows=8):
    """
    Reconstruct a full image from patches.
    
    Based on generate_georgian_patches.py extraction pattern:
    - Patches are extracted with: for y in range(0, H, 350): for x in range(0, W, 350)
    - This creates a grid in row-major order (left-to-right, top-to-bottom)
    - Patches are numbered sequentially: 0, 1, 2, ... where patch_num = row * num_cols + col
    - For Georgian dataset: 6 cols x 8 rows (determined via visual inspection)
    
    Args:
        patches: List of (path, PIL.Image) tuples for patches from the same image
        patch_size: Current size of patches (224x224 after resizing)
        original_patch_size: Original patch size before resizing (350x350)
        num_cols: Number of columns in the grid (default: 6 for Georgian dataset)
        num_rows: Number of rows in the grid (default: 8 for Georgian dataset)
    
    Returns:
        Reconstructed PIL.Image
    """
    if not patches:
        return None
    
    # Extract patch numbers from filenames
    patch_data = []
    for path, img in patches:
        filename = os.path.basename(path)
        if "_patch_" in filename:
            patch_num = int(filename.rsplit("_patch_", 1)[1].split(".")[0])
            patch_data.append((patch_num, img))
        else:
            patch_data.append((0, img))
    
    # Sort by patch number
    patch_data.sort(key=lambda x: x[0])
    
    # Calculate full image size based on grid
    full_width = num_cols * original_patch_size[0]
    full_height = num_rows * original_patch_size[1]
    
    # Create full image canvas (white background)
    full_image = Image.new('RGB', (full_width, full_height), color='white')
    
    # Place patches back in their grid positions
    for patch_num, patch_img in patch_data:
        row = patch_num // num_cols
        col = patch_num % num_cols
        
        # Resize patch back to original patch size (350x350)
        resized_patch = patch_img.resize(original_patch_size, Image.Resampling.LANCZOS)
        
        # Calculate position
        x = col * original_patch_size[0]
        y = row * original_patch_size[1]
        
        # Paste patch onto full image
        full_image.paste(resized_patch, (x, y))
    
    # Crop to actual content (remove excess white space at bottom/right)
    # This handles cases where the last row or column is incomplete
    bbox = full_image.getbbox()
    if bbox:
        # Add a small margin
        margin = 10
        bbox = (max(0, bbox[0] - margin), 
                max(0, bbox[1] - margin),
                min(full_width, bbox[2] + margin),
                min(full_height, bbox[3] + margin))
        full_image = full_image.crop(bbox)
    
    return full_image

def calculate_fid_full_images(pred_images, target_images, device, patch_size=(224, 224), original_patch_size=(350, 350), num_cols=6, num_rows=8):
    """
    Calculate FID on full images reconstructed from patches.
    This allows fair comparison with related works that report FID on full images.
    
    Args:
        pred_images: List of (path, PIL.Image) tuples for predicted patches
        target_images: List of (path, PIL.Image) tuples for target patches
        device: torch device
        patch_size: Current size of patches (224x224)
        original_patch_size: Original patch size before resizing (350x350)
        num_cols: Number of columns for grid (default: 6 for Georgian dataset)
        num_rows: Number of rows for grid (default: 8 for Georgian dataset)
    
    Returns:
        FID score calculated on full images
    """
    # Group patches by base image name
    pred_grouped = group_patches_by_image(pred_images)
    target_grouped = group_patches_by_image(target_images)
    
    # Debug: print found base names
    pred_bases = set(pred_grouped.keys())
    target_bases = set(target_grouped.keys())
    print(f"Found {len(pred_bases)} base images in predictions: {sorted(list(pred_bases))[:5]}{'...' if len(pred_bases) > 5 else ''}")
    print(f"Found {len(target_bases)} base images in targets: {sorted(list(target_bases))[:5]}{'...' if len(target_bases) > 5 else ''}")
    
    # Get common base image names
    common_bases = pred_bases & target_bases
    
    if not common_bases:
        print("Warning: No common base images found between predictions and targets.")
        print(f"Prediction base names (first 10): {sorted(list(pred_bases))[:10]}")
        print(f"Target base names (first 10): {sorted(list(target_bases))[:10]}")
        return None
    
    # Reconstruct full images
    pred_full_images = []
    target_full_images = []
    
    for base_name in sorted(common_bases):
        pred_patches = pred_grouped[base_name]
        target_patches = target_grouped[base_name]
        
        pred_full = reconstruct_full_image_from_patches(pred_patches, patch_size, original_patch_size, num_cols, num_rows)
        target_full = reconstruct_full_image_from_patches(target_patches, patch_size, original_patch_size, num_cols, num_rows)
        
        if pred_full is not None and target_full is not None:
            pred_full_images.append((f"{base_name}_full", pred_full))
            target_full_images.append((f"{base_name}_full", target_full))
    
    if not pred_full_images:
        print("Warning: Could not reconstruct any full images.")
        return None
    
    print(f"Reconstructed {len(pred_full_images)} full images from patches.")
    
    # Calculate FID on full images
    return calculate_fid(pred_full_images, target_full_images, device)

#def main(args):
def evaluate_text_separation(prediction_path, target_path, calculate_full_image_fid=None, num_cols=6, num_rows=8):

    print(f"Evaluating text separation for {prediction_path.split('/')[-1]}...")

    pred_images = load_images_from_folder(prediction_path)
    target_images = load_images_from_folder(target_path)
    pred_images.sort(key=lambda x: os.path.basename(x[0]))
    target_images.sort(key=lambda x: os.path.basename(x[0]))
    ssims = []
    psnrs = []

    for pred_img, target_img in zip(pred_images, target_images):
        ssim_value = calculate_ssim(pred_img[1], target_img[1])
        psnr_value = calculate_psnr(pred_img[1], target_img[1])
        ssims.append(ssim_value)
        psnrs.append(psnr_value)

    average_ssim = np.nanmean(ssims)
    average_psnr = np.nanmean(psnrs)

    print(f"Average SSIM: {average_ssim}")
    print(f"Average PSNR: {average_psnr}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Calculate FID on patches (current method)
    fid_patches = calculate_fid(pred_images, target_images, device)
    print(f"FID (on patches): {fid_patches}")
    
    # Determine if we should calculate full-image FID
    # Auto-detect if calculate_full_image_fid is None (default)
    if calculate_full_image_fid is None:
        # Auto-detect: check if path contains "georgian" (case-insensitive)
        path_lower = (prediction_path + " " + target_path).lower()
        calculate_full_image_fid = "georgian" in path_lower
    
    # Calculate FID on full images (for fair comparison with related works)
    # Only if enabled and if images are patches
    if calculate_full_image_fid:
        sample_filename = os.path.basename(pred_images[0][0]) if pred_images else ""
        if "_patch_" in sample_filename:
            print(f"\nCalculating FID on full images (reconstructed from patches)...")
            print(f"Using grid: {num_cols} cols x {num_rows} rows (Georgian dataset)")
            fid_full = calculate_fid_full_images(pred_images, target_images, device, 
                                                patch_size=(224, 224), 
                                                original_patch_size=(350, 350),
                                                num_cols=num_cols,
                                                num_rows=num_rows)
            if fid_full is not None:
                print(f"FID (on full images): {fid_full}")
                # Note: FID on full images is to be compared with related works Jampour2025.
            else:
                print("Could not calculate FID on full images.")
        else:
            print("\nImages appear to be full images, not patches. Skipping full-image FID calculation.")

if __name__ == "__main__":
    # Add parser arguments
    parser = argparse.ArgumentParser(description="Evaluate text separation performance")
    parser.add_argument("--prediction_path", type=str, required=True, help="Path to the generated under-text images (prediction) folder")
    parser.add_argument("--target_path", type=str, required=True, help="Path to the ground truth under-text images (target) folder")
    parser.add_argument("--calculate_full_image_fid", type=lambda x: (str(x).lower() == 'true'), default=None, 
                        help="Whether to calculate FID on full images reconstructed from patches. "
                             "If not specified, auto-detects based on path containing 'georgian'. "
                             "Use 'true' to enable, 'false' to disable.")
    parser.add_argument("--num_cols", type=int, default=6,
                        help="Number of columns for patch grid reconstruction (default: 6 for Georgian dataset)")
    parser.add_argument("--num_rows", type=int, default=8,
                        help="Number of rows for patch grid reconstruction (default: 8 for Georgian dataset)")
    args = parser.parse_args()
    
    evaluate_text_separation(args.prediction_path, args.target_path, args.calculate_full_image_fid)