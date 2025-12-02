# Generate predictions for train and test datasets from loaded models
# Saves predicted images to folders organized by model and dataset split

import argparse
import os
import torch
import numpy as np
from PIL import Image
import json

import sys
sys.path.append("./train_scripts/")

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_name", type=str, required=True, choices=["MNIST", "Georgian", "SaintGall"])
    parser.add_argument("--model_names", type=str, required=True, help="Comma-separated list: cDDM1,cDDM2,pix2pix")
    parser.add_argument("--model_paths", type=str, required=True, help="JSON string mapping model names to paths, e.g., '{\"cDDM1\":\"/path/to/model.pth\",\"cDDM2\":\"/path/to/model.pth\"}'")
    parser.add_argument("--output_dir", type=str, required=True, help="Base output directory for predictions")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--num_samples", type=int, default=None, help="Number of samples to process (None for all)")
    return parser.parse_args()


def prepare_image_tensor(img, device):
    """Convert numpy array to torch tensor with shape (B, C, H, W)"""
    if isinstance(img, np.ndarray):
        img = torch.tensor(img, dtype=torch.float32)
    
    # Handle different input shapes
    if len(img.shape) == 2:
        # (H, W) -> (1, 1, H, W)
        img = img.unsqueeze(0).unsqueeze(0)
    elif len(img.shape) == 3:
        # Could be (H, W, C) or (C, H, W)
        if img.shape[2] in [1, 3]:  # (H, W, C)
            img = img.permute(2, 0, 1).unsqueeze(0)  # -> (1, C, H, W)
        else:  # (C, H, W)
            img = img.unsqueeze(0)  # -> (1, C, H, W)
    elif len(img.shape) == 4:
        # Could be (B, H, W, C) or (B, C, H, W)
        if img.shape[3] in [1, 3]:  # (B, H, W, C)
            img = img.permute(0, 3, 1, 2)  # -> (B, C, H, W)
        # else already (B, C, H, W)
    
    return img.to(device)


def generate_prediction_cDDM1(model, combined_img, device, dataset_name):
    """Generate prediction using cDDM1 model"""
    if dataset_name == "MNIST":
        from MNIST_cDDM1 import denoise_image1
        # Get T from model's time_embedding size
        T = model.time_embedding.num_embeddings
    elif dataset_name == "Georgian":
        from Georgian_cDDM1 import denoise_image1
        # Get T from model's time_embedding size
        T = model.time_embedding.num_embeddings
    elif dataset_name == "SaintGall":
        from SaintGall_cDDM1 import denoise_image1
        # Get T from model's time_embedding size
        T = model.time_embedding.num_embeddings
    
    combined_img = prepare_image_tensor(combined_img, device)
    return denoise_image1(model, combined_img, T, device)


def generate_prediction_cDDM2(model, combined_img, device, dataset_name):
    """Generate prediction using cDDM2 model"""
    if dataset_name == "MNIST":
        from MNIST_cDDM2 import denoise_image2
        # Get T from model's time_embedding size
        T = model.time_embedding.num_embeddings
    elif dataset_name == "Georgian":
        from Georgian_cDDM2 import denoise_image2
        # Get T from model's time_embedding size
        T = model.time_embedding.num_embeddings
    elif dataset_name == "SaintGall":
        from SaintGall_cDDM2 import denoise_image2
        # Get T from model's time_embedding size
        T = model.time_embedding.num_embeddings
    
    combined_img = prepare_image_tensor(combined_img, device)
    return denoise_image2(model, combined_img, T, device)


# def generate_prediction_FlowMatching(model, combined_img, device, dataset_name):
#     """Generate prediction using FlowMatching model"""
#     # Import the generate_image function from the appropriate module
#     if dataset_name == "MNIST":
#         from MNIST_FlowMatching import generate_image
#         # Get num_steps from model's num_steps
#         num_steps = model.num_steps
#     elif dataset_name == "Georgian":
#         from Georgian_FlowMatching import generate_image
#         # Get num_steps from model's num_steps
#         num_steps = model.num_steps
#     elif dataset_name == "SaintGall":
#         from SaintGall_FlowMatching import generate_image
#         # Get num_steps from model's num_steps
#         num_steps = model.num_steps
    
#     combined_img = prepare_image_tensor(combined_img, device)
#     return generate_image(model, combined_img, device, num_steps=num_steps, method='rk4')


def generate_prediction_pix2pix(model, combined_img, device, dataset_name):
    """Generate prediction using pix2pix model"""
    # Check if it's PyTorch version
    if hasattr(model, 'generator') and hasattr(model.generator, 'forward'):
        # PyTorch version
        combined_img = prepare_image_tensor(combined_img, device)
        model.generator.eval()
        with torch.no_grad():
            fake = model.generator(combined_img)
        return fake
    else:
        raise ValueError("Unknown pix2pix model type")


def load_model(model_name, model_path, dataset_name, device):
    """Load a model from the given path"""
    if model_name == "cDDM1":
        checkpoint = torch.load(model_path, map_location=device)
        # Get T value from checkpoint if available, otherwise use defaults
        if 'T' in checkpoint:
            T_value = checkpoint['T']
        else:
            print(f"T value not found in checkpoint, using default T=30", flush=True)
            # Default T values if not in checkpoint
            if dataset_name == "MNIST":
                T_value = 30
            elif dataset_name == "Georgian":
                T_value = 30
            elif dataset_name == "SaintGall":
                T_value = 30
        
        # Create model with correct T value
        if dataset_name == "MNIST":
            from MNIST_cDDM1 import ConditionalDiffusionUNet
            model = ConditionalDiffusionUNet(T=T_value)
        elif dataset_name == "Georgian":
            from Georgian_cDDM1 import ConditionalDiffusionUNet
            model = ConditionalDiffusionUNet(T=T_value)
        elif dataset_name == "SaintGall":
            from SaintGall_cDDM1 import ConditionalDiffusionUNet
            model = ConditionalDiffusionUNet(T=T_value)
        
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
            print(f"cDDM1 model loaded from {model_path} (T={T_value})", flush=True)
        else:
            print(f"Failed to load cDDM1 model from {model_path}", flush=True)
            return None
        model = model.to(device)
        model.eval()
        return model
        
    elif model_name == "cDDM2":
        checkpoint = torch.load(model_path, map_location=device)
        # Get T value from checkpoint if available, otherwise use defaults
        if 'T' in checkpoint:
            T_value = checkpoint['T']
        else:
            print(f"T value not found in checkpoint, using default T=30", flush=True)
            # Default T values if not in checkpoint
            if dataset_name == "MNIST":
                T_value = 30
            elif dataset_name == "Georgian":
                T_value = 30
            elif dataset_name == "SaintGall":
                T_value = 30
        
        # Create model with correct T value
        if dataset_name == "MNIST":
            from MNIST_cDDM2 import ConditionalDiffusionUNet
            model = ConditionalDiffusionUNet(T=T_value)
        elif dataset_name == "Georgian":
            from Georgian_cDDM2 import ConditionalDiffusionUNet
            model = ConditionalDiffusionUNet(T=T_value)
        elif dataset_name == "SaintGall":
            from SaintGall_cDDM2 import ConditionalDiffusionUNet
            model = ConditionalDiffusionUNet(T=T_value)
        
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
            print(f"cDDM2 model loaded from {model_path} (T={T_value})", flush=True)
        else:
            print(f"Failed to load cDDM2 model from {model_path}", flush=True)
            return None
        model = model.to(device)
        model.eval()
        return model
        
    elif model_name == "FlowMatching":
        if dataset_name == "MNIST":
            from MNIST_FlowMatching import ConditionalFlowMatchingUNet
            model = ConditionalFlowMatchingUNet()
        elif dataset_name == "Georgian":
            from Georgian_FlowMatching import ConditionalFlowMatchingUNet
            model = ConditionalFlowMatchingUNet()
        elif dataset_name == "SaintGall":
            from SaintGall_FlowMatching import ConditionalFlowMatchingUNet
            model = ConditionalFlowMatchingUNet()
        
        checkpoint = torch.load(model_path, map_location=device)
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
            print(f"FlowMatching model loaded from {model_path}", flush=True)
        else:
            print(f"Failed to load FlowMatching model from {model_path}", flush=True)
            return None
        model = model.to(device)
        model.eval()
        return model
        
    elif model_name == "pix2pix":
        # Import only the generator class to avoid DataLoader initialization in Pix2Pix.__init__
        if dataset_name == "MNIST":
            from MNIST_pix2pix_pytorch import UNetGeneratorMNIST
            generator = UNetGeneratorMNIST(base_channels=64)
        elif dataset_name == "Georgian":
            from Georgian_pix2pix_pytorch import UNetGenerator
            generator = UNetGenerator(base_channels=64)
        elif dataset_name == "SaintGall":
            from SaintGall_pix2pix_pytorch import UNetGenerator
            generator = UNetGenerator(base_channels=64)
        
        # Load generator weights
        gen_path = os.path.join(model_path, 'best_model_generator.pth')
        if os.path.exists(gen_path):
            generator.load_state_dict(torch.load(gen_path, map_location=device))
            print(f"Pix2pix Generator loaded from {gen_path}", flush=True)
        else:
            print(f"Failed to load Pix2pix Generator from {model_path}", flush=True)
            return None
        
        generator = generator.to(device)
        generator.eval()
        
        # Return a simple wrapper object with .generator attribute for compatibility
        class GeneratorWrapper:
            def __init__(self, gen):
                self.generator = gen
        return GeneratorWrapper(generator)
    
    else:
        raise ValueError(f"Unknown model name: {model_name}")


def save_prediction_image(pred_img, output_path, dataset_name):
    """
    Save a prediction image to file.
    Matches the format used in generate_and_save_set functions in training scripts.
    """
    # Convert to numpy if tensor
    if isinstance(pred_img, torch.Tensor):
        pred_img = pred_img.detach().cpu().numpy()
    
    # Handle batch dimension
    if len(pred_img.shape) == 4:
        pred_img = pred_img[0]  # Take first batch item
    
    # Denormalize from [-1, 1] to [0, 1]
    pred_img = (0.5 * pred_img + 0.5)
    pred_img = np.clip(pred_img, 0, 1)
    
    # Convert to uint8
    pred_img = (pred_img * 255).astype(np.uint8)
    
    # Handle channel dimension
    if len(pred_img.shape) == 3:
        if pred_img.shape[0] in [1, 3]:  # (C, H, W)
            pred_img = np.transpose(pred_img, (1, 2, 0))  # -> (H, W, C)
    
    # Convert to PIL Image and save
    if dataset_name == "Georgian":
        # Georgian: save as RGB color image
        if len(pred_img.shape) == 2:  # (H, W) -> (H, W, 3)
            pred_img = np.stack([pred_img] * 3, axis=-1)
        elif pred_img.shape[2] == 1:  # (H, W, 1) -> (H, W, 3)
            pred_img = np.repeat(pred_img, 3, axis=2)
        img_pil = Image.fromarray(pred_img, mode="RGB")
        img_pil.save(output_path)
    else:
        # MNIST and SaintGall: save as grayscale
        if len(pred_img.shape) == 3:
            if pred_img.shape[2] == 3:  # (H, W, 3) -> convert to grayscale
                img_pil = Image.fromarray(pred_img)
                img_pil = img_pil.convert("L")
            elif pred_img.shape[2] == 1:  # (H, W, 1) -> squeeze
                img_pil = Image.fromarray(pred_img.squeeze(-1), mode="L")
            else:  # Already grayscale
                img_pil = Image.fromarray(pred_img, mode="L")
        else:  # (H, W)
            img_pil = Image.fromarray(pred_img, mode="L")
        img_pil.save(output_path)


def process_dataset(data, models, model_names_list, dataset_name, output_base_dir, split_name, device, num_samples=None):
    """
    Process a dataset (train or test) and save predictions for each model.
    
    Args:
        data: List of data items from DataLoader
        models: Dictionary mapping model names to loaded models
        model_names_list: List of model names to process
        dataset_name: Name of the dataset
        output_base_dir: Base output directory
        split_name: "train" or "test"
        device: Device to run on
        num_samples: Number of samples to process (None for all)
    """
    num_samples = num_samples if num_samples else len(data)
    
    # Create output directories for each model
    model_dirs = {}
    for model_name in model_names_list:
        model_dir = os.path.join(output_base_dir, model_name, split_name)
        os.makedirs(model_dir, exist_ok=True)
        model_dirs[model_name] = model_dir
    
    # Process each image
    for idx, data_item in enumerate(data[:num_samples]):
        # Extract data based on dataset
        if dataset_name == "Georgian":
            combined_img, undertext_img, filename = data_item
            # filename is already the original image name (e.g., "Image_xxxx_c_patch_x.png")
            # Remove extension if present for consistency
            original_image_name = filename.rsplit('.', 1)[0] if '.' in filename else filename
        elif dataset_name == "SaintGall":
            combined_img, undertext_img, label, original_idx = data_item
            # Reconstruct original filename: "original_idx-label.png"
            original_image_name = f"{original_idx}-{label}"
        elif dataset_name == "MNIST":
            combined_img, undertext_img, label, original_idx = data_item
            # Reconstruct original filename: "original_idx_label{label}.png"
            original_image_name = f"{original_idx}_label{label}"
        else:
            raise ValueError(f"Dataset {dataset_name} not found")
        
        print(f"Processing {split_name} image {idx+1}/{num_samples} (filename: {original_image_name})", flush=True)
        
        # Generate predictions from all models
        for model_name in model_names_list:
            model = models[model_name]
            try:
                # Generate prediction
                if model_name == "cDDM1":
                    pred = generate_prediction_cDDM1(model, combined_img, device, dataset_name)
                elif model_name == "cDDM2":
                    pred = generate_prediction_cDDM2(model, combined_img, device, dataset_name)
                elif model_name == "FlowMatching":
                    pred = generate_prediction_FlowMatching(model, combined_img, device, dataset_name)
                elif model_name == "pix2pix":
                    pred = generate_prediction_pix2pix(model, combined_img, device, dataset_name)
                else:
                    raise ValueError(f"Unknown model: {model_name}")
                
                # Save prediction
                output_path = os.path.join(model_dirs[model_name], f"{original_image_name}.png")
                save_prediction_image(pred, output_path, dataset_name)
                
            except Exception as e:
                print(f"Error generating prediction for {model_name} on {original_image_name}: {e}", flush=True)
                import traceback
                traceback.print_exc()


if __name__ == "__main__":
    args = parse_args()
    device = torch.device(args.device)
    
    # Parse model paths
    try:
        model_paths_dict = json.loads(args.model_paths)
    except json.JSONDecodeError:
        # Try comma-separated format: "cDDM1:/path1,cDDM2:/path2"
        model_paths_dict = {}
        for item in args.model_paths.split(','):
            if ':' in item:
                key, value = item.split(':', 1)
                model_paths_dict[key.strip()] = value.strip()
            else:
                raise ValueError(f"Invalid model_paths format: {args.model_paths}")
    
    # Parse model names
    model_names_list = [name.strip() for name in args.model_names.split(',')]
    
    # Verify all model paths exist
    for model_name in model_names_list:
        if model_name not in model_paths_dict:
            raise ValueError(f"Model path for {model_name} not provided in model_paths")
        if not os.path.exists(model_paths_dict[model_name]):
            raise ValueError(f"Model path does not exist: {model_paths_dict[model_name]}")
    
    # Load dataset
    # Note: DataLoader.__init__ automatically loads both train and test datasets
    if args.dataset_name == "MNIST":
        from MNIST_data_loader import DataLoader
        data_loader = DataLoader(dataset_name='synthetic_MNIST', img_res=(28, 28), batch_size=128)
        train_data = data_loader.train_images  # Already loaded in __init__
        test_data = data_loader.test_images  # Already loaded in __init__
    elif args.dataset_name == "Georgian":
        from Georgian_data_loader import DataLoader
        data_loader = DataLoader(dataset_name='synthetic_Georgian', img_res=(224, 224), batch_size=64)
        train_data = data_loader.train_images  # Already loaded in __init__
        test_data = data_loader.test_images  # Already loaded in __init__
    elif args.dataset_name == "SaintGall":
        from SaintGall_data_loader import DataLoader
        data_loader = DataLoader(dataset_name='synthetic_SaintGall', img_res=(224, 224), batch_size=64)
        train_data = data_loader.train_images  # Already loaded in __init__
        test_data = data_loader.test_images  # Already loaded in __init__
    else:
        raise ValueError(f"Dataset {args.dataset_name} not found")
    
    # Load all models
    models = {}
    for model_name in model_names_list:
        print(f"Loading {model_name} model...", flush=True)
        torch.cuda.empty_cache()  # Clear cache before loading
        models[model_name] = load_model(model_name, model_paths_dict[model_name], args.dataset_name, device)
        if models[model_name] is None:
            raise ValueError(f"Failed to load {model_name} model")
        print(f"{model_name} model loaded successfully", flush=True)
    
    # Create base output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Process train dataset
    print(f"\n{'='*60}", flush=True)
    print(f"Processing TRAIN dataset ({len(train_data)} samples)", flush=True)
    print(f"{'='*60}\n", flush=True)
    process_dataset(
        train_data, 
        models, 
        model_names_list, 
        args.dataset_name, 
        args.output_dir, 
        "train", 
        device, 
        args.num_samples
    )
    
    # Process test dataset
    print(f"\n{'='*60}", flush=True)
    print(f"Processing TEST dataset ({len(test_data)} samples)", flush=True)
    print(f"{'='*60}\n", flush=True)
    process_dataset(
        test_data, 
        models, 
        model_names_list, 
        args.dataset_name, 
        args.output_dir, 
        "test", 
        device, 
        args.num_samples
    )
    
    print(f"\n{'='*60}", flush=True)
    print(f"All predictions saved to {args.output_dir}", flush=True)
    print(f"Directory structure:", flush=True)
    for model_name in model_names_list:
        print(f"  {args.output_dir}/{model_name}/train/", flush=True)
        print(f"  {args.output_dir}/{model_name}/test/", flush=True)
    print(f"{'='*60}\n", flush=True)

# # Usage example:
# python generate_predictions.py \
#     --dataset_name SaintGall \
#     --model_names "cDDM1,cDDM2,pix2pix" \
#     --model_paths '{"cDDM1":"/path/to/model1.pth","cDDM2":"/path/to/model2.pth",...}' \
#     --output_dir predictions/SaintGall \
#     --num_samples 100  # Optional: limit number of samples