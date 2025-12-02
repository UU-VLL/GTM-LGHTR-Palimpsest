import argparse
import os
import shutil
import random
from tqdm import tqdm

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--raw_data_path', type=str, required=True)
    parser.add_argument('--output_path', type=str, required=True)
    parser.add_argument('--version', type=str, required=True)
    return parser.parse_args()

def main(args):

    random.seed(args.random_seed)

    # Verify train files count and split train/val
    train_files = [f for f in os.listdir(args.train_input_dir) if f.endswith(".png")]
    print(f"Expected {args.train_size} train files, found {len(train_files)}")
   
    # Verify test files count
    test_files = [f for f in os.listdir(args.test_input_dir) if f.endswith(".png")]
    print(f"Expected {args.test_size} test files, found {len(test_files)}")

    random.shuffle(train_files)
    split_idx = int(0.9 * args.train_size)
    train_split = train_files[:split_idx]
    val_split = train_files[split_idx:]

    create_split("train", train_split, args)
    create_split("val", val_split, args)
    create_split("test", test_files, args)


def create_split(split, file_list, args):
    '''
    For split ("train", "val", "test"), copy files from input_dir to output_dir and write in gt file.
    '''
    if split in ("train", "val"):
        input_dir = args.train_input_dir
    elif split == "test":
        input_dir = args.test_input_dir

    gt_out_path = os.path.join(args.output_path, f"{args.dataset_name}_partitioned", f"gt_{split}.txt")

    output_dir = os.path.join(args.output_path, f"{args.dataset_name}_partitioned", split)
    os.makedirs(output_dir, exist_ok=True)

    with open(gt_out_path, 'w') as gt_out_file:
        print(f"Creating {split} dataset")
        for f in tqdm(file_list):
            # filename format: test_idx3242_label6.png
            parts = f.split('_')
            idx_part = parts[1]  # idx3242
            label_part = parts[2] # label6.png
            label_digit = label_part.replace("label", "").replace(".png", "")

            new_filename = f"{idx_part}.png"
            
            src = os.path.join(input_dir, f)
            dst = os.path.join(output_dir, new_filename)

            shutil.copyfile(src, dst)
            gt_out_file.write(f"{new_filename}\t{label_digit}\n")



if __name__ == "__main__":

    args = parse_args()
    args.test_size = 10000 
    args.train_size = 60000
    args.dataset_name = "MNIST"  # Change this accordingly
    args.random_seed = 42

    if args.version == "synth":
        args.dataset_name = args.dataset_name + "_synth"
        sub_dir = "combined"
    elif args.version == "gt":
        args.dataset_name = args.dataset_name + "_gt"
        sub_dir = "undertext"
    elif args.version == "cDDM":
        args.dataset_name = args.dataset_name + "_cDDM"
        sub_dir = "cDDM"
    elif args.version == "pix2pix":
        args.dataset_name = args.dataset_name + "_pix2pix"
        sub_dir = "pix2pix"

    args.train_input_dir = os.path.join(args.raw_data_path, sub_dir, "train")
    args.test_input_dir = os.path.join(args.raw_data_path, sub_dir, "test")

    main(args)
