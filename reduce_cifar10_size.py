#!/usr/bin/env python3
"""
Reduce CIFAR-10 image dataset size
Shrink cifar10_images dataset to similar size as test_cifar_format
Maintain existing split ratio (75/8.33/16.67)
"""

import os
import random
import shutil
import json
import argparse
import sys
from pathlib import Path


def load_dataset_info(info_path):
    """Load dataset information file"""
    with open(info_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def save_dataset_info(info, info_path):
    """Save dataset information file"""
    with open(info_path, 'w', encoding='utf-8') as f:
        json.dump(info, f, indent=2, ensure_ascii=False)


def get_image_files(class_dir):
    """Get all image files in class directory"""
    image_extensions = ['.ppm', '.jpg', '.jpeg', '.png', '.bmp', '.tiff']
    image_files = []
    
    for ext in image_extensions:
        # Search for lowercase extensions
        image_files.extend(Path(class_dir).glob(f"*{ext}"))
        # Search for uppercase extensions
        image_files.extend(Path(class_dir).glob(f"*{ext.upper()}"))
    
    # Convert to string paths and deduplicate
    image_files = list(set([str(f) for f in image_files]))
    return image_files


def reduce_dataset_size(input_dir, output_dir=None, 
                       target_per_class=300,
                       train_ratio=0.75, val_ratio=0.0833,
                       random_seed=42):
    """
    Reduce CIFAR-10 dataset size
    
    Args:
        input_dir: Input directory (cifar10_images)
        output_dir: Output directory (if None, overwrite original directory)
        target_per_class: Target number of images per class
        train_ratio: Training set ratio
        val_ratio: Validation set ratio
        random_seed: Random seed
    """
    # Set random seed
    random.seed(random_seed)
    
    # Calculate target count for each split
    target_train = int(target_per_class * train_ratio)      # 225
    target_val = int(target_per_class * val_ratio)          # 25
    target_test = target_per_class - target_train - target_val  # 50
    
    print("=" * 60)
    print("Reduce CIFAR-10 Dataset Size")
    print("=" * 60)
    print(f"Input directory: {input_dir}")
    print(f"Output directory: {output_dir if output_dir else 'Overwrite original directory'}")
    print(f"Target images per class: {target_per_class}")
    print(f"Split ratio: Training set {train_ratio:.1%}, Validation set {val_ratio:.1%}, Test set {1-train_ratio-val_ratio:.1%}")
    print(f"Target count per split: Training set {target_train}, Validation set {target_val}, Test set {target_test}")
    print(f"Random seed: {random_seed}")
    print()
    
    # Load dataset information
    info_path = os.path.join(input_dir, 'dataset_info.json')
    if not os.path.exists(info_path):
        print(f"Error: Dataset information file does not exist: {info_path}")
        sys.exit(1)
    
    dataset_info = load_dataset_info(info_path)
    classes = dataset_info['classes']
    
    print(f"Dataset classes: {', '.join(classes)}")
    print(f"Current total images: {dataset_info['total_images']}")
    print(f"Current training set: {dataset_info['train_images']}")
    print(f"Current validation set: {dataset_info['val_images']}")
    print(f"Current test set: {dataset_info['test_images']}")
    print()
    
    # Determine output directory
    if output_dir is None:
        output_dir = input_dir
        print("Warning: Will modify original directory directly, recommend backing up original data first!")
    else:
        # Create output directory structure
        os.makedirs(output_dir, exist_ok=True)
        for split in ['train', 'val', 'test']:
            split_dir = os.path.join(output_dir, split)
            os.makedirs(split_dir, exist_ok=True)
            for class_name in classes:
                class_dir = os.path.join(split_dir, class_name)
                os.makedirs(class_dir, exist_ok=True)
    
    # Count and reduce each split
    new_class_distribution = {'train': {}, 'val': {}, 'test': {}}
    total_kept = 0
    total_removed = 0
    
    for split in ['train', 'val', 'test']:
        print(f"\nProcessing {split} set...")
        
        # Determine target count for current split
        if split == 'train':
            target_count = target_train
        elif split == 'val':
            target_count = target_val
        else:  # test
            target_count = target_test
        
        split_kept = 0
        split_removed = 0
        
        for class_name in classes:
            # Source directory
            src_class_dir = os.path.join(input_dir, split, class_name)
            
            # Target directory
            if output_dir == input_dir:
                dst_class_dir = src_class_dir  # Same directory
            else:
                dst_class_dir = os.path.join(output_dir, split, class_name)
            
            # Get all image files
            image_files = get_image_files(src_class_dir)
            current_count = len(image_files)
            
            if current_count <= target_count:
                # If current count is less than or equal to target count, keep all files
                kept_files = image_files
                removed_count = 0
            else:
                # Randomly select files to keep
                kept_files = random.sample(image_files, target_count)
                removed_count = current_count - target_count
            
            kept_count = len(kept_files)
            
            # Copy or move files to target directory
            for img_file in kept_files:
                filename = os.path.basename(img_file)
                dst_path = os.path.join(dst_class_dir, filename)
                
                if output_dir == input_dir:
                    # Operating in original directory, no need to copy
                    pass
                else:
                    # Copy to new directory
                    shutil.copy2(img_file, dst_path)
            
            # If operating in original directory and need to delete files
            if output_dir == input_dir and removed_count > 0:
                # Find files to delete
                kept_set = set(kept_files)
                for img_file in image_files:
                    if img_file not in kept_set:
                        os.remove(img_file)
            
            # Update statistics
            new_class_distribution[split][class_name] = kept_count
            split_kept += kept_count
            split_removed += removed_count
            
            print(f"  {class_name}: Keep {kept_count} images, Delete {removed_count} images")
        
        total_kept += split_kept
        total_removed += split_removed
        print(f"  {split} set total: Keep {split_kept} images, Delete {split_removed} images")
    
    # Update dataset information
    new_info = {
        'total_images': total_kept,
        'train_images': sum(new_class_distribution['train'].values()),
        'val_images': sum(new_class_distribution['val'].values()),
        'test_images': sum(new_class_distribution['test'].values()),
        'classes': classes,
        'class_distribution': new_class_distribution,
        'image_format': dataset_info.get('image_format', 'PPM'),
        'image_size': dataset_info.get('image_size', '32x32'),
        'source': dataset_info.get('source', 'CIFAR-10 dataset'),
        'reduction_info': {
            'original_total': dataset_info['total_images'],
            'target_per_class': target_per_class,
            'train_ratio': train_ratio,
            'val_ratio': val_ratio,
            'random_seed': random_seed,
            'removed_images': total_removed
        }
    }
    
    # Save new dataset information
    new_info_path = os.path.join(output_dir, 'dataset_info.json')
    save_dataset_info(new_info, new_info_path)
    
    print("\n" + "=" * 60)
    print("Reduction completed!")
    print("=" * 60)
    print(f"Output directory: {output_dir}")
    print(f"Original total images: {dataset_info['total_images']}")
    print(f"New total images: {total_kept}")
    print(f"Removed images: {total_removed}")
    print(f"Training set: {new_info['train_images']} images")
    print(f"Validation set: {new_info['val_images']} images")
    print(f"Test set: {new_info['test_images']} images")
    print(f"Dataset information file: {new_info_path}")
    
    # Print class distribution
    print("\nNew dataset class distribution:")
    for split in ['train', 'val', 'test']:
        print(f"  {split} set:")
        for class_name in classes:
            count = new_class_distribution[split].get(class_name, 0)
            print(f"    {class_name}: {count} images")
    
    return output_dir


def verify_dataset(dataset_dir):
    """Verify reduced dataset"""
    print("\n" + "=" * 60)
    print("Verifying dataset...")
    print("=" * 60)
    
    # Check dataset information file
    info_path = os.path.join(dataset_dir, 'dataset_info.json')
    if not os.path.exists(info_path):
        print(f"Error: Dataset information file does not exist: {info_path}")
        return False
    
    dataset_info = load_dataset_info(info_path)
    classes = dataset_info['classes']
    
    # Check each class in each split
    total_files = 0
    for split in ['train', 'val', 'test']:
        split_dir = os.path.join(dataset_dir, split)
        if not os.path.exists(split_dir):
            print(f"Error: {split} directory does not exist: {split_dir}")
            return False
        
        for class_name in classes:
            class_dir = os.path.join(split_dir, class_name)
            if not os.path.exists(class_dir):
                print(f"Error: Class directory does not exist: {class_dir}")
                return False
            
            # Count image files
            image_files = get_image_files(class_dir)
            expected_count = dataset_info['class_distribution'][split].get(class_name, 0)
            actual_count = len(image_files)
            
            if actual_count != expected_count:
                print(f"Warning: {split}/{class_name} image count mismatch: "
                      f"Expected {expected_count}, Actual {actual_count}")
            
            total_files += actual_count
    
    if total_files != dataset_info['total_images']:
        print(f"Warning: Total image count mismatch: "
              f"Expected {dataset_info['total_images']}, Actual {total_files}")
    
    print(f"Verification completed: Found {total_files} images")
    return True


def main():
    parser = argparse.ArgumentParser(description='Reduce CIFAR-10 image dataset size')
    parser.add_argument('--input-dir', default='cifar10_images',
                       help='Input directory (default: cifar10_images)')
    parser.add_argument('--output-dir', 
                       help='Output directory (default: modify original directory)')
    parser.add_argument('--target-per-class', type=int, default=300,
                       help='Target number of images per class (default: 300)')
    parser.add_argument('--train-ratio', type=float, default=0.75,
                       help='Training set ratio (default: 0.75)')
    parser.add_argument('--val-ratio', type=float, default=0.0833,
                       help='Validation set ratio (default: 0.0833)')
    parser.add_argument('--random-seed', type=int, default=42,
                       help='Random seed (default: 42)')
    parser.add_argument('--verify', action='store_true',
                       help='Verify dataset after reduction')
    
    args = parser.parse_args()
    
    # Execute reduction operation
    output_dir = reduce_dataset_size(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        target_per_class=args.target_per_class,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        random_seed=args.random_seed
    )
    
    # Verify dataset
    if args.verify:
        verify_dataset(output_dir)
    
    print("\n✅ Operation completed!")
    print(f"Reduced dataset directory: {output_dir}")
    print("Now you can use CIFARFormatDataset to load the reduced data.")
    
    return 0


if __name__ == '__main__':
    sys.exit(main())
