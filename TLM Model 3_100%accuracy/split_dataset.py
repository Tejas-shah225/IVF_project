import os
import shutil
import random

# Set seed for reproducibility
random.seed(42)

# Define source directories
source_static = 'dataset_EDSR/static'
source_timelapse = 'dataset_EDSR/timelapse'

# Define target base directory
target_base = 'split_dataset'

# Create the split ratios
train_split = 0.7
val_split = 0.15
test_split = 0.15

# Helper function to gather all image paths (including nested ones)
def gather_all_images(directory):
    image_paths = []
    for root, dirs, files in os.walk(directory):
        for file in files:
            if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                image_paths.append(os.path.join(root, file))
    return image_paths

# Get all images
static_images = gather_all_images(source_static)
timelapse_images = gather_all_images(source_timelapse)

# Combine and shuffle
all_static = [('static', img) for img in static_images]
all_timelapse = [('timelapse', img) for img in timelapse_images]
all_data = all_static + all_timelapse
random.shuffle(all_data)

# Split the data
total = len(all_data)
train_end = int(total * train_split)
val_end = int(total * (train_split + val_split))

splits = {
    'train': all_data[:train_end],
    'val': all_data[train_end:val_end],
    'test': all_data[val_end:]
}

# Create directories and copy files
for split_name, split_data in splits.items():
    for label in ['static', 'timelapse']:
        os.makedirs(os.path.join(target_base, split_name, label), exist_ok=True)

    for label, path in split_data:
        filename = os.path.basename(path)
        dest_path = os.path.join(target_base, split_name, label, filename)
        shutil.copy2(path, dest_path)

print("Dataset split completed successfully.")
