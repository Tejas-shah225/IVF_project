import os
import shutil
import random

random.seed(42)

source_good = 'pseudo_labeled/good'
source_poor = 'pseudo_labeled/poor'
target_base = 'split_dataset'

train_split = 0.7
val_split = 0.15
test_split = 0.15

def gather_all_images(directory, label):
    return [(label, os.path.join(directory, f)) for f in os.listdir(directory)
            if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

all_data = gather_all_images(source_good, "good") + gather_all_images(source_poor, "poor")
random.shuffle(all_data)

total = len(all_data)
train_end = int(train_split * total)
val_end = int((train_split + val_split) * total)

splits = {
    'train': all_data[:train_end],
    'val': all_data[train_end:val_end],
    'test': all_data[val_end:]
}

# Create folders and copy images
for split_name, split_data in splits.items():
    for label in ['good', 'poor']:
        os.makedirs(os.path.join(target_base, split_name, label), exist_ok=True)

    for label, path in split_data:
        dest_path = os.path.join(target_base, split_name, label, os.path.basename(path))
        shutil.copy2(path, dest_path)

print("✅ Dataset split into train/val/test under split_dataset/")
