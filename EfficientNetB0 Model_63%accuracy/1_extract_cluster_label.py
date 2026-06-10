import os
import numpy as np
import shutil
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from tqdm import tqdm
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.models import Model

# Set random seed
np.random.seed(42)

# Load EfficientNet for feature extraction
base_model = EfficientNetB0(include_top=False, pooling='avg', weights='imagenet')
model = Model(inputs=base_model.input, outputs=base_model.output)

def gather_all_images(directory):
    image_paths = []
    for root, dirs, files in os.walk(directory):
        for file in files:
            if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                image_paths.append(os.path.join(root, file))
    return image_paths

def extract_features(image_paths):
    features = []
    for path in tqdm(image_paths, desc="Extracting Features"):
        img = load_img(path, target_size=(224, 224))
        img_array = img_to_array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)
        feature = model.predict(img_array, verbose=0)
        features.append(feature.squeeze())
    return np.array(features)

# Gather all image paths
image_paths = gather_all_images("dataset/static") + gather_all_images("dataset/timelapse")
features = extract_features(image_paths)

# PCA + Clustering
pca = PCA(n_components=50)
reduced = pca.fit_transform(features)

kmeans = KMeans(n_clusters=2, random_state=42)
labels = kmeans.fit_predict(reduced)

# Save clustered images
os.makedirs("pseudo_labeled/good", exist_ok=True)
os.makedirs("pseudo_labeled/poor", exist_ok=True)

for path, label in zip(image_paths, labels):
    fname = os.path.basename(path)
    class_folder = "good" if label == 1 else "poor"
    shutil.copy2(path, os.path.join("pseudo_labeled", class_folder, fname))

print("✅ Pseudo-labeling completed. Images moved to pseudo_labeled/good and pseudo_labeled/poor")
