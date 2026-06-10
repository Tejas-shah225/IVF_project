import os
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

# Load the best model
model = load_model('checkpoints/best_model.h5')

# Define the test data generator
test_dir = 'D:/hackathons/CSMSS(Innohack)/TLM Model 3/split_dataset/test'  # ✅ updated path
test_datagen = ImageDataGenerator(rescale=1./255)
test_generator = test_datagen.flow_from_directory(
    directory=test_dir,
    target_size=(224, 224),
    batch_size=16,
    class_mode='categorical',
    shuffle=False
)

# Predict on test data
predictions = model.predict(test_generator)
y_pred = np.argmax(predictions, axis=1)
y_true = test_generator.classes

# Show prediction distribution
unique, counts = np.unique(y_pred, return_counts=True)
print("📊 Prediction distribution:", dict(zip(unique, counts)))

# Print classification report
class_labels = list(test_generator.class_indices.keys())
print("\n📄 Classification Report:")
print(classification_report(y_true, y_pred, labels=[0, 1], target_names=class_labels))

# Confusion matrix
conf_matrix = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues',
            xticklabels=class_labels, yticklabels=class_labels)
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.show()
