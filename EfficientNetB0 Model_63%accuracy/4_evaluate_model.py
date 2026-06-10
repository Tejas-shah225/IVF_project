import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator

model = load_model('checkpoints/best_model.h5')

test_gen = ImageDataGenerator(rescale=1./255).flow_from_directory(
    'split_dataset/test', target_size=(224, 224), batch_size=16, class_mode='categorical', shuffle=False)

predictions = model.predict(test_gen)
y_pred = np.argmax(predictions, axis=1)
y_true = test_gen.classes
labels = list(test_gen.class_indices.keys())

print("\n📄 Classification Report:\n")
print(classification_report(y_true, y_pred, target_names=labels))

conf_matrix = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues',
            xticklabels=labels, yticklabels=labels)
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.show()
