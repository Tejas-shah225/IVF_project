# ivf-embryo-classification
Deep Learning models for embryo selection in IVF using static and timelapse images

This project explores Deep Learning models to classify IVF embryo images and assist in selecting embryos for implantation.  
We experimented with multiple models (EfficientNetB0, ResNet50, and a Timelapse Model) on different dataset variations to analyze performance and challenges.

**📌 Project Overview**
- **Objective**: Classify embryo images into quality categories to assist IVF specialists.  
- **Dataset**: Combination of static and timelapse embryo images (~3000 total).  
- **Approach**: Experimented with different CNN architectures and preprocessing methods.  


## 🧪 Models & Results

### 🔹 Model V1 – EfficientNetB0 (Baseline)
- **Dataset**:  
  - Total: 3069 images  
  - Static: 1020, Timelapse: 2049  
- **Accuracy**: 63%  
- **Classification Report**:
              precision    recall  f1-score   support

        good       0.00      0.00      0.00       169
        poor       0.63      1.00      0.78       292

    accuracy                           0.63       461
   macro avg       0.32      0.50      0.39       461
weighted avg       0.40      0.63      0.49       461
- **Observation**: Baseline model struggled to classify “good” embryos → shows severe class imbalance issue.


### 🔹 Model V2 – ResNet50(with improved results but needs fix)
- **Dataset**:  
- Train: 840 images  
- Test: 180 images (manually labeled)  
- **Accuracy**: 95%  
- **Classification Report**:
- precision    recall  f1-score   support

        good       0.95      1.00      0.98       160
        poor       0.00      0.00      0.00         8

    accuracy                           0.95       168
   macro avg       0.48      0.50      0.49       168
weighted avg       0.91      0.95      0.93       168
- **Observation**: Achieved high overall accuracy but performed poorly on the minority “poor” class → overfitting / imbalance needs fixing.


### 🔹 Model V3 – Timelapse Model (TLM) (needs fix in dataset)
- **Dataset**:  
- Train: 840 images  
- Test: 180 images  
- **Accuracy**: ~100%  
- **Classification Report**:
              precision    recall  f1-score   support

      static       1.00      0.99      1.00       138
   timelapse       1.00      1.00      1.00       257

    accuracy                           1.00       395
   macro avg       1.00      1.00      1.00       395
weighted avg       1.00      1.00      1.00       395
- **Observation**: Unrealistically perfect accuracy → likely due to dataset bias or leakage, needs debugging.



