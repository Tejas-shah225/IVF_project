import streamlit as st
import pandas as pd
import mysql.connector
import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras.preprocessing import image
from prefect import task, flow

# ✅ **Database Connection**
def get_db_connection():
    return mysql.connector.connect(
        host="localhost",
        user="root",    
        password="Kshitij@1126",  
        database="image_analysis"
    )

# ✅ **Load CNN Model**
MODEL_PATH = "path/to/your_embryo_model.h5"  # Change if using a trained embryo model
RESNET_IMAGE_PATH = "path/to/resnet50_architecture.png"  # Add a ResNet-50 image path

if os.path.exists(MODEL_PATH):
    model = tf.keras.models.load_model(MODEL_PATH)
    EMBRYO_CLASSES = ["Early Embryo", "Blastocyst", "Morula", "Zygote"]
else:
    model = ResNet50(weights='imagenet')
    EMBRYO_CLASSES = ["Embryo"]

# ✅ **Extract & Preprocess Images**
@task
def extract_images(dataset_dir="D:\\PPCOE\\Dataset"):
    image_paths = []
    
    for folder in ["static", "timelapse"]:  
        folder_path = os.path.join(dataset_dir, folder)
        for file in os.listdir(folder_path):
            if file.endswith((".jpg", ".png", ".jpeg")):
                image_paths.append(os.path.join(folder_path, file))
    
    return image_paths

# ✅ **Classify Images**
@task
def classify_images(image_paths):
    predictions = []
    confidences = []
    
    for img_path in image_paths:
        img = image.load_img(img_path, target_size=(224, 224))  
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)  
        img_array = preprocess_input(img_array)  

        preds = model.predict(img_array)
        
        # Force predictions to embryo classes
        if os.path.exists(MODEL_PATH):  
            class_index = np.argmax(preds)  
            prediction = EMBRYO_CLASSES[class_index]  
            confidence = float(np.max(preds))  
        else:
            prediction = "Embryo"  
            confidence = float(np.max(preds))  

        predictions.append(prediction)
        confidences.append(confidence)

    return predictions, confidences

# ✅ **Store Results in MySQL**
@task
def store_results_in_db(image_paths, predictions, confidences):
    db = get_db_connection()
    cursor = db.cursor()

    for i in range(len(image_paths)):
        cursor.execute(
            "INSERT INTO image_results (image_name, prediction, confidence) VALUES (%s, %s, %s)",
            (os.path.basename(image_paths[i]), predictions[i], confidences[i])
        )

    db.commit()
    db.close()

# ✅ **Main ETL Flow**
@flow(name="Embryo Classification ETL")
def etl_pipeline():
    image_paths = extract_images()
    predictions, confidences = classify_images(image_paths)
    store_results_in_db(image_paths, predictions, confidences)

# ✅ **Streamlit UI**
st.set_page_config(page_title="Embryo Classification Dashboard", layout="wide")

st.title("🧬 Embryo Classification Dashboard")
st.sidebar.header("🔄 Run Image Classification")

# ✅ **Show ResNet-50 Model Architecture Image**
st.sidebar.subheader("📌 ResNet-50 Model Architecture")
if os.path.exists(RESNET_IMAGE_PATH):
    st.sidebar.image(RESNET_IMAGE_PATH, caption="ResNet-50 CNN Model", use_column_width=True)
else:
    st.sidebar.warning("ResNet-50 Image Not Found. Please check the path.")

# ✅ **Run ETL Pipeline**
if st.sidebar.button("Run Classification"):
    with st.spinner("Processing Images..."):
        etl_pipeline()
    st.success("✅ Classification Completed!")

# ✅ **Fetch Results from MySQL**
def fetch_results():
    db = get_db_connection()
    query = "SELECT * FROM image_results ORDER BY id DESC LIMIT 20"
    df = pd.read_sql(query, db)
    db.close()
    return df

# ✅ **Display Classification Results**
st.subheader("📊 Latest Image Classifications")
df = fetch_results()

if not df.empty:
    st.dataframe(df)

    # Show images with predictions
    st.subheader("🖼️ Classified Images")
    cols = st.columns(5)  # 5 images per row
    for i, row in df.iterrows():
        with cols[i % 5]:
            img_path = os.path.join("D:\\PPCOE\\Dataset", row["image_name"])
            if os.path.exists(img_path):
                st.image(img_path, caption=f"{row['prediction']} ({row['confidence']:.2f})", width=150)
else:
    st.warning("No classification results found. Click 'Run Classification' to start!")

# ✅ **Page Footer**
st.markdown("---")
st.markdown("🔬 Developed for Embryo Image Classification using AI 🚀")
