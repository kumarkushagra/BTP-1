import gradio as gr
import tensorflow as tf
import numpy as np
# from PIL import Image
import os
import random

IMG_HEIGHT = 256
IMG_WIDTH = 256
DATA_DIR = '/home/vector/dataset/chest_xray/test'  # relative to root
NORMAL_DIR = os.path.join(DATA_DIR, 'NORMAL')
PNEUMONIA_DIR = os.path.join(DATA_DIR, 'PNEUMONIA')

model = tf.keras.models.load_model('pneumonia_classifier.h5')

def predict(image):
    image = image.resize((IMG_WIDTH, IMG_HEIGHT))
    image = np.array(image) / 255.0
    image = np.expand_dims(image, axis=0)
    prediction = model.predict(image)[0][0]

    label = "ABNORMAL" if prediction > 0.5 else "NORMAL"
    confidence = prediction if prediction > 0.5 else 1 - prediction
    return f"{label} ({confidence * 100:.2f}% )"

# Auto-pick 2 normal and 2 ABNORMAL images
def get_example_paths():
    normal_imgs = random.sample(os.listdir(NORMAL_DIR), 3)
    pneumonia_imgs = random.sample(os.listdir(PNEUMONIA_DIR), 3)

    return [
        os.path.join(NORMAL_DIR, normal_imgs[0]),
        os.path.join(NORMAL_DIR, normal_imgs[1]),
        os.path.join(NORMAL_DIR, normal_imgs[2]),
        
        os.path.join(PNEUMONIA_DIR, pneumonia_imgs[0]),
        os.path.join(PNEUMONIA_DIR, pneumonia_imgs[1]),
        os.path.join(PNEUMONIA_DIR, pneumonia_imgs[2])
    ]

# Gradio Interface
app = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil"),
    outputs=gr.Text(),
    examples=get_example_paths(),
    title="Chest X-ray ABNORMAL Classifier",
    description="Upload a chest X-ray image to detect whether it indicates ABNORMAL or is Normal."
)

if __name__ == "__main__":
    app.launch()
