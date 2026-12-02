import numpy as np
import tensorflow as tf
from PIL import Image

IMG_SIZE = (224, 224)


class FireDetector:
    def __init__(self, model_path: str = "models/fire_detection_model.keras"):
        self.model = tf.keras.models.load_model(model_path)

    def preprocess(self, image: Image.Image) -> np.ndarray:
        img = image.convert("RGB").resize(IMG_SIZE)
        arr = np.array(img, dtype=np.float32)
        return np.expand_dims(arr, axis=0)

    def predict(self, image: Image.Image, threshold: float = 0.5) -> dict:
        batch = self.preprocess(image)
        prob_fire = float(self.model.predict(batch, verbose=0)[0][0])
        is_fire = prob_fire >= threshold
        return {
            "label": "Fire" if is_fire else "No Fire",
            "is_fire": is_fire,
            "fire_probability": prob_fire,
            "confidence": prob_fire if is_fire else (1.0 - prob_fire),
        }