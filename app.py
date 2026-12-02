import streamlit as st
from PIL import Image
from src.predict import FireDetector

st.set_page_config(page_title="Fire Detection AI", page_icon="🔥")
st.title("🔥 Система виявлення пожеж")
st.write("Завантажте фотографію місцевості для автоматичної перевірки наявності вогню чи задимлення.")


@st.cache_resource
def load_detector():
    return FireDetector("models/fire_detection_model.keras")


detector = load_detector()
threshold = st.sidebar.slider("Поріг чутливості (Threshold)", 0.1, 0.9, 0.5, 0.05)

uploaded_file = st.file_uploader("Оберіть зображення (JPG, PNG)", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Завантажене зображення", use_container_width=True)

    with st.spinner("Аналізую зображення..."):
        result = detector.predict(image, threshold=threshold)

    if result["is_fire"]:
        st.error(f"⚠️ ВИЯВЛЕНО ПОЖЕЖУ! Впевненість: {result['confidence'] * 100:.1f}%")
    else:
        st.success(f"✅ Пожежі не виявлено. Впевненість: {result['confidence'] * 100:.1f}%")

    st.progress(result["fire_probability"], text=f"Ймовірність пожежі: {result['fire_probability'] * 100:.1f}%")
