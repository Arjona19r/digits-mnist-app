import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image, ImageOps

# Título de la App
st.title("Clasificador de Dígitos Manuscritos (MNIST)")
st.write("Sube una imagen de un número y el modelo intentará predecirlo.")

# Cargar el modelo (usamos cache para que sea más rápido)
@st.cache_resource
def cargar_modelo():
    model = tf.keras.models.load_model('mnist_model_best.keras')
    return model

try:
    model = cargar_modelo()
    st.success("Modelo cargado correctamente.")
except:
    st.error("No se encontró el archivo 'mnist_model_best.keras'. Asegúrate de subirlo.")

# Widget para subir imagen
archivo = st.file_uploader("Sube tu imagen (formato png, jpg)", type=["png", "jpg", "jpeg"])

if archivo is not None:
    # Mostramos la imagen original
    image = Image.open(archivo).convert('L') # Convertimos a escala de grises
    st.image(image, caption="Imagen subida", width=150)

    # --- Preprocesamiento para la IA ---
    # 1. Invertir colores: MNIST tiene fondo negro y número blanco.
    # Si subes un papel blanco con tinta negra, hay que invertirlo.
    # Detectamos si la media de color es clara (fondo blanco) para invertir.
    if np.mean(image) > 128:
        image = ImageOps.invert(image)
        st.info("Colores invertidos automáticamente para coincidir con el modelo.")

    # 2. Redimensionar a 28x28 píxeles (formato MNIST)
    image = image.resize((28, 28))

    # 3. Convertir a array y normalizar (0 a 1)
    img_array = np.array(image) / 255.0
    img_array = img_array.reshape(1, 784) # Aplanar

    # Botón predecir
    if st.button("Predecir"):
        prediction = model.predict(img_array)
        clase = np.argmax(prediction)
        confianza = np.max(prediction) * 100

        st.markdown(f"## Es un: **{clase}**")
        st.write(f"Confianza: {confianza:.2f}%")
        st.bar_chart(prediction[0])