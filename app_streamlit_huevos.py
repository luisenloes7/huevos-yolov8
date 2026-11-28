# Aplicación Streamlit: detección de huevos rotos con YOLOv8s
# Uso local:  streamlit run app_streamlit_huevos.py
# Requiere:   pip install streamlit ultralytics pillow numpy
# Coloca best_yolov8s.pt (o best.pt) en la misma carpeta que este archivo.
from pathlib import Path

import streamlit as st
from PIL import Image, ImageOps
from ultralytics import YOLO

PESOS = Path(__file__).with_name("best_yolov8s.pt")
CONF_OPERATIVO = 0.50   # umbral sugerido: la curva F1 es estable entre 0.2 y 0.85

st.set_page_config(page_title="Control de calidad de huevos", layout="wide")
st.title("Detección de huevos rotos (YOLOv8s)")
st.caption("Proyecto integrador, Grupo 1. Redes Neuronales y Aprendizaje Profundo.")


@st.cache_resource
def cargar_modelo(ruta: str):
    return YOLO(ruta)


if not PESOS.exists():
    st.error(f"No se encontró el archivo de pesos: {PESOS.name}")
    st.stop()
modelo = cargar_modelo(str(PESOS))

conf = st.sidebar.slider("Umbral de confianza", 0.05, 0.95, CONF_OPERATIVO, 0.05)
st.sidebar.write(
    "Con 0.50 se obtuvieron 0 de 32 falsos positivos en huevos intactos del test "
    "y 522 de 522 imágenes de huevos rotos detectadas."
)

archivos = st.file_uploader(
    "Sube una o más fotos de huevos", type=["jpg", "jpeg", "png", "webp"], accept_multiple_files=True
)

for archivo in archivos or []:
    imagen = ImageOps.exif_transpose(Image.open(archivo)).convert("RGB")
    resultado = modelo.predict(source=imagen, conf=conf, imgsz=640, verbose=False)[0]   # PIL = RGB
    n = len(resultado.boxes)
    anotada = Image.fromarray(resultado.plot()[:, :, ::-1])   # plot() devuelve BGR -> RGB

    col1, col2 = st.columns(2)
    col1.image(imagen, caption=f"Original: {archivo.name}", use_container_width=True)
    col2.image(anotada, caption=f"Detecciones: {n}", use_container_width=True)

    if n == 0:
        st.success("Sin huevos rotos detectados con este umbral.")
    else:
        nombres = [resultado.names[int(c)] for c in resultado.boxes.cls]
        confs = [float(c) for c in resultado.boxes.conf]
        st.warning(f"{n} huevo(s) marcado(s) como roto(s). Se recomienda revisión humana.")
        st.table({"Clase": nombres, "Confianza": [round(c, 2) for c in confs]})

st.info(
    "Limitación: el modelo se entrenó con fotos de Roboflow (fondos oscuros, teléfono) y no "
    "generalizó a las imágenes dañadas externas de Kaggle. Usar solo como apoyo a la inspección."
)
