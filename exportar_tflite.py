"""HT-04 · Convierte modelos/modelo_final.h5 a modelos/modelo.tflite."""
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import tensorflow as tf
from tensorflow import keras

BASE = Path(__file__).resolve().parent
origen = BASE / "modelos" / "modelo_final.h5"
if not origen.exists():
    raise SystemExit("Falta modelos/modelo_final.h5. Ejecuta primero el entrenamiento (ejecutar.bat).")
modelo = keras.models.load_model(origen, compile=False)
convertidor = tf.lite.TFLiteConverter.from_keras_model(modelo)
contenido = convertidor.convert()
destino = BASE / "modelos" / "modelo.tflite"
destino.write_bytes(contenido)
print(f"Guardado {destino} ({len(contenido) / 1024:.1f} KB)")
