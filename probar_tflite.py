"""HT-04 · Inferencia local con OpenCV + TensorFlow Lite.

Uso:
  python probar_tflite.py                      # 1 foto de prueba por clase (del inventario)
  python probar_tflite.py --todas              # todas las fotos del grupo prueba
  python probar_tflite.py --imagen ruta.jpg --real papel
Preprocesado idéntico al entrenamiento: BGR->RGB, 96x96, float32/255.
"""
import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import cv2
import numpy as np
import pandas as pd

try:
    import tensorflow as tf
    Interpreter = tf.lite.Interpreter
except ImportError:  # alternativa ligera
    from tflite_runtime.interpreter import Interpreter

BASE = Path(__file__).resolve().parent
ETIQUETAS = json.loads((BASE / "web" / "etiquetas.json").read_text(encoding="utf-8"))


def preparar(ruta, tam_alto, tam_ancho):
    datos = np.fromfile(str(ruta), dtype=np.uint8) if Path(ruta).exists() else None
    img = cv2.imdecode(datos, cv2.IMREAD_COLOR) if datos is not None else None
    if img is None:
        return None
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (tam_ancho, tam_alto), interpolation=cv2.INTER_LINEAR)
    return (img.astype("float32") / 255.0)[np.newaxis, ...]


def clasificar(interprete, entrada, salida, x):
    interprete.set_tensor(entrada["index"], x)
    t0 = time.perf_counter()
    interprete.invoke()
    ms = (time.perf_counter() - t0) * 1000
    probs = interprete.get_tensor(salida["index"])[0]
    return int(np.argmax(probs)), float(np.max(probs)), ms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--imagen")
    ap.add_argument("--real", default="?")
    ap.add_argument("--todas", action="store_true")
    ap.add_argument("--modelo", default=str(BASE / "modelos" / "modelo.tflite"))
    a = ap.parse_args()

    if not Path(a.modelo).exists():
        raise SystemExit("Falta modelos/modelo.tflite. Ejecuta primero: python exportar_tflite.py")
    interprete = Interpreter(model_path=a.modelo)
    interprete.allocate_tensors()
    entrada, salida = interprete.get_input_details()[0], interprete.get_output_details()[0]
    _, alto, ancho, _ = entrada["shape"]

    if a.imagen:
        lista = [(Path(a.imagen), a.real)]
    else:
        df = pd.read_csv(BASE / "salidas" / "inventario.csv")
        df = df[df.grupo == "prueba"]
        if not a.todas:
            df = df.groupby("clase").head(1)
        lista = [(BASE / "datos" / f.archivo, f.clase) for f in df.itertuples()]

    filas = []
    for ruta, real in lista:
        x = preparar(ruta, alto, ancho)
        if x is None:
            print(f"[ERROR] No se pudo abrir la imagen: {ruta}. Revisa la ruta y que sea JPG/PNG válido.")
            continue
        i, score, ms = clasificar(interprete, entrada, salida, x)
        ok = "OK" if ETIQUETAS[i] == real else ("ERROR" if real != "?" else "-")
        print(f"{Path(ruta).name:28s} real={real:9s} predicción={ETIQUETAS[i]:9s} puntuación={score:6.1%} tiempo={ms:6.2f} ms [{ok}]")
        filas.append({"imagen": Path(ruta).name, "real": real, "prediccion": ETIQUETAS[i], "puntuacion": round(score, 4), "tiempo_ms": round(ms, 2)})

    if filas:
        pd.DataFrame(filas).to_csv(BASE / "salidas" / "resultados_tflite.csv", index=False)


if __name__ == "__main__":
    main()
