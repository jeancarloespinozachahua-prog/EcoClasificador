"""HT-03 · Exporta modelos/modelo_final.h5 al navegador (TensorFlow.js) SIN usar tensorflowjs_converter.

El conversor oficial suele chocar con las versiones de TensorFlow/protobuf. Aquí se guardan la
arquitectura y los pesos en un JSON simple (web/modelo_tfjs/modelo.json) y app.js reconstruye
la red con tf.layers (misma arquitectura, mismos pesos). También crea web/metricas.json.
"""
import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import numpy as np
import pandas as pd
from tensorflow import keras

BASE = Path(__file__).resolve().parent
WEB = BASE / "web"
origen = BASE / "modelos" / "modelo_final.h5"
if not origen.exists():
    raise SystemExit("Falta modelos/modelo_final.h5. Ejecuta primero el entrenamiento (ejecutar.bat).")

modelo = keras.models.load_model(origen, compile=False)
capas = []
for capa in modelo.layers:
    cfg = capa.get_config()
    tipo = type(capa).__name__
    if tipo == "InputLayer":
        continue
    item = {"tipo": tipo, "pesos": [w.tolist() for w in capa.get_weights()]}
    if tipo == "Conv2D":
        item.update(filtros=cfg["filters"], kernel=list(cfg["kernel_size"]), activacion=cfg["activation"], padding=cfg["padding"])
    elif tipo == "Dense":
        item.update(unidades=cfg["units"], activacion=cfg["activation"])
    elif tipo == "Dropout":
        item.update(tasa=cfg["rate"])
    elif tipo not in ("MaxPooling2D", "GlobalAveragePooling2D"):
        raise SystemExit(f"Capa no soportada por la web: {tipo}")
    capas.append(item)

destino = WEB / "modelo_tfjs"
destino.mkdir(parents=True, exist_ok=True)
datos = {"entrada": list(modelo.input_shape[1:]), "capas": capas}
(destino / "modelo.json").write_text(json.dumps(datos, separators=(",", ":")), encoding="utf-8")
print(f"Guardado {destino / 'modelo.json'} ({(destino / 'modelo.json').stat().st_size / 1024:.0f} KB)")

# Datos para mostrar en la página
metricas = {"modelo": "?", "exactitud_prueba": None}
try:
    elegido = (BASE / "salidas" / "modelo_elegido.txt").read_text(encoding="utf-8").strip()
    tabla = pd.read_csv(BASE / "salidas" / "comparacion_modelos.csv")
    fila = tabla[tabla.modelo == elegido].iloc[0]
    metricas = {"modelo": elegido, "exactitud_prueba": float(fila.exactitud_prueba), "parametros": int(fila.parametros)}
except Exception:
    pass
(WEB / "metricas.json").write_text(json.dumps(metricas, ensure_ascii=False), encoding="utf-8")
print("Listo. Abre la web con:  ejecutar.bat web")
