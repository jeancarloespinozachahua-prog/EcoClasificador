"""HT-01 · Preparación de datos.

Lee las fotos de datos/<clase>/ y genera salidas/inventario.csv con:
archivo, clase, ancho, alto, grupo (entrenamiento | prueba).
Regla de la división:
  - Las fotos cuyo nombre empieza con "prueba_" van SIEMPRE al grupo prueba.
  - Si una clase no tiene ninguna "prueba_", se reservan 5 al azar (semilla fija).
Tip: toma las fotos de prueba en otra sesión/fondo para que no se parezcan a las de entrenamiento.
"""
import os
import platform
import random
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
DATOS = BASE / "datos"
SALIDAS = BASE / "salidas"
CLASES = ["metal", "papel", "plastico"]
EXTENSIONES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
N_PRUEBA = 5
MIN_POR_CLASE = 20
SEMILLA = 42


def leer_imagen(ruta):
    """Lee con np.fromfile para que funcione con tildes/espacios en Windows."""
    datos = np.fromfile(str(ruta), dtype=np.uint8)
    return cv2.imdecode(datos, cv2.IMREAD_COLOR)


def describir_procesador():
    lineas = [f"CPU: {platform.processor() or platform.machine()} ({platform.system()} {platform.release()})"]
    try:
        import tensorflow as tf

        gpus = tf.config.list_physical_devices("GPU")
        lineas.append(f"GPU detectadas por TensorFlow: {len(gpus)} {[g.name for g in gpus]}")
    except ImportError:
        lineas.append("GPU: no verificada (TensorFlow no instalado)")
    return lineas


def main():
    inicio = time.perf_counter()
    SALIDAS.mkdir(exist_ok=True)
    azar = random.Random(SEMILLA)
    filas = []

    for clase in CLASES:
        carpeta = DATOS / clase
        archivos = sorted(p for p in carpeta.glob("*") if p.suffix.lower() in EXTENSIONES)
        registros = []
        for ruta in archivos:
            img = leer_imagen(ruta)
            if img is None:
                print(f"[AVISO] No se pudo abrir {ruta.name}; se omite.")
                continue
            alto, ancho = img.shape[:2]
            registros.append({"archivo": f"{clase}/{ruta.name}", "clase": clase, "ancho": ancho, "alto": alto, "grupo": "entrenamiento"})

        manuales = [r for r in registros if Path(r["archivo"]).name.lower().startswith("prueba_")]
        if manuales:
            for r in manuales:
                r["grupo"] = "prueba"
        elif len(registros) > N_PRUEBA:
            for r in azar.sample(registros, N_PRUEBA):
                r["grupo"] = "prueba"

        if len(registros) < MIN_POR_CLASE:
            print(f"[AVISO] La clase '{clase}' tiene {len(registros)} fotos; el mínimo es {MIN_POR_CLASE}.")
        filas.extend(registros)

    if not filas:
        raise SystemExit("No se encontraron imágenes en datos/. Copia tus fotos en datos/metal, datos/papel y datos/plastico.")

    df = pd.DataFrame(filas)
    df.to_csv(SALIDAS / "inventario.csv", index=False, encoding="utf-8")

    print("\n== Inventario (Pandas) ==")
    print(df.head())
    tabla = df.pivot_table(index="clase", columns="grupo", values="archivo", aggfunc="count", fill_value=0)
    print("\nFotos por clase y grupo:\n", tabla)
    print("\nResoluciones distintas:", df[["ancho", "alto"]].drop_duplicates().shape[0])

    primera = leer_imagen(DATOS / df.iloc[0]["archivo"])
    print(f"\n== NumPy == Arreglo de la primera imagen: forma {primera.shape} (alto, ancho, canales), tipo {primera.dtype}, {primera.size} valores")

    ax = tabla.plot(kind="bar", figsize=(7, 4.5), rot=0, color=["#2e7d32", "#ef6c00"][: len(tabla.columns)])
    ax.set_title("Cantidad de fotos por clase y grupo")
    ax.set_xlabel("Clase")
    ax.set_ylabel("Fotos")
    for cont in ax.containers:
        ax.bar_label(cont)
    plt.tight_layout()
    plt.savefig(SALIDAS / "distribucion.png", dpi=150)

    duracion = time.perf_counter() - inicio
    registro = describir_procesador() + [f"Tiempo de ejecución de preparar_datos.py: {duracion:.2f} s"]
    (SALIDAS / "registro_ejecucion.txt").write_text("\n".join(registro), encoding="utf-8")
    print("\n== Registro ==\n" + "\n".join(registro))


if __name__ == "__main__":
    main()
