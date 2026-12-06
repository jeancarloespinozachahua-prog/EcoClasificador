"""HT-02 · Entrena un modelo Secuencial y uno Funcional con la MISMA división de datos.

Entrada : salidas/inventario.csv (lo crea preparar_datos.py)
Salidas : modelos/modelo_secuencial.h5, modelos/modelo_funcional.h5, modelos/modelo_final.h5,
          web/etiquetas.json, salidas/matriz_*.png, salidas/curvas_*.png, salidas/comparacion_modelos.csv
Preprocesado (el mismo en la web y en OpenCV): RGB, 96x96, float32 / 255.
"""
import json
import os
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
import tensorflow as tf
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from tensorflow import keras
from tensorflow.keras import layers

BASE = Path(__file__).resolve().parent
DATOS, SALIDAS, MODELOS, WEB = BASE / "datos", BASE / "salidas", BASE / "modelos", BASE / "web"
TAM = 96
SEMILLA = 42
EPOCAS = 60
META = 0.85
MIN_FOTOS = 10  # por clase: menos que esto y no se puede dividir en entrenamiento/validación/prueba

keras.utils.set_random_seed(SEMILLA)
for carpeta in (SALIDAS, MODELOS, WEB):
    carpeta.mkdir(exist_ok=True)


def cargar(df, clases):
    X, y = [], []
    for fila in df.itertuples():
        img = cv2.imdecode(np.fromfile(str(DATOS / fila.archivo), np.uint8), cv2.IMREAD_COLOR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (TAM, TAM), interpolation=cv2.INTER_LINEAR)
        X.append(img.astype("float32") / 255.0)
        y.append(clases.index(fila.clase))
    return np.array(X), np.array(y)


def aumentar(X, y):
    """Aumento simple solo para entrenamiento: espejo horizontal y cambio de brillo."""
    rng = np.random.default_rng(SEMILLA)
    espejo = X[:, :, ::-1, :]
    brillo = np.clip(X * rng.uniform(0.75, 1.25, size=(len(X), 1, 1, 1)), 0, 1).astype("float32")
    return np.concatenate([X, espejo, brillo]), np.concatenate([y, y, y])


def modelo_secuencial(n_clases):
    return keras.Sequential(
        [
            layers.Input(shape=(TAM, TAM, 3)),
            layers.Conv2D(16, 3, activation="relu"),
            layers.MaxPooling2D(),
            layers.Conv2D(32, 3, activation="relu"),
            layers.MaxPooling2D(),
            layers.Conv2D(64, 3, activation="relu"),
            layers.MaxPooling2D(),
            layers.GlobalAveragePooling2D(),
            layers.Dense(64, activation="relu"),
            layers.Dropout(0.3),
            layers.Dense(n_clases, activation="softmax"),
        ],
        name="secuencial",
    )


def modelo_funcional(n_clases):
    entrada = keras.Input(shape=(TAM, TAM, 3))
    x = layers.Conv2D(16, 3, activation="relu")(entrada)
    x = layers.MaxPooling2D()(x)
    x = layers.Conv2D(32, 3, activation="relu")(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Conv2D(64, 3, activation="relu")(x)
    x = layers.MaxPooling2D()(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    salida = layers.Dense(n_clases, activation="softmax")(x)
    return keras.Model(entrada, salida, name="funcional")


def main():
    inventario = SALIDAS / "inventario.csv"
    if not inventario.exists():
        raise SystemExit("Falta salidas/inventario.csv. Ejecuta primero: python preparar_datos.py")
    df = pd.read_csv(inventario)
    clases = sorted(df["clase"].unique().tolist())
    for c in clases:
        n_ent = int(((df.clase == c) & (df.grupo == "entrenamiento")).sum())
        n_pru = int(((df.clase == c) & (df.grupo == "prueba")).sum())
        if n_ent + n_pru < MIN_FOTOS or n_pru == 0:
            raise SystemExit(
                f"\n[FALTAN FOTOS] La clase '{c}' tiene {n_ent + n_pru} fotos (entrenamiento {n_ent}, prueba {n_pru}).\n"
                f"Necesitas al menos {MIN_FOTOS} por clase (lo recomendado es 20 o más) en datos/{c}/.\n"
                "Agrega más fotos y vuelve a ejecutar:  ejecutar.bat"
            )
    (WEB / "etiquetas.json").write_text(json.dumps(clases, ensure_ascii=False), encoding="utf-8")
    print("Orden de etiquetas (índice -> clase):", dict(enumerate(clases)))

    X_ent, y_ent = cargar(df[df.grupo == "entrenamiento"], clases)
    X_pru, y_pru = cargar(df[df.grupo == "prueba"], clases)
    # La misma división para ambos modelos: entrenamiento / validación (de las fotos de entrenamiento)
    X_tr, X_val, y_tr, y_val = train_test_split(X_ent, y_ent, test_size=0.2, stratify=y_ent, random_state=SEMILLA)
    X_tr, y_tr = aumentar(X_tr, y_tr)
    print(f"Entrenamiento: {len(X_tr)} (con aumento) | Validación: {len(X_val)} | Prueba: {len(X_pru)}")

    resultados = []
    entrenados = {}
    for nombre, constructor in (("secuencial", modelo_secuencial), ("funcional", modelo_funcional)):
        keras.utils.set_random_seed(SEMILLA)
        modelo = constructor(len(clases))
        modelo.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        t0 = time.perf_counter()
        hist = modelo.fit(
            X_tr, y_tr, validation_data=(X_val, y_val), epochs=EPOCAS, batch_size=16, verbose=2,
            callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)],
        )
        tiempo = time.perf_counter() - t0
        _, acc_val = modelo.evaluate(X_val, y_val, verbose=0)
        _, acc_pru = modelo.evaluate(X_pru, y_pru, verbose=0)
        pred = np.argmax(modelo.predict(X_pru, verbose=0), axis=1)

        cm = confusion_matrix(y_pru, pred, labels=range(len(clases)))
        ConfusionMatrixDisplay(cm, display_labels=clases).plot(cmap="Blues", colorbar=False)
        plt.title(f"Matriz de confusión · {nombre} · exactitud {acc_pru:.1%}")
        plt.tight_layout()
        plt.savefig(SALIDAS / f"matriz_{nombre}.png", dpi=150)
        plt.close()

        plt.figure(figsize=(8, 3.5))
        plt.subplot(1, 2, 1); plt.plot(hist.history["accuracy"], label="entrenamiento"); plt.plot(hist.history["val_accuracy"], label="validación"); plt.title("Exactitud"); plt.legend()
        plt.subplot(1, 2, 2); plt.plot(hist.history["loss"]); plt.plot(hist.history["val_loss"]); plt.title("Pérdida")
        plt.tight_layout(); plt.savefig(SALIDAS / f"curvas_{nombre}.png", dpi=150); plt.close()

        print(f"\n=== {nombre} · exactitud en prueba: {acc_pru:.1%} ===")
        print(classification_report(y_pru, pred, labels=range(len(clases)), target_names=clases, zero_division=0))
        for i, c in enumerate(clases):
            total = int((y_pru == i).sum())
            print(f"  {c}: {int(((pred == i) & (y_pru == i)).sum())} aciertos, {total - int(((pred == i) & (y_pru == i)).sum())} errores de {total}")

        ruta = MODELOS / f"modelo_{nombre}.h5"
        modelo.save(ruta)  # formato .h5 (Keras avisa que es "legacy"; es normal)
        entrenados[nombre] = (modelo, acc_val)
        resultados.append({"modelo": nombre, "exactitud_validacion": round(acc_val, 4), "exactitud_prueba": round(acc_pru, 4),
                           "parametros": modelo.count_params(), "epocas": len(hist.history["loss"]), "tiempo_s": round(tiempo, 1)})

    tabla = pd.DataFrame(resultados)
    tabla.to_csv(SALIDAS / "comparacion_modelos.csv", index=False)
    print("\n== Comparación ==\n", tabla.to_string(index=False))

    # Se elige por validación (no por prueba) para no "mirar" el examen final.
    elegido = tabla.sort_values("exactitud_validacion", ascending=False).iloc[0]["modelo"]
    entrenados[elegido][0].save(MODELOS / "modelo_final.h5")
    (SALIDAS / "modelo_elegido.txt").write_text(f"{elegido}\n", encoding="utf-8")
    print(f"\nModelo elegido (mejor validación): {elegido} -> modelos/modelo_final.h5")

    acc_final = float(tabla[tabla.modelo == elegido]["exactitud_prueba"].iloc[0])
    if acc_final >= META:
        print(f"Meta del plan ({META:.0%}) alcanzada: {acc_final:.1%}.")
    else:
        print(f"Meta del plan ({META:.0%}) NO alcanzada. Valor real: {acc_final:.1%}. Reporta este valor y explica una mejora concreta "
              "(ver README: más fotos con fondos variados, transfer learning con MobileNetV2).")


if __name__ == "__main__":
    main()
