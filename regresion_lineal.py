"""HT-02 · Regresión lineal simple: cantidad de hojas -> peso en gramos.

Entrada: datos/regresion.csv con columnas: hojas,peso_g  (medidas REALES tuyas, mínimo ~15 filas).
Salidas: salidas/regresion.png y salidas/metricas_regresion.txt
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

BASE = Path(__file__).resolve().parent
CSV = BASE / "datos" / "regresion.csv"
SALIDAS = BASE / "salidas"


def main():
    if not CSV.exists():
        plantilla = BASE / "datos" / "regresion_plantilla.csv"
        if not plantilla.exists():
            filas = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 60, 70, 80, 90, 100]
            plantilla.write_text("hojas,peso_g\n" + "\n".join(f"{n}," for n in filas) + "\n", encoding="utf-8")
        raise SystemExit(
            "\n[FALTAN DATOS] No existe datos/regresion.csv.\n"
            "Pesa pilas de hojas con una balanza, completa la columna peso_g de datos/regresion_plantilla.csv\n"
            "(son medidas REALES tuyas) y guárdalo como datos/regresion.csv. Luego vuelve a ejecutar."
        )
    df = pd.read_csv(CSV).dropna()
    df = df[pd.to_numeric(df["peso_g"], errors="coerce").notna()]
    if len(df) < 10:
        raise SystemExit(f"Solo hay {len(df)} filas; reúne al menos 10-15 mediciones.")
    X, y = df[["hojas"]].values, df["peso_g"].values
    X_ent, X_pru, y_ent, y_pru = train_test_split(X, y, test_size=0.25, random_state=42)

    modelo = LinearRegression().fit(X_ent, y_ent)
    pred = modelo.predict(X_pru)
    mse = mean_squared_error(y_pru, pred)
    rmse = float(np.sqrt(mse))
    r2 = r2_score(y_pru, pred)

    texto = (f"Datos: {len(df)} (entrenamiento {len(X_ent)}, prueba {len(X_pru)})\n"
             f"Recta: peso = {modelo.coef_[0]:.4f} * hojas + {modelo.intercept_:.4f}\n"
             f"MSE  (prueba): {mse:.4f}\nRMSE (prueba): {rmse:.4f} g\nR²   (prueba): {r2:.4f}\n")
    print(texto)
    SALIDAS.mkdir(exist_ok=True)
    (SALIDAS / "metricas_regresion.txt").write_text(texto, encoding="utf-8")

    plt.figure(figsize=(6.5, 4.5))
    plt.scatter(X_ent, y_ent, label="entrenamiento", color="#1565c0")
    plt.scatter(X_pru, y_pru, label="prueba", color="#ef6c00")
    xs = np.linspace(X.min(), X.max(), 100).reshape(-1, 1)
    plt.plot(xs, modelo.predict(xs), color="#2e7d32", label="recta ajustada")
    plt.xlabel("Cantidad de hojas"); plt.ylabel("Peso (g)")
    plt.title(f"Regresión lineal simple · R² = {r2:.3f}")
    plt.legend(); plt.tight_layout()
    plt.savefig(SALIDAS / "regresion.png", dpi=150)


if __name__ == "__main__":
    main()
