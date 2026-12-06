"""Lanzador único del proyecto. Uso:  ejecutar.bat [todo | fotos | web]

  todo  (por defecto)  entorno -> datos -> entrenamiento -> regresión -> TFLite -> web -> prueba
  fotos                abre la cámara para tomar fotos de cada clase
  web                  solo abre la página (necesita haber entrenado antes)

Solo usa la biblioteca estándar: crea su propio entorno virtual (fuera de OneDrive) e instala lo necesario.
"""
import hashlib
import os
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path

BASE = Path(__file__).resolve().parent
EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
CLASES = ["metal", "papel", "plastico"]
MIN_FOTOS = 20
PUERTO = 8000

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def titulo(n, texto):
    print(f"\n{'=' * 64}\n  PASO {n}: {texto}\n{'=' * 64}", flush=True)


def parar(mensaje):
    print(f"\n[!] {mensaje}\n", flush=True)
    sys.exit(1)


def carpeta_entorno():
    raiz = os.environ.get("LOCALAPPDATA")
    return (Path(raiz) / "reciclaje_ml" / "venv") if raiz else (BASE / ".venv")


def python_venv(venv):
    return venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def correr(py, *args, ok_si_falla=False):
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8", TF_CPP_MIN_LOG_LEVEL="2", TF_ENABLE_ONEDNN_OPTS="0")
    r = subprocess.run([str(py), *map(str, args)], cwd=BASE, env=env)
    if r.returncode != 0 and not ok_si_falla:
        parar(f"Falló: {' '.join(map(str, args))}\nSi el mensaje de arriba no se entiende, copia la pantalla completa y pídele ayuda a Claude.")
    return r.returncode == 0


def preparar_entorno():
    if not (3, 9) <= sys.version_info[:2] <= (3, 13):
        parar(f"Tienes Python {sys.version_info[0]}.{sys.version_info[1]}. TensorFlow necesita Python 3.9 a 3.13 (recomendado 3.12).")
    venv = carpeta_entorno()
    py = python_venv(venv)
    if not py.exists():
        print(f"Creando entorno virtual en {venv} ...", flush=True)
        venv.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([sys.executable, "-m", "venv", str(venv)], check=True)
    req = BASE / "requirements.txt"
    huella = hashlib.sha256(req.read_bytes()).hexdigest()
    marca = venv / "instalado.txt"
    if marca.exists() and marca.read_text().strip() == huella:
        print("Dependencias ya instaladas.", flush=True)
    else:
        print("Instalando dependencias (la primera vez tarda varios minutos; TensorFlow pesa ~330 MB)...", flush=True)
        correr(py, "-m", "pip", "install", "--disable-pip-version-check", "-r", req)
        marca.write_text(huella)
    return py


def contar_fotos():
    return {c: len([p for p in (BASE / "datos" / c).glob("*") if p.suffix.lower() in EXT]) for c in CLASES}


def servir_web():
    web = BASE / "web"
    if not (web / "modelo_tfjs" / "modelo.json").exists():
        parar("Todavía no hay modelo para la web. Ejecuta primero:  ejecutar.bat")
    url = f"http://localhost:{PUERTO}/"
    threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    print(f"\nPágina lista en {url}   (Ctrl+C para cerrar)", flush=True)
    try:
        subprocess.run([sys.executable, "-m", "http.server", str(PUERTO), "--directory", str(web)])
    except KeyboardInterrupt:
        pass


def main():
    modo = sys.argv[1].lower() if len(sys.argv) > 1 else "todo"
    if modo not in ("todo", "fotos", "web"):
        parar("Opciones: todo | fotos | web")
    if modo == "web":
        return servir_web()

    titulo(1, "Entorno de Python y dependencias")
    py = preparar_entorno()
    if modo == "fotos":
        return correr(py, "capturar_fotos.py")

    titulo(2, "Preparar datos (inventario con Pandas/NumPy)")
    correr(py, "preparar_datos.py")
    fotos = contar_fotos()
    faltan = {c: n for c, n in fotos.items() if n < MIN_FOTOS}
    if faltan:
        detalle = "\n".join(f"      datos\\{c}\\  ->  {n} fotos (faltan {MIN_FOTOS - n})" for c, n in faltan.items())
        parar(
            "Necesitas al menos 20 fotos PROPIAS por clase para entrenar. Ahora tienes:\n" + detalle +
            "\n\n   Cómo conseguirlas rápido:\n"
            "      * ejecutar.bat fotos   -> usa la cámara web (teclas 1, 2, 3)\n"
            "      * o copia fotos de tu celular a las carpetas datos\\metal, datos\\papel, datos\\plastico\n"
            "   Cambia el fondo y la luz entre fotos. Cuando las tengas, vuelve a ejecutar:  ejecutar.bat"
        )

    titulo(3, "Entrenar modelo Secuencial y Funcional (HT-02)")
    correr(py, "entrenar_modelos.py")

    titulo(4, "Regresión lineal (hojas -> peso)")
    if not correr(py, "regresion_lineal.py", ok_si_falla=True):
        print("   (Se continúa: la regresión es independiente. Completa datos\\regresion.csv y vuelve a ejecutar.)")

    titulo(5, "Exportar a TensorFlow Lite y a la web")
    correr(py, "exportar_tflite.py")
    correr(py, "exportar_web.py")

    titulo(6, "Probar con OpenCV + TFLite (HT-04)")
    correr(py, "probar_tflite.py", "--todas")

    titulo(7, "Abrir la página web (HT-03)")
    print("Todo terminó sin errores. Resultados en la carpeta salidas\\.", flush=True)
    servir_web()


if __name__ == "__main__":
    main()
