"""Ayudante para tomar fotos con la cámara web y guardarlas en datos/<clase>/.

Teclas:  1 = metal   2 = papel   3 = plástico   (toma foto)      Q o Esc = salir
Consejo: cambia de fondo, luz y ángulo entre foto y foto. Para las de PRUEBA usa otra sesión/fondo
y renómbralas después como prueba_01.jpg, prueba_02.jpg... (opcional; si no, se reservan 5 al azar).
"""
import time
from pathlib import Path

import cv2

BASE = Path(__file__).resolve().parent
TECLAS = {ord("1"): "metal", ord("2"): "papel", ord("3"): "plastico"}


def contar(clase):
    return len([p for p in (BASE / "datos" / clase).glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}])


def main():
    cam = cv2.VideoCapture(0, cv2.CAP_DSHOW) if hasattr(cv2, "CAP_DSHOW") else cv2.VideoCapture(0)
    if not cam.isOpened():
        cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        raise SystemExit("No se pudo abrir la cámara. Ciérrala en otras apps o copia tus fotos manualmente a datos/<clase>/.")
    aviso, hasta = "", 0
    while True:
        ok, frame = cam.read()
        if not ok:
            break
        vista = frame.copy()
        cv2.rectangle(vista, (0, 0), (vista.shape[1], 34), (30, 30, 30), -1)
        texto = f"1 metal ({contar('metal')})   2 papel ({contar('papel')})   3 plastico ({contar('plastico')})   Q salir"
        cv2.putText(vista, texto, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        if time.time() < hasta:
            cv2.putText(vista, aviso, (10, vista.shape[0] - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (80, 220, 80), 2, cv2.LINE_AA)
        cv2.imshow("Tomar fotos", vista)
        tecla = cv2.waitKey(1) & 0xFF
        if tecla in (ord("q"), 27):
            break
        if tecla in TECLAS:
            clase = TECLAS[tecla]
            carpeta = BASE / "datos" / clase
            carpeta.mkdir(parents=True, exist_ok=True)
            nombre = carpeta / f"foto_{time.strftime('%Y%m%d_%H%M%S')}_{contar(clase) + 1:03d}.jpg"
            cv2.imencode(".jpg", frame)[1].tofile(str(nombre))
            aviso, hasta = f"Guardada en {clase}: {contar(clase)} fotos", time.time() + 1.2
    cam.release()
    cv2.destroyAllWindows()
    print({c: contar(c) for c in ("metal", "papel", "plastico")})


if __name__ == "__main__":
    main()
