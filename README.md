# ♻️ EcoClasificador · papel, plástico y metal

SENATI · CFP Huánuco · V semestre · Trabajo integrador **PIAD-528** (HT-01 a HT-04)
Autor: Jean Carlo Espinoza Chahua · Instructor: Ing. Darwin Uzuriaga Claudio

Una CNN de Keras clasifica la foto de un objeto en `metal`, `papel` o `plastico`, en **Python (TensorFlow Lite + OpenCV)** y en el **navegador (TensorFlow.js)**.

## Uso rápido (Windows)

1. Descomprime la carpeta y entra en ella.
2. Pon **al menos 20 fotos propias por clase** en `datos\metal`, `datos\papel`, `datos\plastico`
   (o ejecuta `ejecutar.bat fotos` y tómalas con la cámara web: teclas **1**, **2**, **3**).
3. **Doble clic en `ejecutar.bat`** (o en la terminal: `.\ejecutar.bat`).

El lanzador hace todo solo: crea el entorno, instala las librerías, prepara los datos, entrena los dos modelos,
hace la regresión, exporta a TFLite y a la web, prueba con OpenCV y abre la página en <http://localhost:8000/>.
Si falta algo (fotos, `regresion.csv`) se detiene con un mensaje claro de qué hacer, sin errores crípticos.

| Comando | Qué hace |
|---|---|
| `.\ejecutar.bat` | Todo el proceso de principio a fin |
| `.\ejecutar.bat fotos` | Cámara web para tomar fotos por clase |
| `.\ejecutar.bat web` | Solo abre la página (ya entrenado) |

> El entorno virtual se crea en `%LOCALAPPDATA%\reciclaje_ml\venv` (fuera de OneDrive, para que no sincronice miles de archivos).
> No uses `pip freeze > requirements.txt`: fuera de un entorno virtual guarda *todos* los paquetes de tu PC y rompe la instalación.

## Fotos

El proyecto incluye el conjunto TrashNet descargado de https://github.com/garythung/trashnet (cita: Gary Thung y Mindy Yang, Stanford CS 229). `datos/` contiene sus 410 imágenes de metal, 594 de papel y 482 de plástico, además de la foto que ya había en cada carpeta. Son imágenes de ejemplo con fondos y encuadres parecidos; agrega fotos propias para evaluar el modelo con objetos y fondos nuevos. Revisa las condiciones de uso de las imágenes en la fuente antes de redistribuirlas.

Propias, con fondos e iluminación distintos, **sin rostros ni datos personales**. Para elegir tú las de prueba nómbralas
`prueba_01.jpg`, `prueba_02.jpg`… (otra sesión/fondo). Si no, el script reserva 5 al azar por clase.

## Regresión lineal (hojas → peso)
La primera vez se crea `datos\regresion_plantilla.csv` con la columna `hojas` lista. Pesa pilas de hojas con una balanza,
completa `peso_g` con tus **medidas reales** y guárdalo como `datos\regresion.csv`.

## Estructura
```
datos/             fotos por clase (+ regresion.csv)
modelos/           modelo_secuencial.h5, modelo_funcional.h5, modelo_final.h5, modelo.tflite
salidas/           inventario.csv, gráficos, matrices de confusión, métricas
web/               index.html, estilo.css, app.js, tf.min.js, modelo_tfjs/modelo.json
ejecutar.bat / ejecutar_todo.py     lanzador único
preparar_datos.py  entrenar_modelos.py  regresion_lineal.py  exportar_tflite.py  exportar_web.py  probar_tflite.py  capturar_fotos.py
```

## Preprocesado único (igual en entrenamiento, web y TFLite)
RGB · 96×96 · `float32 / 255` · etiquetas en orden alfabético `metal, papel, plastico` (`web/etiquetas.json`).

## Nota sobre TensorFlow.js (HT-03)
`tensorflowjs_converter` choca con las versiones de TensorFlow/protobuf, así que `exportar_web.py` guarda arquitectura y pesos
en `web/modelo_tfjs/modelo.json` y `app.js` reconstruye la red con `tf.layers` (mismos pesos, mismas predicciones).
`tf.min.js` va incluido: la página funciona sin internet. Ábrela siempre con `ejecutar.bat web`, no con doble clic en `index.html`.

## Comandos sueltos (si quieres ejecutar paso a paso)
```powershell
$py = "$env:LOCALAPPDATA\reciclaje_ml\venv\Scripts\python.exe"   # el entorno que creó el lanzador
& $py preparar_datos.py
& $py entrenar_modelos.py
& $py regresion_lineal.py
& $py exportar_tflite.py
& $py exportar_web.py
& $py probar_tflite.py --todas
& $py probar_tflite.py --imagen datos\papel\prueba_01.jpg --real papel
```

## Si no llegas al 85 %
Reporta el valor real y aplica **una** mejora concreta: más fotos con fondos variados, o *transfer learning* con MobileNetV2.
