// Preprocesado idéntico al entrenamiento: RGB, 96x96, valores / 255.
// El modelo se reconstruye con tf.layers a partir de modelo_tfjs/modelo.json (lo crea exportar_web.py).
const MODELO_URL = "modelo_tfjs/modelo.json";
const ETIQUETAS_URL = "etiquetas.json"; // mismo orden que usó entrenar_modelos.py
const UMBRAL_DUDA = 0.6;
const NOMBRES = { metal: "Metal", papel: "Papel", plastico: "Plástico" };
const COLORES = { metal: "var(--metal)", papel: "var(--papel)", plastico: "var(--plastico)" };

let modelo = null, etiquetas = [], tam = 96, urlActual = null, vozActiva = true;
const $ = (id) => document.getElementById(id);
const bonito = (c) => NOMBRES[c] || c;

function estado(texto, tipo = "") {
  const e = $("estado");
  e.textContent = texto;
  e.className = "chip " + tipo;
}

function construir(def) {
  const m = tf.sequential();
  def.capas.forEach((c, i) => {
    const base = i === 0 ? { inputShape: def.entrada } : {};
    if (c.tipo === "Conv2D") m.add(tf.layers.conv2d({ ...base, filters: c.filtros, kernelSize: c.kernel, activation: c.activacion, padding: c.padding }));
    else if (c.tipo === "MaxPooling2D") m.add(tf.layers.maxPooling2d({ ...base, poolSize: 2 }));
    else if (c.tipo === "GlobalAveragePooling2D") m.add(tf.layers.globalAveragePooling2d({ ...base }));
    else if (c.tipo === "Dense") m.add(tf.layers.dense({ ...base, units: c.unidades, activation: c.activacion }));
    else if (c.tipo === "Dropout") m.add(tf.layers.dropout({ ...base, rate: c.tasa }));
    else throw new Error("Capa no soportada: " + c.tipo);
  });
  def.capas.forEach((c, i) => {
    if (c.pesos.length) m.layers[i].setWeights(c.pesos.map((p) => tf.tensor(p)));
  });
  return m;
}

async function iniciar() {
  try {
    etiquetas = await (await fetch(ETIQUETAS_URL)).json();
    const resp = await fetch(MODELO_URL);
    if (!resp.ok) throw new Error("falta " + MODELO_URL + " (ejecuta ejecutar.bat)");
    const def = await resp.json();
    tam = def.entrada[0];
    modelo = construir(def);
    tf.tidy(() => modelo.predict(tf.zeros([1, tam, tam, 3]))); // calentamiento
    estado("Modelo listo", "ok");
    $("archivo").disabled = false;
    $("zona").classList.remove("bloqueada");
    try {
      const m = await (await fetch("metricas.json")).json();
      if (m.exactitud_prueba != null) {
        const e = $("exactitud");
        e.textContent = `Exactitud en prueba: ${(m.exactitud_prueba * 100).toFixed(0)} %`;
        e.hidden = false;
      }
    } catch (_) { /* opcional */ }
  } catch (err) {
    console.error(err);
    estado("Sin modelo", "error");
    mostrarAviso("No se pudo cargar el modelo: " + err.message + ". Abre la página con «ejecutar.bat web», no con doble clic en index.html.");
    $("resultado").hidden = false;
  }
}

function mostrarAviso(texto) {
  const a = $("aviso");
  a.textContent = texto;
  a.hidden = !texto;
}

async function predecir(img) {
  const probs = tf.tidy(() => {
    const x = tf.browser.fromPixels(img).resizeBilinear([tam, tam]).toFloat().div(255).expandDims(0);
    return modelo.predict(x);
  });
  const valores = Array.from(await probs.data());
  probs.dispose();
  mostrar(valores);
}

function mostrar(valores) {
  const mejor = valores.indexOf(Math.max(...valores));
  const clave = etiquetas[mejor];
  $("clase").textContent = bonito(clave);
  $("insignia").style.background = COLORES[clave] || "var(--acento-fuerte)";
  $("puntuacion").textContent = "Confianza: " + (valores[mejor] * 100).toFixed(1) + " %";
  mostrarAviso(valores[mejor] < UMBRAL_DUDA ? "El modelo no está muy seguro. Prueba con una foto más clara, con el objeto centrado y buena luz." : "");
  $("barras").innerHTML = etiquetas.map((nombre, i) => `
    <div class="fila ${i === mejor ? "mejor" : ""}" style="--color:${COLORES[nombre] || "var(--acento-fuerte)"}">
      <span class="nombre">${bonito(nombre)}</span>
      <div class="barra"><div style="width:0" data-w="${(valores[i] * 100).toFixed(1)}"></div></div>
      <span class="valor">${(valores[i] * 100).toFixed(1)}%</span>
    </div>`).join("");
  requestAnimationFrame(() => document.querySelectorAll(".barra > div").forEach((b) => (b.style.width = b.dataset.w + "%")));
  hablar(clave, valores[mejor]);
}

function hablar(clave, confianza) {
  if (!vozActiva || !("speechSynthesis" in window)) return;
  const nombres = speechSynthesis.getVoices();
  const espanol = nombres.filter((v) => /^es([-_]|$)/i.test(v.lang));
  // Los navegadores no exponen el género de la voz; se prefieren nombres masculinos habituales y se usa un tono grave.
  const masculina = espanol.find((v) => /jorge|pablo|carlos|diego|raul|andres|male|mascul/i.test(v.name));
  const voz = masculina || espanol.find((v) => /google|microsoft/i.test(v.name)) || espanol[0];
  const mensaje = new SpeechSynthesisUtterance(`Detecté ${bonito(clave)}. Confianza: ${Math.round(confianza * 100)} por ciento.`);
  mensaje.lang = voz?.lang || "es-ES";
  mensaje.voice = voz || null;
  mensaje.pitch = 0.72;
  mensaje.rate = 0.92;
  speechSynthesis.cancel();
  speechSynthesis.speak(mensaje);
}

async function procesar(archivo) {
  if (!archivo || !modelo) return;
  if (!archivo.type.startsWith("image/")) { estado("Eso no es una imagen", "error"); return; }
  if (urlActual) URL.revokeObjectURL(urlActual);
  urlActual = URL.createObjectURL(archivo);
  const img = $("vista");
  img.src = urlActual;
  $("resultado").hidden = false;
  try {
    await img.decode();
    await predecir(img);
    estado("Predicción lista", "ok");
  } catch (err) {
    console.error(err);
    estado("No se pudo leer la imagen", "error");
  }
}

$("archivo").addEventListener("change", async (ev) => {
  await procesar(ev.target.files[0]);
  ev.target.value = ""; // permite volver a elegir el mismo archivo
});
const zona = $("zona");
$("voz").addEventListener("click", () => {
  vozActiva = !vozActiva;
  $("voz").setAttribute("aria-pressed", String(vozActiva));
  $("voz").textContent = vozActiva ? "🔊 Voz activada" : "🔇 Voz desactivada";
  if (!vozActiva && "speechSynthesis" in window) speechSynthesis.cancel();
});
zona.classList.add("bloqueada");
zona.addEventListener("keydown", (e) => { if ((e.key === "Enter" || e.key === " ") && modelo) { e.preventDefault(); $("archivo").click(); } });
["dragenter", "dragover"].forEach((n) => zona.addEventListener(n, (e) => { e.preventDefault(); zona.classList.add("arrastrando"); }));
["dragleave", "drop"].forEach((n) => zona.addEventListener(n, (e) => { e.preventDefault(); zona.classList.remove("arrastrando"); }));
zona.addEventListener("drop", (e) => procesar(e.dataTransfer.files[0]));

iniciar();
