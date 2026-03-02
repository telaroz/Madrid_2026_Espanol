"""
sam3_corto.py — Detecta jugadores blancos, jugadores verdes y balón con SAM3.
Corta los primeros N cuadros de corto_futbol.mp4,
genera un MP4 con recuadros + máscaras y exporta bounding boxes
(formato YOLO-det) para usar con homografía.
"""

import os
import sys
import importlib

import torch
from PIL import Image
import cv2
import numpy as np

# ── Configuración ──────────────────────────────────────────────────────────────
os.environ["HF_TOKEN"] = "hf_ctjxueztWj5UzfaRAitvzwHAU1UGsCOOXc"

VIDEO_ORIGINAL = "corto_futbol.mp4"
VIDEO_RECORTADO = "corto_futbol_sam3_recortado.mp4"
VIDEO_SALIDA = "corto_futbol_sam3_equipos.mp4"
DIR_EXPORT = "sam3_detecciones_equipos"
CUADROS_A_CORTAR = 75

PROMPTS = [
    {"texto_modelo": "ball",                    "etiqueta": "balon",           "id_clase": 0,
     "color": (0, 255, 255), "umbral": 0.50},
    {"texto_modelo": "person in white shirt",    "etiqueta": "jugador_blanco",  "id_clase": 1,
     "color": (255, 255, 255), "umbral": 0.30},
    {"texto_modelo": "person in green shirt",    "etiqueta": "jugador_verde",   "id_clase": 2,
     "color": (0, 200, 0),   "umbral": 0.30},
]

NOMBRES_CLASES = [p["etiqueta"] for p in PROMPTS]


# ── Importar SAM3 ─────────────────────────────────────────────────────────────
def _importar_sam3():
    ruta_actual = os.path.abspath(os.path.dirname(__file__))
    rutas_orig = sys.path.copy()
    sys.path = [p for p in sys.path if os.path.abspath(p) != ruta_actual]
    try:
        mod_builder = importlib.import_module("sam3.model_builder")
        mod_proc = importlib.import_module("sam3.model.sam3_image_processor")
        return mod_builder.build_sam3_image_model, mod_proc.Sam3Processor
    except ImportError:
        print("Error: no se pudo importar SAM3. Asegúrate de que esté instalado.")
        sys.exit(1)
    finally:
        sys.path = rutas_orig


# ── Paso 1: Cortar video ──────────────────────────────────────────────────────
def cortar_video():
    """Extrae los primeros CUADROS_A_CORTAR cuadros del video original."""
    print(f"\n── Cortando los primeros {CUADROS_A_CORTAR} cuadros de '{VIDEO_ORIGINAL}'...")

    cap = cv2.VideoCapture(VIDEO_ORIGINAL)
    if not cap.isOpened():
        print(f"Error: no se pudo abrir '{VIDEO_ORIGINAL}'.")
        sys.exit(1)

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    ancho = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    alto = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    codec = cv2.VideoWriter_fourcc(*"mp4v")
    escritor = cv2.VideoWriter(VIDEO_RECORTADO, codec, fps, (ancho, alto))

    escritos = 0
    while escritos < CUADROS_A_CORTAR:
        ret, cuadro = cap.read()
        if not ret:
            break
        escritor.write(cuadro)
        escritos += 1

    cap.release()
    escritor.release()
    print(f"   Video recortado guardado: '{VIDEO_RECORTADO}' ({escritos} cuadros, {ancho}x{alto} @ {fps:.1f} FPS)")
    return escritos


# ── Funciones de dibujo y exportación ──────────────────────────────────────────
def dibujar_mascaras(cuadro, mascaras, color, alfa=0.35):
    """Superpone máscaras semitransparentes sobre el cuadro."""
    capa = cuadro.copy()
    for m in mascaras:
        mascara_np = m.squeeze().cpu().numpy().astype(bool)
        capa[mascara_np] = color
    cv2.addWeighted(capa, alfa, cuadro, 1 - alfa, 0, cuadro)


def dibujar_recuadros(cuadro, cajas, puntuaciones, etiqueta, color):
    """Dibuja recuadros y etiquetas sobre el cuadro."""
    for caja, punt in zip(cajas, puntuaciones):
        x1, y1, x2, y2 = map(int, caja.tolist())
        cv2.rectangle(cuadro, (x1, y1), (x2, y2), color, 2)
        txt = f"{etiqueta} {punt:.2f}"
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        cv2.rectangle(cuadro, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
        cv2.putText(cuadro, txt, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)


def guardar_bboxes_txt(ruta_txt, detecciones, ancho, alto):
    """Guarda detecciones en formato YOLO-det (clase xc yc w h) normalizado.
    También guarda coordenadas absolutas como comentario para homografía."""
    with open(ruta_txt, "w") as f:
        f.write(f"# ancho={ancho} alto={alto}\n")
        f.write("# formato: clase xc yc w h (normalizado) | x1 y1 x2 y2 conf (absoluto)\n")
        for id_clase, caja, conf in detecciones:
            x1, y1, x2, y2 = caja
            xc = ((x1 + x2) / 2) / ancho
            yc = ((y1 + y2) / 2) / alto
            w = (x2 - x1) / ancho
            h = (y2 - y1) / alto
            f.write(f"{id_clase} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f} "
                    f"| {x1:.1f} {y1:.1f} {x2:.1f} {y2:.1f} {conf:.4f}\n")


# ── Paso 2: Procesar video recortado con SAM3 ─────────────────────────────────
def procesar_video():
    build_sam3_image_model, Sam3Processor = _importar_sam3()

    dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\nDispositivo: {dispositivo}")
    print("Cargando modelo SAM3...")
    modelo = build_sam3_image_model(device=dispositivo)
    procesador = Sam3Processor(modelo, device=dispositivo)
    print("Modelo cargado correctamente.")

    cap = cv2.VideoCapture(VIDEO_RECORTADO)
    if not cap.isOpened():
        print(f"Error: no se pudo abrir '{VIDEO_RECORTADO}'.")
        return

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    ancho = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    alto = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Video recortado: {ancho}x{alto} @ {fps:.1f} FPS, {total} cuadros\n")

    codec = cv2.VideoWriter_fourcc(*"mp4v")
    escritor = cv2.VideoWriter(VIDEO_SALIDA, codec, fps, (ancho, alto))

    dir_imgs = os.path.join(DIR_EXPORT, "images")
    dir_labels = os.path.join(DIR_EXPORT, "labels")
    os.makedirs(dir_imgs, exist_ok=True)
    os.makedirs(dir_labels, exist_ok=True)

    yaml_path = os.path.join(DIR_EXPORT, "data.yaml")
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(f"train: ./images\n")
        f.write(f"val: ./images\n")
        f.write(f"nc: {len(NOMBRES_CLASES)}\n")
        f.write(f"names: {NOMBRES_CLASES}\n")

    num_cuadro = 0

    print("── Procesando cuadros con SAM3 ──")
    while True:
        ret, cuadro = cap.read()
        if not ret:
            break
        num_cuadro += 1
        print(f"Cuadro {num_cuadro}/{total}", end="  ")

        cuadro_rgb = cv2.cvtColor(cuadro, cv2.COLOR_BGR2RGB)
        imagen_pil = Image.fromarray(cuadro_rgb)
        estado = procesador.set_image(imagen_pil)

        detecciones_bbox = []
        resumen = []

        for p in PROMPTS:
            procesador.set_confidence_threshold(p["umbral"])
            try:
                resultado = procesador.set_text_prompt(
                    state=estado, prompt=p["texto_modelo"]
                )
            except Exception as e:
                print(f"[error '{p['etiqueta']}': {e}]", end=" ")
                continue

            cajas = resultado.get("boxes", None)
            mascaras = resultado.get("masks", None)
            puntuaciones = resultado.get("scores", None)

            if cajas is not None and len(cajas) > 0:
                resumen.append(f"{p['etiqueta']}={len(cajas)}")

                if mascaras is not None and len(mascaras) > 0:
                    dibujar_mascaras(cuadro, mascaras, p["color"])

                dibujar_recuadros(cuadro, cajas, puntuaciones, p["etiqueta"], p["color"])

                for i, caja in enumerate(cajas):
                    conf_i = float(puntuaciones[i]) if puntuaciones is not None else 0.0
                    detecciones_bbox.append((p["id_clase"], caja.tolist(), conf_i))

            procesador.reset_all_prompts(estado)
            estado = procesador.set_image(imagen_pil)

        escritor.write(cuadro)

        nombre_base = f"cuadro_{num_cuadro:06d}"
        cv2.imwrite(os.path.join(dir_imgs, nombre_base + ".jpg"), cuadro_rgb[:, :, ::-1])
        guardar_bboxes_txt(os.path.join(dir_labels, nombre_base + ".txt"),
                           detecciones_bbox, ancho, alto)

        print(", ".join(resumen) if resumen else "(sin detecciones)")

    cap.release()
    escritor.release()

    print(f"\n{'='*60}")
    print(f"Video de salida: {VIDEO_SALIDA}")
    print(f"Cuadros procesados: {num_cuadro}")
    print(f"Exportación bboxes: {DIR_EXPORT}/")
    print(f"  - Imágenes:   {dir_imgs}/")
    print(f"  - Etiquetas:  {dir_labels}/")
    print(f"  - data.yaml:  {yaml_path}")
    print(f"{'='*60}")


# ── Punto de entrada ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    cortar_video()
    procesar_video()
