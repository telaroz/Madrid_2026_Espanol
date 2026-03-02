"""
sam3.py — Segmentación de video de fútbol con SAM3
Procesa corto_futbol.mp4 cuadro a cuadro, detecta objetos con SAM3,
genera un MP4 con recuadros + máscaras y exporta anotaciones YOLO para Roboflow.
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

VIDEO_ENTRADA = "corto_futbol.mp4"
VIDEO_SALIDA = "corto_futbol_sam3.mp4"
DIR_ROBOFLOW = "sam3_roboflow_export"          # imágenes + etiquetas YOLO
SALTAR_CUADROS = 1                             # procesar cada N cuadros (1 = todos)
MAX_CUADROS = 20                               # procesar como máximo N cuadros (None = todos)

# Prompts: texto en inglés para el modelo, etiqueta en español para mostrar
# id_clase se usa para el archivo YOLO
PROMPTS = [
    {"texto_modelo": "ball",       "etiqueta": "balón",    "id_clase": 0,
     "color": (0, 255, 255), "umbral": 0.3},
    {"texto_modelo": "player",     "etiqueta": "jugador",  "id_clase": 1,
     "color": (0, 255, 0),   "umbral": 0.4},
    {"texto_modelo": "goalkeeper", "etiqueta": "portero",  "id_clase": 2,
     "color": (255, 0, 0),   "umbral": 0.35},
    {"texto_modelo": "referee",    "etiqueta": "árbitro",  "id_clase": 3,
     "color": (0, 165, 255), "umbral": 0.35},
]

NOMBRES_CLASES = [p["etiqueta"] for p in PROMPTS]

# ── Importar SAM3 (evitar que este archivo sombree al paquete) ─────────────────
def _importar_sam3():
    """Importa el paquete sam3 instalado aunque este archivo se llame sam3.py."""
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

build_sam3_image_model, Sam3Processor = _importar_sam3()


# ── Funciones auxiliares ───────────────────────────────────────────────────────
def dibujar_mascaras(cuadro, mascaras, color, alfa=0.35):
    """Superpone máscaras semitransparentes sobre el cuadro."""
    capa = cuadro.copy()
    for m in mascaras:
        # m tiene forma (1, H, W) — convertir a (H, W)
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


def mascara_a_poligono(mascara_np, ancho, alto, max_puntos=100):
    """Convierte una máscara binaria en un polígono normalizado (lista de x,y)."""
    mascara_uint8 = (mascara_np * 255).astype(np.uint8)
    contornos, _ = cv2.findContours(mascara_uint8, cv2.RETR_EXTERNAL,
                                     cv2.CHAIN_APPROX_SIMPLE)
    if not contornos:
        return None
    # Tomar el contorno más grande
    contorno = max(contornos, key=cv2.contourArea)
    if len(contorno) < 3:
        return None
    # Simplificar si tiene demasiados puntos
    if len(contorno) > max_puntos:
        epsilon = 0.001 * cv2.arcLength(contorno, True)
        contorno = cv2.approxPolyDP(contorno, epsilon, True)
    # Normalizar coordenadas
    puntos = contorno.squeeze()
    if puntos.ndim != 2 or len(puntos) < 3:
        return None
    puntos_norm = []
    for px, py in puntos:
        puntos_norm.extend([px / ancho, py / alto])
    return puntos_norm


def guardar_yolo(ruta_txt, detecciones, ancho, alto):
    """Guarda detecciones en formato YOLO-segmentación (clase x1 y1 x2 y2 ... xn yn).
    Si la máscara no se puede convertir a polígono, se guarda solo el bbox."""
    with open(ruta_txt, "w") as f:
        for id_clase, caja, mascara in detecciones:
            poligono = None
            if mascara is not None:
                mascara_np = mascara.squeeze().cpu().numpy().astype(bool)
                poligono = mascara_a_poligono(mascara_np, ancho, alto)
            if poligono and len(poligono) >= 6:  # mínimo 3 puntos
                coords = " ".join(f"{v:.6f}" for v in poligono)
                f.write(f"{id_clase} {coords}\n")
            else:
                # Fallback: guardar bbox en formato YOLO-seg (4 vértices)
                x1, y1, x2, y2 = caja
                f.write(f"{id_clase} {x1/ancho:.6f} {y1/alto:.6f} "
                        f"{x2/ancho:.6f} {y1/alto:.6f} "
                        f"{x2/ancho:.6f} {y2/alto:.6f} "
                        f"{x1/ancho:.6f} {y2/alto:.6f}\n")


# ── Procesamiento principal ───────────────────────────────────────────────────
def procesar_video():
    # Verificar dispositivo
    dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Dispositivo: {dispositivo}")

    # Cargar modelo SAM3
    print("Cargando modelo SAM3 (se descargará si no está en caché)...")
    modelo = build_sam3_image_model(device=dispositivo)
    procesador = Sam3Processor(modelo, device=dispositivo)
    print("Modelo cargado correctamente.")

    # Abrir video de entrada
    if not os.path.exists(VIDEO_ENTRADA):
        print(f"Error: no se encontró el video '{VIDEO_ENTRADA}'.")
        return
    cap = cv2.VideoCapture(VIDEO_ENTRADA)
    if not cap.isOpened():
        print(f"Error: no se pudo abrir '{VIDEO_ENTRADA}'.")
        return

    total_cuadros = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    ancho = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    alto = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Video: {ancho}x{alto} @ {fps:.1f} FPS, {total_cuadros} cuadros")

    # Preparar escritor de video de salida
    codec = cv2.VideoWriter_fourcc(*"mp4v")
    escritor = cv2.VideoWriter(VIDEO_SALIDA, codec, fps, (ancho, alto))

    # Preparar carpetas de exportación para Roboflow
    dir_imgs = os.path.join(DIR_ROBOFLOW, "images")
    dir_labels = os.path.join(DIR_ROBOFLOW, "labels")
    os.makedirs(dir_imgs, exist_ok=True)
    os.makedirs(dir_labels, exist_ok=True)

    # Archivo data.yaml para Roboflow
    yaml_path = os.path.join(DIR_ROBOFLOW, "data.yaml")
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(f"train: ./images\n")
        f.write(f"val: ./images\n")
        f.write(f"nc: {len(NOMBRES_CLASES)}\n")
        f.write(f"names: {NOMBRES_CLASES}\n")

    num_cuadro = 0
    cuadros_procesados = 0

    print(f"\nIniciando procesamiento (cada {SALTAR_CUADROS} cuadro(s))...\n")

    while True:
        ret, cuadro = cap.read()
        if not ret:
            break

        num_cuadro += 1

        # Procesar solo los primeros 20 cuadros
        if num_cuadro > 20:
            break

        # Saltar cuadros según configuración
        if (num_cuadro - 1) % SALTAR_CUADROS != 0:
            escritor.write(cuadro)
            continue

        cuadros_procesados += 1
        if MAX_CUADROS is not None and cuadros_procesados > MAX_CUADROS:
            break
        print(f"Cuadro {num_cuadro}/{total_cuadros}", end="  ")

        # Convertir BGR → RGB → PIL para SAM3
        cuadro_rgb = cv2.cvtColor(cuadro, cv2.COLOR_BGR2RGB)
        imagen_pil = Image.fromarray(cuadro_rgb)

        # Establecer imagen
        estado = procesador.set_image(imagen_pil)

        # Recolectar todas las detecciones del cuadro
        detecciones_yolo = []
        resumen = []

        for p in PROMPTS:
            procesador.set_confidence_threshold(p["umbral"])
            try:
                resultado = procesador.set_text_prompt(
                    state=estado, prompt=p["texto_modelo"]
                )
            except Exception as e:
                print(f"[error en '{p['etiqueta']}': {e}]", end=" ")
                continue

            cajas = resultado.get("boxes", None)
            mascaras = resultado.get("masks", None)
            puntuaciones = resultado.get("scores", None)

            if cajas is not None and len(cajas) > 0:
                n = len(cajas)
                resumen.append(f"{p['etiqueta']}={n}")

                # Dibujar máscaras
                if mascaras is not None and len(mascaras) > 0:
                    dibujar_mascaras(cuadro, mascaras, p["color"])

                # Dibujar recuadros
                dibujar_recuadros(cuadro, cajas, puntuaciones, p["etiqueta"], p["color"])

                # Acumular para YOLO (con máscara)
                for i, caja in enumerate(cajas):
                    m = mascaras[i] if mascaras is not None and i < len(mascaras) else None
                    detecciones_yolo.append((p["id_clase"], caja.tolist(), m))

            # Limpiar prompts para la siguiente detección
            procesador.reset_all_prompts(estado)
            estado = procesador.set_image(imagen_pil)

        # Escribir cuadro anotado al video
        escritor.write(cuadro)

        # Guardar imagen y etiqueta YOLO para Roboflow
        nombre_base = f"cuadro_{num_cuadro:06d}"
        ruta_img = os.path.join(dir_imgs, nombre_base + ".jpg")
        ruta_txt = os.path.join(dir_labels, nombre_base + ".txt")
        cv2.imwrite(ruta_img, cuadro_rgb[:, :, ::-1])  # guardar BGR
        guardar_yolo(ruta_txt, detecciones_yolo, ancho, alto)

        print(", ".join(resumen) if resumen else "(sin detecciones)")

    cap.release()
    escritor.release()

    print(f"\n{'='*60}")
    print(f"Video de salida guardado en: {VIDEO_SALIDA}")
    print(f"Cuadros procesados: {cuadros_procesados} de {total_cuadros}")
    print(f"Exportación Roboflow en: {DIR_ROBOFLOW}/")
    print(f"  - Imágenes: {dir_imgs}/")
    print(f"  - Etiquetas YOLO: {dir_labels}/")
    print(f"  - Configuración: {yaml_path}")
    print(f"{'='*60}")


# ── Punto de entrada ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    procesar_video()
