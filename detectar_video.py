"""
detectar_video.py — Detecciones + keypoints sobre el video original
====================================================================
1. Modelo de detección de jugadores (football_players_detection) →
   dibuja bounding boxes sobre cada persona/jugador detectado.
2. Modelo de pose de la cancha (football_field_pose3) →
   dibuja los puntos clave (keypoints) del campo sobre cada cuadro.
3. Guarda:
   - Video anotado: detecciones_corto_futbol.mp4
   - Carpeta resultados_detecciones/ con un .txt por cuadro
     (formato: clase x1 y1 x2 y2 conf  y  keypoints)
"""

import os
import cv2
import numpy as np
from ultralytics import YOLO

# ── Rutas ──────────────────────────────────────────────────────────────────────
DIR_BASE = os.path.dirname(os.path.abspath(__file__))

PLAYER_MODEL = os.path.join(
    DIR_BASE, "football_players_detection", "weights", "best.pt"
)
PITCH_MODEL = os.path.join(
    DIR_BASE, "football_field_pose3", "weights", "best.pt"
)

VIDEO_ENTRADA = os.path.join(DIR_BASE, "corto_futbol.mp4")
VIDEO_SALIDA = os.path.join(DIR_BASE, "detecciones_corto_futbol.mp4")
DIR_RESULTADOS = os.path.join(DIR_BASE, "resultados_detecciones")

# ── Colores (BGR) ──────────────────────────────────────────────────────────────
COLOR_BBOX = (0, 255, 0)        # verde para bounding boxes
COLOR_LABEL = (0, 255, 0)       # verde para el texto
COLOR_KP = (0, 0, 255)          # rojo para keypoints
COLOR_KP_BAJA = (128, 128, 128) # gris para keypoints con baja confianza
COLOR_LINEA_KP = (255, 255, 0)  # cian para líneas entre keypoints

KP_CONFIANZA_MIN = 0.5          # umbral para dibujar keypoint como válido

# Pares de keypoints para conectar con líneas (32 keypoints del campo)
# Se conectan en orden (esquinas y líneas de la cancha)
EDGES_FIELD = [
    (0, 1), (1, 2), (2, 3), (3, 0),        # contorno exterior
    (4, 5), (5, 6), (6, 7), (7, 4),        # área grande izq
    (8, 9), (9, 10), (10, 11), (11, 8),    # área chica izq
    (12, 13), (13, 14), (14, 15), (15, 12), # área grande der
    (16, 17), (17, 18), (18, 19), (19, 16), # área chica der
    (20, 21), (21, 22), (22, 23), (23, 20), # círculo central / medio campo
]


def dibujar_bboxes(frame, detections, nombres_clases):
    """Dibuja bounding boxes y etiquetas sobre el frame."""
    if detections.boxes is None:
        return frame

    for box in detections.boxes:
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
        conf = float(box.conf[0])
        cls_id = int(box.cls[0])
        nombre = nombres_clases.get(cls_id, f"clase_{cls_id}")

        # Dibujar rectángulo
        cv2.rectangle(frame, (x1, y1), (x2, y2), COLOR_BBOX, 2)

        # Etiqueta
        etiqueta = f"{nombre} {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(etiqueta, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(frame, (x1, y1 - th - 6), (x1 + tw, y1), COLOR_BBOX, -1)
        cv2.putText(frame, etiqueta, (x1, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)

    return frame


def dibujar_keypoints(frame, kp_results):
    """Dibuja los keypoints de la cancha y conexiones sobre el frame."""
    if kp_results.keypoints is None or len(kp_results.keypoints.xy) == 0:
        return frame

    for det_idx in range(len(kp_results.keypoints.xy)):
        kp_xy = kp_results.keypoints.xy[det_idx].cpu().numpy()    # (32, 2)
        kp_conf = kp_results.keypoints.conf[det_idx].cpu().numpy() if kp_results.keypoints.conf is not None else np.ones(len(kp_xy))

        # Dibujar puntos
        for i, (pt, c) in enumerate(zip(kp_xy, kp_conf)):
            x, y = int(pt[0]), int(pt[1])
            if x == 0 and y == 0:
                continue  # keypoint no detectado

            color = COLOR_KP if c >= KP_CONFIANZA_MIN else COLOR_KP_BAJA
            radio = 6 if c >= KP_CONFIANZA_MIN else 3
            cv2.circle(frame, (x, y), radio, color, -1)
            cv2.circle(frame, (x, y), radio, (255, 255, 255), 1)

            # Número del keypoint
            cv2.putText(frame, str(i), (x + 5, y - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1,
                        cv2.LINE_AA)

        # Dibujar conexiones entre keypoints
        for (a, b) in EDGES_FIELD:
            if a >= len(kp_xy) or b >= len(kp_xy):
                continue
            pa = kp_xy[a]
            pb = kp_xy[b]
            ca = kp_conf[a] if a < len(kp_conf) else 0
            cb = kp_conf[b] if b < len(kp_conf) else 0

            if ca < KP_CONFIANZA_MIN or cb < KP_CONFIANZA_MIN:
                continue
            if (pa[0] == 0 and pa[1] == 0) or (pb[0] == 0 and pb[1] == 0):
                continue

            cv2.line(frame, (int(pa[0]), int(pa[1])),
                     (int(pb[0]), int(pb[1])), COLOR_LINEA_KP, 1, cv2.LINE_AA)

    return frame


def guardar_resultados_txt(ruta_txt, det_results, kp_results, nombres_clases):
    """
    Guarda las detecciones y keypoints en un archivo de texto.
    Formato:
      DETECCIONES:
      clase conf x1 y1 x2 y2
      ...
      KEYPOINTS:
      id_kp x y confianza
      ...
    """
    with open(ruta_txt, "w", encoding="utf-8") as f:
        # ── Detecciones ─────────────────────────────────────────
        f.write("# DETECCIONES (clase confianza x1 y1 x2 y2)\n")
        if det_results.boxes is not None:
            for box in det_results.boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                conf = float(box.conf[0])
                cls_id = int(box.cls[0])
                nombre = nombres_clases.get(cls_id, f"clase_{cls_id}")
                f.write(f"{nombre} {conf:.4f} {x1:.1f} {y1:.1f} {x2:.1f} {y2:.1f}\n")

        # ── Keypoints ──────────────────────────────────────────
        f.write("\n# KEYPOINTS DE CANCHA (id x y confianza)\n")
        if kp_results.keypoints is not None and len(kp_results.keypoints.xy) > 0:
            for det_idx in range(len(kp_results.keypoints.xy)):
                kp_xy = kp_results.keypoints.xy[det_idx].cpu().numpy()
                kp_conf = (kp_results.keypoints.conf[det_idx].cpu().numpy()
                           if kp_results.keypoints.conf is not None
                           else np.ones(len(kp_xy)))
                if det_idx > 0:
                    f.write(f"# --- Detección {det_idx} ---\n")
                for i, (pt, c) in enumerate(zip(kp_xy, kp_conf)):
                    f.write(f"{i} {pt[0]:.1f} {pt[1]:.1f} {c:.4f}\n")


def main():
    # ── Verificar archivos ────────────────────────────────────────────────────
    for nombre, ruta in [("Modelo jugadores", PLAYER_MODEL),
                         ("Modelo cancha", PITCH_MODEL),
                         ("Video", VIDEO_ENTRADA)]:
        if not os.path.isfile(ruta):
            print(f"Error: {nombre} no encontrado en:\n  {ruta}")
            return

    # ── Cargar modelos ────────────────────────────────────────────────────────
    print("Cargando modelos...")
    player_model = YOLO(PLAYER_MODEL)
    pitch_model = YOLO(PITCH_MODEL)

    nombres_clases = player_model.names
    print(f"  Jugadores: {nombres_clases}")
    print(f"  Cancha:    {pitch_model.names} (pose, 32 keypoints)")

    # ── Abrir video ───────────────────────────────────────────────────────────
    cap = cv2.VideoCapture(VIDEO_ENTRADA)
    if not cap.isOpened():
        print(f"Error: no se pudo abrir '{VIDEO_ENTRADA}'")
        return

    ancho = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    alto = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"  Video: {ancho}x{alto} @ {fps:.1f} FPS, {total} cuadros")

    os.makedirs(DIR_RESULTADOS, exist_ok=True)

    # ── Escritor de video ─────────────────────────────────────────────────────
    codec = cv2.VideoWriter_fourcc(*"mp4v")
    escritor = cv2.VideoWriter(VIDEO_SALIDA, codec, fps, (ancho, alto))

    num = 0
    print(f"\nProcesando {total} cuadros...\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        num += 1

        # ── Inferencia ────────────────────────────────────────────────────
        det_results = player_model(frame, conf=0.3, verbose=False)[0]
        kp_results = pitch_model(frame, conf=0.3, verbose=False)[0]

        # ── Dibujar sobre el frame ────────────────────────────────────────
        frame_anotado = frame.copy()
        frame_anotado = dibujar_bboxes(frame_anotado, det_results, nombres_clases)
        frame_anotado = dibujar_keypoints(frame_anotado, kp_results)

        # ── Guardar frame anotado en video ────────────────────────────────
        escritor.write(frame_anotado)

        # ── Guardar archivo de texto con resultados ───────────────────────
        ruta_txt = os.path.join(DIR_RESULTADOS, f"cuadro_{num:06d}.txt")
        guardar_resultados_txt(ruta_txt, det_results, kp_results, nombres_clases)

        n_det = len(det_results.boxes) if det_results.boxes is not None else 0
        n_kp = 0
        if kp_results.keypoints is not None and len(kp_results.keypoints.xy) > 0:
            conf_arr = kp_results.keypoints.conf[0].cpu().numpy() if kp_results.keypoints.conf is not None else np.ones(32)
            n_kp = int((conf_arr >= KP_CONFIANZA_MIN).sum())

        print(f"Cuadro {num}/{total}  detecciones={n_det}  keypoints_validos={n_kp}")

    cap.release()
    escritor.release()

    print(f"\n{'='*60}")
    print(f"Video anotado:  {VIDEO_SALIDA}")
    print(f"Resultados txt: {DIR_RESULTADOS}/ ({num} archivos)")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
