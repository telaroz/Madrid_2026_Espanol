"""
proyeccion_2d.py — Proyección 2D de detecciones SAM3 sobre la cancha
=====================================================================
1. Lee las detecciones de bounding box de sam3_detecciones_equipos/labels/
   (balón=0, jugador_blanco=1, jugador_verde=2).
2. Usa el modelo de keypoints de la cancha (football_field_pose3) para
   obtener los puntos de referencia en cada cuadro y calcular la homografía.
3. Proyecta las posiciones (pie del bbox) al plano 2D de la cancha.
4. Genera:
   - Video side-by-side: cuadro original anotado + vista 2D (proyeccion_2d.mp4)
   - Carpeta proyeccion_2d_frames/ con PNGs por cuadro
   - Carpeta proyeccion_2d_txt/ con coordenadas 2D por cuadro
"""

import os
import glob
import cv2
import numpy as np
from ultralytics import YOLO
from sports.configs.soccer import SoccerPitchConfiguration
from sports.common.view import ViewTransformer
from sports.annotators.soccer import draw_pitch, draw_points_on_pitch
import supervision as sv

# ── Rutas ──────────────────────────────────────────────────────────────────────
DIR_BASE = os.path.dirname(os.path.abspath(__file__))

PITCH_MODEL = os.path.join(
    DIR_BASE, "football_field_pose3", "weights", "best.pt"
)
VIDEO_ENTRADA = os.path.join(DIR_BASE, "corto_futbol.mp4")
DIR_LABELS = os.path.join(DIR_BASE, "sam3_detecciones_equipos", "labels")

VIDEO_SALIDA = os.path.join(DIR_BASE, "proyeccion_2d.mp4")
DIR_FRAMES = os.path.join(DIR_BASE, "proyeccion_2d_frames")
DIR_TXT = os.path.join(DIR_BASE, "proyeccion_2d_txt")

# ── Clases SAM3 ───────────────────────────────────────────────────────────────
# 0 = balón, 1 = jugador_blanco, 2 = jugador_verde
CLASE_BALON = 0
CLASE_BLANCO = 1
CLASE_VERDE = 2

NOMBRES = {0: "balon", 1: "jugador_blanco", 2: "jugador_verde"}

# Colores BGR para dibujar en el frame original
COLORES_BGR = {
    0: (0, 255, 255),    # amarillo - balón
    1: (255, 255, 255),  # blanco
    2: (0, 200, 0),      # verde
}

# Colores supervision para pitch 2D
COLOR_BALON = sv.Color.WHITE
COLOR_BLANCO = sv.Color.from_hex("00BFFF")   # azul claro
COLOR_VERDE = sv.Color.from_hex("00CC00")     # verde
COLOR_KP = (0, 0, 255)  # rojo para keypoints en frame

PITCH_CONFIG = SoccerPitchConfiguration()
KP_CONFIANZA_MIN = 0.5
CONF_MIN_DET = 0.5  # solo usar detecciones SAM3 con conf >= esto


# ── Leer detecciones de un archivo de texto ───────────────────────────────────
def leer_detecciones(ruta_txt, ancho, alto):
    """
    Lee un archivo de labels SAM3 y devuelve lista de
    (id_clase, x1, y1, x2, y2, conf).
    """
    detecciones = []
    if not os.path.isfile(ruta_txt):
        return detecciones

    with open(ruta_txt, "r") as f:
        for linea in f:
            linea = linea.strip()
            if not linea or linea.startswith("#"):
                continue
            # formato: clase xc yc w h | x1 y1 x2 y2 conf
            partes = linea.split("|")
            if len(partes) == 2:
                # Usar las coordenadas absolutas directamente
                abs_part = partes[1].strip().split()
                if len(abs_part) >= 5:
                    yolo_part = partes[0].strip().split()
                    id_clase = int(yolo_part[0])
                    x1 = float(abs_part[0])
                    y1 = float(abs_part[1])
                    x2 = float(abs_part[2])
                    y2 = float(abs_part[3])
                    conf = float(abs_part[4])
                    if conf >= CONF_MIN_DET:
                        detecciones.append((id_clase, x1, y1, x2, y2, conf))
            else:
                # formato YOLO normalizado sin coordenadas absolutas
                vals = linea.split()
                if len(vals) >= 5:
                    id_clase = int(vals[0])
                    xc = float(vals[1]) * ancho
                    yc = float(vals[2]) * alto
                    w = float(vals[3]) * ancho
                    h = float(vals[4]) * alto
                    x1 = xc - w / 2
                    y1 = yc - h / 2
                    x2 = xc + w / 2
                    y2 = yc + h / 2
                    conf = float(vals[5]) if len(vals) > 5 else 1.0
                    if conf >= CONF_MIN_DET:
                        detecciones.append((id_clase, x1, y1, x2, y2, conf))

    return detecciones


def dibujar_detecciones_frame(frame, detecciones):
    """Dibuja bounding boxes en el frame original."""
    for (cls_id, x1, y1, x2, y2, conf) in detecciones:
        color = COLORES_BGR.get(cls_id, (128, 128, 128))
        nombre = NOMBRES.get(cls_id, f"cls{cls_id}")
        ix1, iy1, ix2, iy2 = int(x1), int(y1), int(x2), int(y2)
        cv2.rectangle(frame, (ix1, iy1), (ix2, iy2), color, 2)
        etiq = f"{nombre} {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(etiq, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.rectangle(frame, (ix1, iy1 - th - 6), (ix1 + tw + 2, iy1), color, -1)
        cv2.putText(frame, etiq, (ix1 + 1, iy1 - 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    return frame


def dibujar_keypoints_frame(frame, kp_xy, kp_conf):
    """Dibuja los keypoints detectados sobre el frame."""
    for i, (pt, c) in enumerate(zip(kp_xy, kp_conf)):
        x, y = int(pt[0]), int(pt[1])
        if x == 0 and y == 0:
            continue
        if c >= KP_CONFIANZA_MIN:
            cv2.circle(frame, (x, y), 5, COLOR_KP, -1)
            cv2.circle(frame, (x, y), 5, (255, 255, 255), 1)
    return frame


def guardar_coordenadas_2d(ruta_txt, detecciones, coords_2d):
    """Guarda las coordenadas 2D proyectadas en archivo de texto."""
    with open(ruta_txt, "w", encoding="utf-8") as f:
        f.write("# Coordenadas 2D proyectadas sobre cancha\n")
        f.write("# clase nombre x_2d y_2d conf x1_orig y1_orig x2_orig y2_orig\n")
        for det, (px, py) in zip(detecciones, coords_2d):
            cls_id, x1, y1, x2, y2, conf = det
            nombre = NOMBRES.get(cls_id, f"cls{cls_id}")
            f.write(f"{cls_id} {nombre} {px:.1f} {py:.1f} {conf:.4f} "
                    f"{x1:.1f} {y1:.1f} {x2:.1f} {y2:.1f}\n")


def main():
    # ── Verificar archivos ────────────────────────────────────────────────
    for nombre, ruta in [("Modelo cancha", PITCH_MODEL),
                         ("Video", VIDEO_ENTRADA),
                         ("Labels SAM3", DIR_LABELS)]:
        if not os.path.exists(ruta):
            print(f"Error: {nombre} no encontrado en:\n  {ruta}")
            return

    # ── Cargar modelo de keypoints ────────────────────────────────────────
    print("Cargando modelo de keypoints de la cancha...")
    pitch_model = YOLO(PITCH_MODEL)
    print(f"  Modelo: {pitch_model.names} (pose, 32 keypoints)")

    # ── Abrir video ───────────────────────────────────────────────────────
    cap = cv2.VideoCapture(VIDEO_ENTRADA)
    if not cap.isOpened():
        print(f"Error: no se pudo abrir '{VIDEO_ENTRADA}'")
        return

    ancho = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    alto = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

    # Contar cuántos labels tenemos
    archivos_label = sorted(glob.glob(os.path.join(DIR_LABELS, "cuadro_*.txt")))
    total_cuadros = len(archivos_label)
    print(f"  Video: {ancho}x{alto} @ {fps:.1f} FPS")
    print(f"  Labels SAM3: {total_cuadros} cuadros")

    os.makedirs(DIR_FRAMES, exist_ok=True)
    os.makedirs(DIR_TXT, exist_ok=True)

    # ── Generar pitch 2D para dimensiones ──────────────────────────────────
    pitch_ejemplo = draw_pitch(config=PITCH_CONFIG)
    pitch_h, pitch_w = pitch_ejemplo.shape[:2]

    # Video de salida: frame original (redimensionado) + pitch 2D lado a lado
    frame_redim_h = pitch_h
    frame_redim_w = int(ancho * frame_redim_h / alto)
    salida_w = frame_redim_w + pitch_w
    salida_h = pitch_h

    codec = cv2.VideoWriter_fourcc(*"mp4v")
    escritor = cv2.VideoWriter(VIDEO_SALIDA, codec, fps, (salida_w, salida_h))

    # ── Última homografía válida (para cuadros donde no se detectan kps) ──
    ultima_homografia = None

    num = 0
    print(f"\nProcesando {total_cuadros} cuadros...\n")

    for ruta_label in archivos_label:
        num += 1

        # Leer frame correspondiente del video
        ret, frame = cap.read()
        if not ret:
            print(f"  Fin del video en cuadro {num}")
            break

        nombre_base = os.path.splitext(os.path.basename(ruta_label))[0]

        # ── Leer detecciones SAM3 ─────────────────────────────────────────
        detecciones = leer_detecciones(ruta_label, ancho, alto)

        # Separar por clase
        det_balon = [d for d in detecciones if d[0] == CLASE_BALON]
        det_blanco = [d for d in detecciones if d[0] == CLASE_BLANCO]
        det_verde = [d for d in detecciones if d[0] == CLASE_VERDE]

        # ── Detectar keypoints de la cancha ──────────────────────────────
        kp_results = pitch_model(frame, conf=0.3, verbose=False)[0]

        transformer = None
        n_kp_validos = 0

        if (kp_results.keypoints is not None and
                len(kp_results.keypoints.xy) > 0):

            kp_xy = kp_results.keypoints.xy[0].cpu().numpy()
            kp_conf = kp_results.keypoints.conf[0].cpu().numpy()

            filtro = kp_conf > KP_CONFIANZA_MIN
            n_kp_validos = int(filtro.sum())

            if n_kp_validos >= 4:
                frame_ref = kp_xy[filtro]
                pitch_ref = np.array(PITCH_CONFIG.vertices)[filtro]

                try:
                    transformer = ViewTransformer(
                        source=frame_ref,
                        target=pitch_ref,
                    )
                    ultima_homografia = transformer
                except Exception:
                    transformer = ultima_homografia
            else:
                transformer = ultima_homografia
        else:
            transformer = ultima_homografia

        # ── Dibujar frame anotado ─────────────────────────────────────────
        frame_anotado = frame.copy()
        frame_anotado = dibujar_detecciones_frame(frame_anotado, detecciones)

        if (kp_results.keypoints is not None and
                len(kp_results.keypoints.xy) > 0):
            dibujar_keypoints_frame(
                frame_anotado,
                kp_results.keypoints.xy[0].cpu().numpy(),
                kp_results.keypoints.conf[0].cpu().numpy()
            )

        # ── Proyectar al pitch 2D ────────────────────────────────────────
        pitch_frame = draw_pitch(config=PITCH_CONFIG)
        coords_2d = []

        if transformer is not None and len(detecciones) > 0:
            # Punto de anclaje: parte inferior-central del bbox (los pies)
            pies = np.array([
                [(d[1] + d[3]) / 2, d[4]]  # (xc, y2)
                for d in detecciones
            ], dtype=np.float32)

            try:
                puntos_2d = transformer.transform_points(points=pies)
                coords_2d = puntos_2d.tolist()

                # Filtrar puntos que caen fuera de la cancha (con margen)
                margen = 500
                dentro = (
                    (puntos_2d[:, 0] > -margen) &
                    (puntos_2d[:, 0] < PITCH_CONFIG.length + margen) &
                    (puntos_2d[:, 1] > -margen) &
                    (puntos_2d[:, 1] < PITCH_CONFIG.width + margen)
                )

                # Balón
                idx_balon = [i for i, d in enumerate(detecciones)
                             if d[0] == CLASE_BALON and dentro[i]]
                if idx_balon:
                    pitch_frame = draw_points_on_pitch(
                        config=PITCH_CONFIG,
                        xy=puntos_2d[idx_balon],
                        face_color=COLOR_BALON,
                        edge_color=sv.Color.BLACK,
                        radius=10,
                        pitch=pitch_frame,
                    )

                # Jugadores blancos
                idx_blanco = [i for i, d in enumerate(detecciones)
                              if d[0] == CLASE_BLANCO and dentro[i]]
                if idx_blanco:
                    pitch_frame = draw_points_on_pitch(
                        config=PITCH_CONFIG,
                        xy=puntos_2d[idx_blanco],
                        face_color=COLOR_BLANCO,
                        edge_color=sv.Color.BLACK,
                        radius=16,
                        pitch=pitch_frame,
                    )

                # Jugadores verdes
                idx_verde = [i for i, d in enumerate(detecciones)
                             if d[0] == CLASE_VERDE and dentro[i]]
                if idx_verde:
                    pitch_frame = draw_points_on_pitch(
                        config=PITCH_CONFIG,
                        xy=puntos_2d[idx_verde],
                        face_color=COLOR_VERDE,
                        edge_color=sv.Color.BLACK,
                        radius=16,
                        pitch=pitch_frame,
                    )
            except Exception as e:
                print(f"  [Error proyección: {e}]")
                coords_2d = [(0, 0)] * len(detecciones)
        else:
            coords_2d = [(0, 0)] * len(detecciones)

        # ── Componer imagen side-by-side ──────────────────────────────────
        frame_peq = cv2.resize(frame_anotado, (frame_redim_w, frame_redim_h))
        compuesto = np.zeros((salida_h, salida_w, 3), dtype=np.uint8)
        compuesto[:, :frame_redim_w] = frame_peq
        compuesto[:, frame_redim_w:] = pitch_frame

        escritor.write(compuesto)

        # Guardar PNG
        ruta_img = os.path.join(DIR_FRAMES, f"{nombre_base}.png")
        cv2.imwrite(ruta_img, compuesto)

        # Guardar coordenadas 2D en txt
        ruta_txt = os.path.join(DIR_TXT, f"{nombre_base}.txt")
        guardar_coordenadas_2d(ruta_txt, detecciones, coords_2d)

        print(f"Cuadro {num}/{total_cuadros}  "
              f"kps={n_kp_validos}  "
              f"balon={len(det_balon)}  "
              f"blancos={len(det_blanco)}  "
              f"verdes={len(det_verde)}")

    cap.release()
    escritor.release()

    print(f"\n{'='*60}")
    print(f"Video 2D:    {VIDEO_SALIDA}")
    print(f"Frames PNG:  {DIR_FRAMES}/ ({num} imágenes)")
    print(f"Coords txt:  {DIR_TXT}/ ({num} archivos)")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
