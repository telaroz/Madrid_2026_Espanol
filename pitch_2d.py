"""
pitch_2d.py — Proyección 2D de jugadores sobre la cancha
=========================================================
1. Usa el modelo de detección de jugadores (yolo11n entrenado) para detectar
   balón, portero, jugador y árbitro en cada cuadro de corto_futbol.mp4.
2. Usa el modelo de keypoints de la cancha (yolo11n-pose entrenado) para obtener
   los 32 puntos de referencia y calcular la homografía.
3. Proyecta las posiciones detectadas al plano 2D de la cancha y genera:
   - Una imagen PNG por cuadro guardada en pitch_2d_frames/
   - Un video MP4 con la animación completa.
"""

import os
import cv2
import numpy as np
import supervision as sv
from ultralytics import YOLO
from sports.configs.soccer import SoccerPitchConfiguration
from sports.common.view import ViewTransformer
from sports.annotators.soccer import draw_pitch, draw_points_on_pitch

# ── Configuración ──────────────────────────────────────────────────────────────
VIDEO_ENTRADA = "corto_futbol.mp4"
VIDEO_SALIDA = "pitch_2d.mp4"
DIR_FRAMES = "pitch_2d_frames"

# Modelos entrenados
PITCH_MODEL_PATH = (
    r"C:\Users\telar\OneDrive - DSTI School of Engineering"
    r"\CV_Ticos\runs\pose\football_field_pose3\weights\best.pt"
)
# Se actualizará con la ruta del modelo entrenado de jugadores cuando termine
PLAYER_MODEL_PATH = None  # se busca automáticamente abajo

# IDs de clase del modelo de detección de jugadores (Roboflow football-players-detection)
BALL_ID = 0
GOALKEEPER_ID = 1
PLAYER_ID = 2
REFEREE_ID = 3

# Colores
COLOR_TEAM_1 = sv.Color.from_hex("00BFFF")  # azul claro
COLOR_TEAM_2 = sv.Color.from_hex("FF1493")  # rosa
COLOR_REFEREE = sv.Color.from_hex("FFD700")  # dorado
COLOR_BALL = sv.Color.WHITE

PITCH_CONFIG = SoccerPitchConfiguration()
KEYPOINT_CONFIDENCE = 0.5


# ── Buscar modelo de jugadores entrenado ──────────────────────────────────────
def buscar_modelo_jugadores():
    """Busca el best.pt del entrenamiento football_players_detection."""
    candidatos = [
        # En el directorio de runs por defecto de ultralytics
        os.path.expanduser(
            r"~\OneDrive - DSTI School of Engineering\CV_Ticos\runs\detect"
        ),
        os.path.join(os.path.dirname(__file__), "runs", "detect"),
    ]
    for base in candidatos:
        if not os.path.isdir(base):
            continue
        for carpeta in sorted(os.listdir(base), reverse=True):
            if "football_players" in carpeta:
                ruta = os.path.join(base, carpeta, "weights", "best.pt")
                if os.path.isfile(ruta):
                    return ruta
    return None


# ── Procesamiento principal ───────────────────────────────────────────────────
def main():
    global PLAYER_MODEL_PATH

    # Buscar modelo de jugadores
    if PLAYER_MODEL_PATH is None:
        PLAYER_MODEL_PATH = buscar_modelo_jugadores()
    if PLAYER_MODEL_PATH is None or not os.path.isfile(PLAYER_MODEL_PATH):
        print("Error: no se encontró el modelo de detección de jugadores.")
        print("Ejecuta primero: python modelo_jugadores.py")
        return

    print(f"Modelo de cancha:    {PITCH_MODEL_PATH}")
    print(f"Modelo de jugadores: {PLAYER_MODEL_PATH}")

    # Cargar modelos
    pitch_model = YOLO(PITCH_MODEL_PATH)
    player_model = YOLO(PLAYER_MODEL_PATH)

    # Abrir video
    cap = cv2.VideoCapture(VIDEO_ENTRADA)
    if not cap.isOpened():
        print(f"Error: no se pudo abrir '{VIDEO_ENTRADA}'.")
        return

    total_cuadros = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    print(f"Video: {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
          f"{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))} "
          f"@ {fps:.1f} FPS, {total_cuadros} cuadros")

    os.makedirs(DIR_FRAMES, exist_ok=True)

    # Generar un cuadro de pitch para saber sus dimensiones
    pitch_ejemplo = draw_pitch(config=PITCH_CONFIG)
    pitch_h, pitch_w = pitch_ejemplo.shape[:2]

    # Escritor de video
    codec = cv2.VideoWriter_fourcc(*"mp4v")
    escritor = cv2.VideoWriter(VIDEO_SALIDA, codec, fps, (pitch_w, pitch_h))

    tracker = sv.ByteTrack()
    tracker.reset()

    num = 0
    print(f"\nProcesando {total_cuadros} cuadros...\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        num += 1

        # ── Detectar jugadores ────────────────────────────────────────────
        det_results = player_model(frame, conf=0.3, verbose=False)[0]
        detections = sv.Detections.from_ultralytics(det_results)

        if len(detections) == 0:
            # Cuadro sin detecciones: pitch vacío
            pitch_frame = draw_pitch(config=PITCH_CONFIG)
            escritor.write(pitch_frame)
            ruta_img = os.path.join(DIR_FRAMES, f"cuadro_{num:06d}.png")
            cv2.imwrite(ruta_img, pitch_frame)
            print(f"Cuadro {num}/{total_cuadros}  (sin detecciones)")
            continue

        ball_detections = detections[detections.class_id == BALL_ID]
        ball_detections.xyxy = sv.pad_boxes(xyxy=ball_detections.xyxy, px=10)

        all_det = detections[detections.class_id != BALL_ID]
        all_det = all_det.with_nms(threshold=0.5, class_agnostic=True)
        all_det = tracker.update_with_detections(detections=all_det)

        goalkeepers_det = all_det[all_det.class_id == GOALKEEPER_ID]
        players_det = all_det[all_det.class_id == PLAYER_ID]
        referees_det = all_det[all_det.class_id == REFEREE_ID]

        # ── Detectar keypoints de cancha ──────────────────────────────────
        kp_results = pitch_model(frame, conf=0.3, verbose=False)[0]

        if kp_results.keypoints is None or len(kp_results.keypoints.xy) == 0:
            pitch_frame = draw_pitch(config=PITCH_CONFIG)
            escritor.write(pitch_frame)
            ruta_img = os.path.join(DIR_FRAMES, f"cuadro_{num:06d}.png")
            cv2.imwrite(ruta_img, pitch_frame)
            print(f"Cuadro {num}/{total_cuadros}  (sin keypoints de cancha)")
            continue

        kp_xy = kp_results.keypoints.xy[0].cpu().numpy()    # (32, 2)
        kp_conf = kp_results.keypoints.conf[0].cpu().numpy()  # (32,)

        filtro = kp_conf > KEYPOINT_CONFIDENCE
        if filtro.sum() < 4:
            pitch_frame = draw_pitch(config=PITCH_CONFIG)
            escritor.write(pitch_frame)
            ruta_img = os.path.join(DIR_FRAMES, f"cuadro_{num:06d}.png")
            cv2.imwrite(ruta_img, pitch_frame)
            print(f"Cuadro {num}/{total_cuadros}  (pocos keypoints: {filtro.sum()})")
            continue

        frame_ref_pts = kp_xy[filtro]
        pitch_ref_pts = np.array(PITCH_CONFIG.vertices)[filtro]

        # Calcular homografía
        transformer = ViewTransformer(
            source=frame_ref_pts,
            target=pitch_ref_pts,
        )

        # ── Proyectar posiciones al plano 2D ─────────────────────────────
        pitch_frame = draw_pitch(config=PITCH_CONFIG)

        # Balón
        if len(ball_detections) > 0:
            ball_xy = ball_detections.get_anchors_coordinates(
                sv.Position.BOTTOM_CENTER)
            pitch_ball_xy = transformer.transform_points(points=ball_xy)
            pitch_frame = draw_points_on_pitch(
                config=PITCH_CONFIG,
                xy=pitch_ball_xy,
                face_color=COLOR_BALL,
                edge_color=sv.Color.BLACK,
                radius=10,
                pitch=pitch_frame,
            )

        # Jugadores (equipo genérico sin clasificar por equipo por ahora)
        if len(players_det) > 0:
            players_xy = players_det.get_anchors_coordinates(
                sv.Position.BOTTOM_CENTER)
            pitch_players_xy = transformer.transform_points(points=players_xy)
            pitch_frame = draw_points_on_pitch(
                config=PITCH_CONFIG,
                xy=pitch_players_xy,
                face_color=COLOR_TEAM_1,
                edge_color=sv.Color.BLACK,
                radius=16,
                pitch=pitch_frame,
            )

        # Porteros
        if len(goalkeepers_det) > 0:
            gk_xy = goalkeepers_det.get_anchors_coordinates(
                sv.Position.BOTTOM_CENTER)
            pitch_gk_xy = transformer.transform_points(points=gk_xy)
            pitch_frame = draw_points_on_pitch(
                config=PITCH_CONFIG,
                xy=pitch_gk_xy,
                face_color=COLOR_TEAM_2,
                edge_color=sv.Color.BLACK,
                radius=16,
                pitch=pitch_frame,
            )

        # Árbitros
        if len(referees_det) > 0:
            ref_xy = referees_det.get_anchors_coordinates(
                sv.Position.BOTTOM_CENTER)
            pitch_ref_xy = transformer.transform_points(points=ref_xy)
            pitch_frame = draw_points_on_pitch(
                config=PITCH_CONFIG,
                xy=pitch_ref_xy,
                face_color=COLOR_REFEREE,
                edge_color=sv.Color.BLACK,
                radius=16,
                pitch=pitch_frame,
            )

        # Guardar cuadro
        escritor.write(pitch_frame)
        ruta_img = os.path.join(DIR_FRAMES, f"cuadro_{num:06d}.png")
        cv2.imwrite(ruta_img, pitch_frame)

        n_jug = len(players_det)
        n_gk = len(goalkeepers_det)
        n_ref = len(referees_det)
        n_ball = len(ball_detections)
        print(f"Cuadro {num}/{total_cuadros}  "
              f"jugadores={n_jug} porteros={n_gk} "
              f"árbitros={n_ref} balón={n_ball} "
              f"keypoints={filtro.sum()}")

    cap.release()
    escritor.release()

    print(f"\n{'='*60}")
    print(f"Video 2D guardado en: {VIDEO_SALIDA}")
    print(f"Frames individuales en: {DIR_FRAMES}/ ({num} imágenes)")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
