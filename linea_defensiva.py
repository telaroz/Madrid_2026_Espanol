"""
linea_defensiva.py — Detecta la línea defensiva del equipo verde
=================================================================
Algoritmo:
  1. Ordena jugadores verdes por x_2d descendente (los más a la derecha primero).
  2. Toma los 3 más a la derecha → mide distancia con el 4.º jugador.
     Toma los 4 más a la derecha → mide distancia con el 5.º jugador.
     Toma los 5 más a la derecha → mide distancia con el 6.º jugador.
  3. El máximo gap determina cuántos jugadores forman la línea defensiva.
  4. Dibuja la línea defensiva sobre el video proyeccion_2d.mp4 → nuevo video.
"""

import os
import glob
import cv2
import numpy as np

# ── Rutas ──────────────────────────────────────────────────────────────────────
DIR_BASE = os.path.dirname(os.path.abspath(__file__))

VIDEO_ENTRADA = os.path.join(DIR_BASE, "proyeccion_2d.mp4")
DIR_TXT = os.path.join(DIR_BASE, "proyeccion_2d_txt")
VIDEO_SALIDA = os.path.join(DIR_BASE, "linea_defensiva.mp4")

# ── Parámetros de la cancha (deben coincidir con proyeccion_2d.py) ─────────
PITCH_LENGTH = 12000
PITCH_WIDTH = 7000
PITCH_SCALE = 0.1
PITCH_PADDING = 50

# Calcular dimensiones del pitch dibujado
PITCH_IMG_W = int(PITCH_LENGTH * PITCH_SCALE) + 2 * PITCH_PADDING  # 1300
PITCH_IMG_H = int(PITCH_WIDTH * PITCH_SCALE) + 2 * PITCH_PADDING   # 800

# Colores (BGR)
COLOR_LINEA_DEF = (0, 0, 255)     # rojo — línea defensiva
COLOR_TEXTO = (255, 255, 255)     # blanco
COLOR_FONDO_TEXTO = (0, 0, 180)   # rojo oscuro — fondo del texto


def leer_coords_verdes(ruta_txt):
    """Lee las coordenadas 2D de los jugadores verdes de un .txt de proyeccion_2d_txt."""
    verdes = []
    if not os.path.isfile(ruta_txt):
        return verdes
    with open(ruta_txt, "r", encoding="utf-8") as f:
        for linea in f:
            linea = linea.strip()
            if not linea or linea.startswith("#"):
                continue
            partes = linea.split()
            if len(partes) < 4:
                continue
            cls_id = int(partes[0])
            if cls_id != 2:  # solo jugador_verde
                continue
            x_2d = float(partes[2])
            y_2d = float(partes[3])
            # Filtrar puntos fuera de la cancha
            if -500 < x_2d < PITCH_LENGTH + 500 and -500 < y_2d < PITCH_WIDTH + 500:
                verdes.append((x_2d, y_2d))
    return verdes


def detectar_linea_defensiva(verdes_xy):
    """
    Detecta cuántos jugadores forman la línea defensiva.
    Retorna (n_defensores, indices_defensores, gaps).
    """
    if len(verdes_xy) < 4:
        return len(verdes_xy), list(range(len(verdes_xy))), {}

    # Ordenar por x descendente (más a la derecha primero)
    orden = sorted(range(len(verdes_xy)), key=lambda i: verdes_xy[i][0], reverse=True)
    xs_ord = [verdes_xy[i][0] for i in orden]

    gaps = {}

    # gap al tomar 3: distancia entre el 3.º y el 4.º (índices 2 y 3)
    if len(xs_ord) >= 4:
        gaps[3] = xs_ord[2] - xs_ord[3]

    # gap al tomar 4: distancia entre el 4.º y el 5.º (índices 3 y 4)
    if len(xs_ord) >= 5:
        gaps[4] = xs_ord[3] - xs_ord[4]

    # gap al tomar 5: distancia entre el 5.º y el 6.º (índices 4 y 5)
    if len(xs_ord) >= 6:
        gaps[5] = xs_ord[4] - xs_ord[5]

    if not gaps:
        return len(verdes_xy), [orden[i] for i in range(len(verdes_xy))], gaps

    # El máximo gap indica dónde termina la línea defensiva
    n_def = max(gaps, key=gaps.get)
    indices_def = [orden[i] for i in range(n_def)]

    return n_def, indices_def, gaps


def pitch_a_pixel(x_2d, y_2d, offset_x):
    """Convierte coordenadas de cancha a píxeles en el video compuesto."""
    px = offset_x + x_2d * PITCH_SCALE + PITCH_PADDING
    py = y_2d * PITCH_SCALE + PITCH_PADDING
    return int(px), int(py)


def main():
    # ── Verificar archivos ────────────────────────────────────────────────
    if not os.path.isfile(VIDEO_ENTRADA):
        print(f"Error: no se encontró '{VIDEO_ENTRADA}'")
        return
    if not os.path.isdir(DIR_TXT):
        print(f"Error: no se encontró '{DIR_TXT}'")
        return

    # ── Abrir video ───────────────────────────────────────────────────────
    cap = cv2.VideoCapture(VIDEO_ENTRADA)
    if not cap.isOpened():
        print(f"Error: no se pudo abrir '{VIDEO_ENTRADA}'")
        return

    total_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    total_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_cuadros = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # El pitch empieza después del frame redimensionado
    pitch_offset_x = total_w - PITCH_IMG_W

    print(f"Video entrada: {total_w}x{total_h} @ {fps:.1f} FPS, {total_cuadros} cuadros")
    print(f"Pitch offset X: {pitch_offset_x}")

    # ── Listar archivos txt ───────────────────────────────────────────────
    archivos_txt = sorted(glob.glob(os.path.join(DIR_TXT, "cuadro_*.txt")))
    print(f"Archivos coordenadas: {len(archivos_txt)}")

    # ── Escritor de video ─────────────────────────────────────────────────
    codec = cv2.VideoWriter_fourcc(*"mp4v")
    escritor = cv2.VideoWriter(VIDEO_SALIDA, codec, fps, (total_w, total_h))

    num = 0
    print(f"\nProcesando {min(total_cuadros, len(archivos_txt))} cuadros...\n")

    for ruta_txt in archivos_txt:
        num += 1

        ret, frame = cap.read()
        if not ret:
            break

        # ── Leer coordenadas verdes ───────────────────────────────────────
        verdes_xy = leer_coords_verdes(ruta_txt)

        n_def = 0
        gaps = {}

        if len(verdes_xy) >= 4:
            n_def, idx_def, gaps = detectar_linea_defensiva(verdes_xy)

            # ── Dibujar la línea defensiva en el pitch ────────────────────
            # Obtener los jugadores de la línea defensiva
            defensores = [verdes_xy[i] for i in idx_def]

            # Ordenar defensores por y para dibujar la línea
            defensores_ord = sorted(defensores, key=lambda p: p[1])

            # Dibujar línea defensiva (conectar los defensores)
            if len(defensores_ord) >= 2:
                # Usar la x promedio de los defensores para la línea vertical
                x_prom = np.mean([d[0] for d in defensores_ord])

                # Línea vertical en la posición promedio x
                y_min = min(d[1] for d in defensores_ord) - 300
                y_max = max(d[1] for d in defensores_ord) + 300
                y_min = max(y_min, -200)
                y_max = min(y_max, PITCH_WIDTH + 200)

                pt1 = pitch_a_pixel(x_prom, y_min, pitch_offset_x)
                pt2 = pitch_a_pixel(x_prom, y_max, pitch_offset_x)
                cv2.line(frame, pt1, pt2, COLOR_LINEA_DEF, 3, cv2.LINE_AA)

                # Dibujar círculos alrededor de los defensores
                for dx, dy in defensores_ord:
                    px, py = pitch_a_pixel(dx, dy, pitch_offset_x)
                    cv2.circle(frame, (px, py), 22, COLOR_LINEA_DEF, 2, cv2.LINE_AA)

            # ── Texto informativo ─────────────────────────────────────────
            gaps_str = "  ".join(
                [f"gap({k})={v:.0f}" for k, v in sorted(gaps.items())]
            )
            texto_linea = f"Linea defensiva: {n_def} jugadores"

            # Posición del texto en el pitch (arriba a la derecha del pitch)
            tx = pitch_offset_x + 10
            ty = 30

            # Fondo
            (tw1, th1), _ = cv2.getTextSize(texto_linea, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            (tw2, th2), _ = cv2.getTextSize(gaps_str, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            max_tw = max(tw1, tw2)
            cv2.rectangle(frame, (tx - 5, ty - th1 - 5),
                          (tx + max_tw + 10, ty + th2 + 30), COLOR_FONDO_TEXTO, -1)

            cv2.putText(frame, texto_linea, (tx, ty),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLOR_TEXTO, 2, cv2.LINE_AA)
            cv2.putText(frame, gaps_str, (tx, ty + th1 + 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)

        else:
            # Pocos jugadores verdes para analizar
            tx = pitch_offset_x + 10
            ty = 30
            cv2.putText(frame, f"Verdes: {len(verdes_xy)} (insuf.)", (tx, ty),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_TEXTO, 2, cv2.LINE_AA)

        escritor.write(frame)

        print(f"Cuadro {num}/{len(archivos_txt)}  "
              f"verdes={len(verdes_xy)}  "
              f"defensores={n_def}  "
              f"gaps={gaps}")

    cap.release()
    escritor.release()

    print(f"\n{'='*60}")
    print(f"Video con línea defensiva: {VIDEO_SALIDA}")
    print(f"Cuadros procesados: {num}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
