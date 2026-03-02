import cv2
from ultralytics import YOLO
import os

def main():
    video_entrada = 'corto_futbol.mp4'
    video_salida = 'corto_futbol_resultado.mp4'

    # Verificar si el video de entrada existe
    if not os.path.exists(video_entrada):
        print(f"Error: No se encontró el archivo '{video_entrada}'. Asegúrate de que esté en la misma carpeta.")
        return

    # Cargar el modelo de detección de objetos de YOLOv8
    # yolov8n.pt es el modelo nano, rápido y suficientemente preciso para este caso
    modelo = YOLO('yolo11x.pt')

    # Abrir el video
    cap = cv2.VideoCapture(video_entrada)

    # Obtener propiedades del video para el archivo de salida
    ancho = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    alto = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))

    # Configurar el escritor de video
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(video_salida, fourcc, fps, (ancho, alto))

    print(f"Procesando el video '{video_entrada}'...")

    while cap.isOpened():
        exito, frame = cap.read()
        if not exito:
            break

        # Ejecutar inferencia. 
        # classes=[0, 32] filtra para detectar solo:
        # 0: person (persona)
        # 32: sports ball (balón deportivo)
        resultados = modelo(frame, classes=[0, 32], verbose=False)

        # Dibujar las cajas delimitadoras y etiquetas en el frame
        frame_anotado = resultados[0].plot()

        # Escribir el frame procesado en el video de salida
        out.write(frame_anotado)

        # Opcional: Mostrar el video en tiempo real mientras se procesa
        cv2.imshow('Deteccion de Futbol', frame_anotado)
        
        # Presionar 'q' para interrumpir el proceso
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("Proceso interrumpido por el usuario.")
            break

    # Liberar recursos
    cap.release()
    out.release()
    cv2.destroyAllWindows()

    print(f"Procesamiento completado. El video resultante se guardó como '{video_salida}'.")

if __name__ == '__main__':
    main()
