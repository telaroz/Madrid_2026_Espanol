import cv2
import math
from ultralytics import YOLO

def calcular_angulo(a, b, c):
    """
    Calcula el ángulo entre tres puntos: a (cadera), b (rodilla), c (tobillo).
    """
    # math.atan2(y, x)
    radianes = math.atan2(c[1] - b[1], c[0] - b[0]) - math.atan2(a[1] - b[1], a[0] - b[0])
    angulo = math.degrees(radianes)
    angulo = abs(angulo)
    
    # El ángulo no debe ser mayor a 180 grados
    if angulo > 180.0:
        angulo = 360.0 - angulo
        
    return angulo

def main():
    # Cargar el modelo de pose de YOLOv8 (se descargará automáticamente la primera vez)
    modelo = YOLO('yolov8x-pose.pt')

    # Iniciar la captura de video (0 es la cámara web por defecto)
    cap = cv2.VideoCapture(0)

    # Variables para el conteo
    contador_sentadillas = 0
    contador_profundas = 0
    
    # Variables de estado
    estado = "de_pie" # Puede ser "de_pie" o "bajando"
    angulo_minimo = 180.0 # Para registrar qué tanto bajó la persona en la repetición actual

    while cap.isOpened():
        exito, frame = cap.read()
        if not exito:
            print("No se pudo acceder a la cámara.")
            break

        # Ejecutar inferencia con YOLO
        resultados = modelo(frame, verbose=False)
        
        # Dibujar los puntos clave y el esqueleto en el frame
        frame_anotado = resultados[0].plot()

        # Extraer los puntos clave
        keypoints = resultados[0].keypoints
        
        if keypoints is not None and len(keypoints.xy) > 0 and len(keypoints.xy[0]) > 16:
            kp = keypoints.xy[0]
            
            # Índices en COCO: 11 (cadera izq), 13 (rodilla izq), 15 (tobillo izq)
            # Índices en COCO: 12 (cadera der), 14 (rodilla der), 16 (tobillo der)
            cadera = kp[11].tolist()
            rodilla = kp[13].tolist()
            tobillo = kp[15].tolist()

            # Si la pierna izquierda no se detecta bien, intentamos con la derecha
            if cadera[0] == 0 or rodilla[0] == 0 or tobillo[0] == 0:
                cadera = kp[12].tolist()
                rodilla = kp[14].tolist()
                tobillo = kp[16].tolist()

            # Si logramos obtener los 3 puntos
            if cadera[0] != 0 and rodilla[0] != 0 and tobillo[0] != 0:
                angulo = calcular_angulo(cadera, rodilla, tobillo)
                
                # Mostrar el ángulo en la pantalla cerca de la rodilla
                cv2.putText(frame_anotado, str(int(angulo)), 
                            (int(rodilla[0]), int(rodilla[1])), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2, cv2.LINE_AA)

                # Lógica de la máquina de estados para contar
                if angulo < 140: # La persona empezó a flexionar
                    estado = "bajando"
                    # Actualizamos el ángulo más bajo alcanzado en esta repetición
                    if angulo < angulo_minimo:
                        angulo_minimo = angulo
                        
                elif angulo > 160 and estado == "bajando": # La persona volvió a subir
                    # Evaluamos qué tipo de sentadilla fue basándonos en el punto más bajo
                    if angulo_minimo < 86:
                        contador_profundas += 1
                        print("¡Sentadilla Profunda!")
                    elif 86 <= angulo_minimo <= 90:
                        contador_sentadillas += 1
                        print("¡Sentadilla Normal!")
                    
                    # Reiniciamos el estado para la siguiente repetición
                    estado = "de_pie"
                    angulo_minimo = 180.0

        # Mostrar los contadores en la pantalla
        cv2.putText(frame_anotado, f'Sentadillas: {contador_sentadillas}', (20, 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3, cv2.LINE_AA)
        cv2.putText(frame_anotado, f'Profundas: {contador_profundas}', (20, 100), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3, cv2.LINE_AA)

        # Mostrar el video
        cv2.imshow('Contador de Sentadillas YOLOv8', frame_anotado)

        # Presionar 'q' para salir
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
