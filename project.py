import numpy as np
import cv2
import mediapipe as mp

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
  static_image_mode=False,
  max_num_hands=1,
  min_detection_confidence=0.5,
  min_tracking_confidence=0.5,
  )

cap = cv2.VideoCapture(0)

canvas = np.ones((480,640,3), dtype=np.uint8) * 255

# Format: (x_min, y_min, x_max, y_max)
areas = [
    (0, 0, 100, 100),      # area 1
    (120, 0, 220, 100),    # area 2
    (240, 0, 340, 100),    # area 3
    (360, 0, 460, 100)     # area 4
]

colors = [
    (0,255,0),    # hijau
    (255,0,0),    # merah
    (0,0,255),    # biru
    (255,255,0),  # kuning
]

current_color = colors[0]
permanent = False

with mp_hands.Hands(min_detection_confidence=0.7,
                    min_tracking_confidence=0.5) as hands:
    prev_x, prev_y = None, None
    
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        frame = cv2.flip(frame, 1)
        frame = cv2.resize(frame, (640, 480))

        h, w, _ = frame.shape

        
        overlay = frame.copy()

        
        for (area, color) in zip(areas, colors):
            x1, y1, x2, y2 = area
            cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)

        
        opacity = 0.3
        frame = cv2.addWeighted(overlay, opacity, frame, 1-opacity, 0)
        
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(frame_rgb)

        if result.multi_hand_landmarks:
            for handLms in result.multi_hand_landmarks:
                mp_drawing.draw_landmarks(
                    frame,
                    handLms,
                    mp_hands.HAND_CONNECTIONS
                    )
                
                x1, y1 = int(handLms.landmark[8].x*w), int(handLms.landmark[8].y*h)
                x2, y2 = int(handLms.landmark[4].x*w), int(handLms.landmark[4].y*h)

                distance = ((x2 - x1)**2 + (y2 - y1)**2)**0.5

            if distance > 40:
                for i, (x_min,y_min,x_max,y_max) in enumerate(areas):
                    if not permanent and (x_min < x1 < x_max and y_min < y1 < y_max):
                        current_color = colors[i]
                        text = f"warna + {current_color}"
                        permanent = True
                        
                        
                    
                    if prev_x is not None and prev_y is not None:
                         cv2.line(canvas, (prev_x, prev_y), (x1, y1), current_color, 5)
                         cv2.putText(frame, 'menggambar', (50,150), cv2.FONT_HERSHEY_SIMPLEX, 
                        2, (0,0,255), 5)

                    prev_x, prev_y = x1, y1

                    cv2.circle(frame,(x1,y1),10,(255,0,255),5)

            else:
                prev_x, prev_y = None, None
                permanent = False
                                
        combined = cv2.addWeighted(frame, 0.5, canvas, 0.5, 0)
        cv2.imshow('air canvas', combined)
        cv2.imshow('air canvas', canvas)
        cv2.imshow('webcam', frame)

        if cv2.waitKey(1) & 0xff == ord('q'):
            break
        
cv2.imshow('air canvas', frame)
cap.release()
cv2.destroyAllWindows()
