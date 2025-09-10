import numpy as np
import cv2
import mediapipe as mp

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

canvas = np.ones((480, 640, 3), dtype=np.uint8) * 255

color = (230, 39, 39)
permanent = False

hands = mp_hands.Hands(
  static_image_mode=False,
  max_num_hands=2,
  min_detection_confidence=0.5,
  min_tracking_confidence=0.5,
  )

cap = cv2.VideoCapture(0)

with mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.7) as hands:
  prev_x, prev_y = None, None

  while cap.isOpened():
    success, frame = cap.read()

    if not success:
      break
    
    frame = cv2.flip(frame,1)
    frame = cv2.resize(frame, (640, 480))

    h, w, _ = frame.shape

    x_min, y_min = 0,0
    x_max, y_max = 90, 90
    overlay = frame.copy()
    cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (0,225,0), -1)
    
    
    opacity = 0.3
    frame = cv2.addWeighted(overlay,opacity , frame, 1-opacity, 0)

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(frame_rgb)


    if result.multi_hand_landmarks:
      for handLms in result.multi_hand_landmarks:
          mp_drawing.draw_landmarks(
            frame,
              handLms,
              mp_hands.HAND_CONNECTIONS)

          x1, y1 = int(handLms.landmark[8].x * w), int(handLms.landmark[8].y * h)
          x2, y2 = int(handLms.landmark[4].x * w), int(handLms.landmark[4].y * h)

          distance = ((x2 - x1)**2 + (y2 - y1)**2)**0.5
          
          if distance > 40:
            
            if not permanent and (x_min < x1 < x_max and y_min < y1 < y_max):
              color = (0,255,0)
              permanent = True  

          
            if prev_x is not None and prev_y is not None:
              cv2.line(canvas, (prev_x, prev_y), (x1, y1), color, 5)
            

            prev_x, prev_y = x1, y1

            cv2.circle(frame,(x1,y1),10,(255,0,255), 5)
          
          else:
            prev_x, prev_y = None, None

    combined = cv2.addWeighted(frame, 0.5, canvas, 0.5, 0)           
    cv2.imshow('Air Canvas', combined)    
    cv2.imshow('Air Canvas', canvas)
    cv2.imshow('Webcam', frame)
    
    if  cv2.waitKey(1) & 0xff == ord('q'):
      break

cv2.imshow('Air Canvas', frame)
cap.release()
cv2.destroyAllWindows()