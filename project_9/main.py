"""webcam ile insan yuzu duygu tanima"""


import cv2 

import mediapipe as mp

import numpy as np

#mediapipe ile facemesh modulunubaslat 

mp_face_mesh = mp.solutions.face_mesh

face_mesh=mp_face_mesh.FaceMesh(static_image_mode =False,
                                max_num_faces = 1,
                                refine_landmarks = True,
                                min_detection_confidence = 0.5,
                                min_tracking_confidence = 0.5
                                )
#opencv ile kamera baslat

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Kamera açılamadı!")


#yuz meshinden onemli landmark indexlerini al

LEFT_EYE = [159,145]#ust ve alt goz kapagı

MOUTH = [13,14]#ust alt dudak 

MOUTH_LEFT_RIGHT = [61,291]#dudagınsolu ve sagı


LEFT_BROW = [65,158] #kas ile goz arası

#goz acikligi ile agiz acikligi metriklerine gore duygu belirleme




def detect_emotion(landmarks,image_width,image_height):
    def get_point(index):
        lm = landmarks[index]
        return np.array([int(lm.x*image_width), int(lm.y*image_height)])

    #kas ve goz noktalari (sol taraf)
    brow_point = get_point(65)
    eye_point = get_point(159)
    brow_lift = np.linalg.norm(brow_point - eye_point)
    
    #dudak sol sag noktalari
    mouth_left = get_point(61)
    mouth_right = get_point(291)
    mouth_width = np.linalg.norm(mouth_left-mouth_right)
    
    if brow_lift > 25:
        return "saskin"
    elif mouth_width > 60:
        return "mutlu"
    else:
        return "Notr"
    
while True:
    success,frame = cap.read()
    if not success:
        break
    #goruntuyu rgbye cevir bunu mediapipe icin yapiyoruz
    
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb_frame)
    
    #ekran boyutlari 
    
    h,w,_ = frame.shape
    
    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            
            #duyguyu tespit et 
            
            emotion = detect_emotion(face_landmarks.landmark,w,h)
            
            #ekrana yaz
            
            cv2.putText(frame,f"Duygu : {emotion}",(30,50),cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,255),2)
            # yuz mesh noktalarini cizdir
            
            mp.solutions.drawing_utils.draw_landmarks(
                frame,
                face_landmarks,
                mp_face_mesh.FACEMESH_TESSELATION,
                landmark_drawing_spec = None,
                connection_drawing_spec = mp.solutions.drawing_utils.DrawingSpec(color = (0,255,0),thickness = 1)
            )
            
    cv2.imshow("Canli mimik ve duygu takibi",frame)
    if cv2.waitKey(10) & 0xFF == ord('q'):
        break


cap.release()
cv2.destroyAllWindows()



#uyku tespiti ve alar ayrıcaekstra duygu ekle






