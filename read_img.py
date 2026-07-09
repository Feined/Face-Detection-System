import cv2
import pickle
import numpy as np
import os

os.makedirs('data',exist_ok=True)
vid = cv2.VideoCapture(0)
face_detected = cv2.CascadeClassifier('data/haarcascade_frontalface_default.xml')

faces_data = []
i = 0
name = input("Enter your Name")

while True:
    re,frm = vid.read()

    gray = cv2.cvtColor(frm,cv2.COLOR_BGR2GRAY)

    faces = face_detected.detectMultiScale(gray,1.3,5)

    for (x,y,w,h) in faces:
        crp_img = frm[y:y+h,x:x+w,:]
        resized = cv2.resize(crp_img,(50,50))
        if len(faces_data)<=100 and i%10==0:
            faces_data.append(resized)
        i+=1
        cv2.putText(frm,str(len(faces_data)),(50,50),cv2.FONT_HERSHEY_COMPLEX,2,(0,0,255),2)
        cv2.rectangle(frm,(x,y),(x+w,y+h),(50,50,255),2)
    cv2.imshow('Image',frm)
    if (cv2.waitKey(1) and 0xFF == ord('q')) or (len(faces_data)==100):
        break

vid.release()
cv2.destroyAllWindows()

faces_data = np.asarray(faces_data)
faces_data = faces_data.reshape(100,-1)

names_path = "data/names.pkl"
if os.path.exists(names_path):
    with open(names_path, "rb") as f:
        names = pickle.load(f)
else:
    names = []
names.extend([name] * 100)
with open(names_path, "wb") as f:
    pickle.dump(names, f)

faces_path = "data/faces_data.pkl"
if os.path.exists(faces_path):
    with open(faces_path, "rb") as f:
        faces = pickle.load(f)
    faces = np.vstack((faces, faces_data))
else:
    faces = faces_data
with open(faces_path, "wb") as f:
    pickle.dump(faces, f)
print("Face data saved successfully!")
