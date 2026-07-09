from sklearn.neighbors import KNeighborsClassifier
import cv2
import pickle


vid = cv2.VideoCapture(0)
face_detected = cv2.CascadeClassifier('data/haarcascade_frontalface_default.xml')

with open('data/names.pkl','rb') as file:
    LABEL = pickle.load(file)
with open('data/faces_data.pkl','rb') as f:
    FACES= pickle.load(f)

knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(FACES,LABEL)

while True:
    re,frm = vid.read()
    gray = cv2.cvtColor(frm,cv2.COLOR_BGR2GRAY)
    faces = face_detected.detectMultiScale(gray,1.3,5)
    for (x,y,w,h) in faces:
        crp_img = frm[y:y+h,x:x+w,:]
        resized = cv2.resize(crp_img,(50,50)).flatten().reshape(1,-1)
        output = knn.predict(resized)
        cv2.putText(frm,str(output[0]),(x,y-10),cv2.FONT_HERSHEY_COMPLEX,1,(255,255,255),2)
        cv2.rectangle(frm,(x,y),(x+w,y+h),(0,255,0),2)
    cv2.imshow('Image',frm)
    if (cv2.waitKey(1) & 0xFF == ord('q')):
        break

vid.release()
cv2.destroyAllWindows()
