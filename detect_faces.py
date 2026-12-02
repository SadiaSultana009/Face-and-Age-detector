import cv2

image = cv2.imread("photo.jpg")
print(image.shape)

model_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
detector = cv2.CascadeClassifier(model_path)

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
faces = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=7, minSize= (100,100))

print("Faces found:", len(faces))
print("Face coordinates:", faces)

for x,y,width,height in faces:
    top_left = (x,y)
    face_crop = image[y:y + height, x:x + width]
    cv2.imwrite("face_crop.jpg", face_crop)
    bottom_right = (x + width, y + height)
    cv2.rectangle(image, top_left, bottom_right,(0,255,0),5)

cv2.imwrite("detected.jpg", image)