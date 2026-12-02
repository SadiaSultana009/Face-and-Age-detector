import cv2

face = cv2.imread("face_crop.jpg")
 if face is None:
    raise SystemExit("Could not open face_crop.jpg.")

model = cv2.dnn.readNet("age_net.caffemodel", "age_deploy.prototxt")
age_ranges = ["0–2", "4–6", "8–12", "15–20", "25–32", "38–43", "48–53", "60–100"]

blob = cv2.dnn.blobFromImage(  
                              face,
                              size=(227, 227),
                              mean=(78.426, 87.769, 114.896),
                              swapRB=False,
                              )


model.setInput(blob)
scores = model.forward()[0]
print("Estimated age range:", age_ranges[scores.argmax()])