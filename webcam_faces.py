import cv2

model_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
detector = cv2.CascadeClassifier(model_path)
age_model = cv2.dnn.readNet("age_net.caffemodel", "age_deploy.prototxt")
age_ranges = ["0-2", "4-6", "8-12", "15-20", "25-32", "38-43", "48-53", "60-100"]

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    raise SystemExit("Could not open the webcam.")
try:
    while True:
        success,frame = camera.read()
        if not success:
            print("Could not read a frame.")
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
        for x, y, width, height in faces:
            face_crop = frame[y:y + height, x:x + width]
            blob = cv2.dnn.blobFromImage(
                face_crop, size=(227, 227), mean=(78.426, 87.769, 114.896)
            )
            age_model.setInput(blob)
            scores = age_model.forward()[0]
            age = age_ranges[scores.argmax()]

            cv2.rectangle(frame, (x, y), (x + width, y + height), (0, 255, 0), 3)
            cv2.putText(
                frame, f"Age: {age}", (x, max(25, y - 10)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2,
            )

        
        cv2.imshow("Webcam", frame)


        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
finally:
    camera.release()
    cv2.destroyAllWindows()