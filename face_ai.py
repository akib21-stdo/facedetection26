import cv2
from deepface import DeepFace

print("AI Face Detection Start Hocche...")

# Camera Start
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Camera open hocche na!")
    exit()

while True:

    success, frame = cap.read()

    if not success:
        break

    try:

        # AI Analysis
        result = DeepFace.analyze(
            frame,
            actions=['gender', 'emotion'],
            enforce_detection=False
        )

        # Data
        gender = result[0]['dominant_gender']
        emotion = result[0]['dominant_emotion']

        # Face Box
        face = result[0]['region']

        x = face['x']
        y = face['y']
        w = face['w']
        h = face['h']

        # Rectangle
        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

        # Text
        text = f"{gender} | {emotion}"

        cv2.putText(
            frame,
            text,
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

    except Exception as e:
        print("Face detect hocche na")

    # Show
    cv2.imshow("AI Face Detector", frame)

    # Quit
    key = cv2.waitKey(1)

    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()