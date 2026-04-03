import cv2
from ultralytics import YOLO

# Load a COCO-pretrained YOLO11n model
model = YOLO("yolo11n.pt")

# Open video file (can also use 0 for webcam)
cap = cv2.VideoCapture("traffic_video.mp4")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break  # Exit loop if video ends or can't read frame

    # Run YOLO inference on the frame
    results = model(frame)

    # Get annotated frame
    annotated_frame = results[0].plot()

    # Show the frame
    cv2.imshow("YOLO Detection", annotated_frame)

    # Exit if "q" is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()