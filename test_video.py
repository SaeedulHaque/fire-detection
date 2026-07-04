from ultralytics import YOLO
import cv2

# Load the trained model (on CPU by default)
model = YOLO("fire_smoke_detector.pt")  # Replace with the correct path

class_names = {
    0: 'Fire', 1: 'Smoke'
}
# Load a local video
video_path = "test_fire_video_low.mp4"  # Replace with your video filename
cap = cv2.VideoCapture(0)

# Set up video writer to save the output
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter("smoke_fire_output_detected.mp4", fourcc, cap.get(5), (int(cap.get(3)), int(cap.get(4))))

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Run fire detection
    results = model(frame, conf=0.2, iou=0.4, device='cpu')  # Use 'cuda' for GPU
    annotated_frame = results[0].plot()
    
    # Save output
    out.write(annotated_frame)

    # Optional: view live
    cv2.imshow("Fire Detection", annotated_frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
out.release()
cv2.destroyAllWindows()
