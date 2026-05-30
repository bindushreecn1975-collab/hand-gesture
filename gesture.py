import cv2
import mediapipe as mp
import numpy as np

# Webcam
cap = cv2.VideoCapture(0)

# Create drawing canvas
canvas = np.zeros((480, 640, 3), dtype=np.uint8)

# MediaPipe setup
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path='hand_landmarker.task'
    ),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=1
)

landmarker = HandLandmarker.create_from_options(options)

timestamp = 0

prev_x = 0
prev_y = 0

while True:

    success, frame = cap.read()

    if not success:
        break

    frame = cv2.flip(frame, 1)

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_frame
    )

    timestamp += 1

    result = landmarker.detect_for_video(mp_image, timestamp)

    if result.hand_landmarks:

        hand_landmarks = result.hand_landmarks[0]

        h, w, _ = frame.shape

        # Index finger tip
        index = hand_landmarks[8]

        x = int(index.x * w)
        y = int(index.y * h)

        # Draw finger point
        cv2.circle(frame, (x, y), 10, (0, 255, 0), -1)

        # Draw on canvas
        if prev_x == 0 and prev_y == 0:
            prev_x, prev_y = x, y

        cv2.line(
            canvas,
            (prev_x, prev_y),
            (x, y),
            (255, 0, 0),
            5
        )

        prev_x, prev_y = x, y

    else:
        prev_x = 0
        prev_y = 0

    # Combine webcam + drawing
    combined = cv2.add(frame, canvas)

    # Show output
    cv2.imshow("Air Drawing", combined)

    key = cv2.waitKey(1)

    # Press q to quit
    if key & 0xFF == ord('q'):
        break

    # Press c to clear drawing
    if key & 0xFF == ord('c'):
        canvas = np.zeros((480, 640, 3), dtype=np.uint8)

cap.release()
cv2.destroyAllWindows()