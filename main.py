
import cv2
import mediapipe as mp
import time
import os

# ----------------------------------
# 1. MODEL CONFIGURATION
# ----------------------------------

MODEL_PATH = os.path.join(
    "models",
    "gesture_recognizer.task"
)

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        "Pre-trained model not found! "
        "Check models/gesture_recognizer.task"
    )

# MediaPipe Tasks
BaseOptions = mp.tasks.BaseOptions
GestureRecognizer = mp.tasks.vision.GestureRecognizer
GestureRecognizerOptions = (
    mp.tasks.vision.GestureRecognizerOptions
)
RunningMode = mp.tasks.vision.RunningMode

# ----------------------------------
# 2. CREATE GESTURE RECOGNIZER
# ----------------------------------

options = GestureRecognizerOptions(
    base_options=BaseOptions(
        model_asset_path=MODEL_PATH
    ),
    running_mode=RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)

# Hand landmark connections
CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]


# ----------------------------------
# 3. DRAW HAND LANDMARKS
# ----------------------------------

def draw_hand_landmarks(frame, landmarks):

    height, width, _ = frame.shape

    points = []

    for landmark in landmarks:

        x = int(landmark.x * width)
        y = int(landmark.y * height)

        points.append((x, y))

    # Draw connections
    for start, end in CONNECTIONS:

        cv2.line(
            frame,
            points[start],
            points[end],
            (0, 255, 0),
            2
        )

    # Draw landmark points
    for point in points:

        cv2.circle(
            frame,
            point,
            4,
            (0, 0, 255),
            -1
        )


# ----------------------------------
# 4. START WEBCAM
# ----------------------------------

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():

    raise RuntimeError(
        "Cannot access webcam. Check your camera."
    )

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

previous_time = time.time()

print("Hand Gesture Recognition Started!")
print("Press Q to quit.")


# ----------------------------------
# 5. REAL-TIME PREDICTION
# ----------------------------------

try:

    with GestureRecognizer.create_from_options(
        options
    ) as recognizer:

        while cap.isOpened():

            success, frame = cap.read()

            if not success:
                print("Unable to read webcam frame.")
                break

            # Mirror webcam
            frame = cv2.flip(frame, 1)

            # Convert BGR to RGB
            rgb_frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            # Convert frame into MediaPipe image
            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame
            )

            # Generate timestamp in milliseconds
            timestamp_ms = time.monotonic_ns() // 1_000_000

            # Predict gesture
            result = recognizer.recognize_for_video(
                mp_image,
                timestamp_ms
            )

            # ----------------------------------
            # 6. PROCESS PREDICTIONS
            # ----------------------------------

            if result.hand_landmarks:

                for i, landmarks in enumerate(
                    result.hand_landmarks
                ):

                    # Draw hand landmarks
                    draw_hand_landmarks(
                        frame,
                        landmarks
                    )

                    # Get predicted gesture
                    if (
                        i < len(result.gestures)
                        and result.gestures[i]
                    ):

                        prediction = result.gestures[i][0]

                        gesture_name = (
                            prediction.category_name
                        )

                        confidence = (
                            prediction.score * 100
                        )

                    else:

                        gesture_name = "Unknown"
                        confidence = 0.0

                    # Get handedness
                    if (
                        i < len(result.handedness)
                        and result.handedness[i]
                    ):

                        hand_label = (
                            result.handedness[i][0]
                            .category_name
                        )

                    else:

                        hand_label = "Unknown"

                    # Get hand bounding box
                    height, width, _ = frame.shape

                    x_values = [
                        int(point.x * width)
                        for point in landmarks
                    ]

                    y_values = [
                        int(point.y * height)
                        for point in landmarks
                    ]

                    x_min = min(x_values)
                    x_max = max(x_values)
                    y_min = min(y_values)
                    y_max = max(y_values)

                    # Draw bounding box
                    cv2.rectangle(
                        frame,
                        (x_min - 10, y_min - 10),
                        (x_max + 10, y_max + 10),
                        (255, 0, 0),
                        2
                    )

                    # Display gesture
                    cv2.putText(
                        frame,
                        f"{gesture_name}",
                        (x_min, max(30, y_min - 45)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 255, 255),
                        2
                    )

                    # Display confidence
                    cv2.putText(
                        frame,
                        f"Confidence: {confidence:.2f}%",
                        (x_min, max(55, y_min - 15)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (255, 255, 255),
                        2
                    )

                    # Display handedness
                    cv2.putText(
                        frame,
                        f"Hand: {hand_label}",
                        (x_min, y_max + 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (255, 200, 0),
                        2
                    )

            else:

                cv2.putText(
                    frame,
                    "No Hand Detected",
                    (30, 80),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    2
                )

            # ----------------------------------
            # 7. CALCULATE FPS
             # ----------------------------------

            current_time = time.time()

            fps = 1 / max(
                current_time - previous_time,
                0.000001
            )

            previous_time = current_time

            cv2.putText(
                frame,
                f"FPS: {fps:.2f}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            # ----------------------------------
            # 8. DISPLAY OUTPUT
            # ----------------------------------

            cv2.imshow(
                "Pretrained Hand Gesture Recognition",
                frame
            )

            # Press Q to exit
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

finally:

    cap.release()
    cv2.destroyAllWindows()

    print("Gesture Recognition Stopped.")
