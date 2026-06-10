# %%

# Import necessary libraries
import os
import numpy as np
import cv2
import mediapipe as mp
from itertools import product
from my_functions import image_process, draw_landmarks, keypoint_extraction
import keyboard

# Define the actions (signs) that will be recorded and stored in the dataset
actions = np.array(["sorry"])

# Define the number of sequences and frames to be recorded for each action
sequences = 30
frames = 10

# Set the path where the dataset will be stored
PATH = os.path.join("data")

# Create directories for each action and sequence in the dataset
for action, sequence in product(actions, range(sequences)):
    try:
        os.makedirs(os.path.join(PATH, action, str(sequence)))
    except FileExistsError:
        pass

# Access the camera and check if the camera is opened successfully
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Cannot access camera.")
    exit()

mp_holistic = mp.solutions.holistic

# Create a MediaPipe Holistic object for hand tracking and landmark extraction
with mp_holistic.Holistic(
    min_detection_confidence=0.75, min_tracking_confidence=0.75
) as holistic:

    stop = False  # flag to break out of all loops if window closed / camera fails

    # Loop through each action and each sequence to record data
    for action in actions:
        if stop:
            break

        for sequence in range(sequences):
            if stop:
                break

            # ---------- WAIT FOR SPACE TO START THIS SEQUENCE ----------
            while True:
                if keyboard.is_pressed(" "):
                    # Space pressed: start recording frames for this sequence
                    break

                ret, image = cap.read()
                if not ret:
                    print("Failed to read from camera.")
                    stop = True
                    break

                # Process the frame and draw landmarks
                results = image_process(image, holistic)
                draw_landmarks(image, results)

                # Display instructions
                cv2.putText(
                    image,
                    'Recording data for "{}". Sequence {}.'.format(action, sequence),
                    (20, 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 0, 255),
                    1,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    image,
                    "Pause.",
                    (20, 400),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    2,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    image,
                    'Press "Space" when you are ready.',
                    (20, 450),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    2,
                    cv2.LINE_AA,
                )

                cv2.imshow("Camera", image)
                cv2.waitKey(1)

                # If the 'Camera' window was closed, stop everything
                if cv2.getWindowProperty("Camera", cv2.WND_PROP_VISIBLE) < 1:
                    stop = True
                    break

            if stop:
                break

            # ---------- RECORD FRAMES FOR THIS SEQUENCE ----------
            for frame in range(frames):
                ret, image = cap.read()
                if not ret:
                    print("Failed to read from camera.")
                    stop = True
                    break

                # Process the frame and draw landmarks
                results = image_process(image, holistic)
                draw_landmarks(image, results)

                # Show what we're recording
                cv2.putText(
                    image,
                    'Recording "{}" Seq {} Frame {}/{}'.format(
                        action, sequence, frame + 1, frames
                    ),
                    (20, 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 0),
                    1,
                    cv2.LINE_AA,
                )

                cv2.imshow("Camera", image)
                cv2.waitKey(1)

                # Extract the landmarks and save them
                keypoints = keypoint_extraction(results)
                frame_path = os.path.join(PATH, action, str(sequence), str(frame))
                np.save(frame_path, keypoints)

                # If the 'Camera' window was closed, stop everything
                if cv2.getWindowProperty("Camera", cv2.WND_PROP_VISIBLE) < 1:
                    stop = True
                    break

            if stop:
                break

    # Release the camera and close any remaining windows
    cap.release()
    cv2.destroyAllWindows()
