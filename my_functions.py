import cv2
import mediapipe as mp
import numpy as np

mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils


def image_process(image, holistic):
    """
    Runs MediaPipe Holistic on the input BGR image and returns results.
    We process a copy, so the original frame remains safe for OpenCV drawing.
    """
    # Convert BGR -> RGB on a copy
    img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    img_rgb.flags.writeable = False

    results = holistic.process(img_rgb)

    return results


def draw_landmarks(image, results):
    """
    Draws hand landmarks safely on the image (BGR frame from OpenCV).
    Ensures the array is writable and contiguous before drawing.
    """

    # Ensure the image is writable and contiguous for OpenCV
    if not image.flags.writeable:
        image.flags.writeable = True
    image = np.ascontiguousarray(image)

    # Draw right hand landmarks (if present)
    if results.right_hand_landmarks:
        mp_drawing.draw_landmarks(
            image,
            results.right_hand_landmarks,
            mp_holistic.HAND_CONNECTIONS
        )

    # Draw left hand landmarks (if present)
    if results.left_hand_landmarks:
        mp_drawing.draw_landmarks(
            image,
            results.left_hand_landmarks,
            mp_holistic.HAND_CONNECTIONS
        )


def keypoint_extraction(results):
    """
    Extracts (x, y, z) keypoints for both hands into a single flat array.
    If a hand is not detected, zeros are used instead.
    Output length: 21*3 (left) + 21*3 (right) = 126.
    """

    # 21 landmarks * 3 values (x, y, z)
    lh = np.zeros(21 * 3)
    rh = np.zeros(21 * 3)

    if results.left_hand_landmarks:
        lh = np.array(
            [[lm.x, lm.y, lm.z] for lm in results.left_hand_landmarks.landmark]
        ).flatten()

    if results.right_hand_landmarks:
        rh = np.array(
            [[lm.x, lm.y, lm.z] for lm in results.right_hand_landmarks.landmark]
        ).flatten()

    # Concatenate: [left_hand(63), right_hand(63)] -> (126,)
    return np.concatenate([lh, rh])
