from flask import Flask, render_template, Response
import cv2
import numpy as np
import os
import string
import mediapipe as mp
from my_functions import *
from tensorflow.keras.models import load_model
import language_tool_python
import threading

app = Flask(__name__)

# Global variables
sentence = []
keypoints = []
last_prediction = []
grammar_result = ""
current_frame = None
frame_lock = threading.Lock()

# Initialize model and actions
PATH = os.path.join('data')
actions = np.array(os.listdir(PATH))
model = load_model('my_model.h5')

# Initialize grammar tool
tool = None
try:
    tool = language_tool_python.LanguageToolPublicAPI('en-UK')
    print("Grammar correction enabled.")
except Exception as e:
    print("Grammar correction disabled. Reason:", e)

def process_video():
    global sentence, keypoints, last_prediction, grammar_result, current_frame
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot access camera.")
        return
    
    with mp.solutions.holistic.Holistic(
        min_detection_confidence=0.75, 
        min_tracking_confidence=0.75
    ) as holistic:
        while cap.isOpened():
            ret, image = cap.read()
            if not ret:
                break
            
            # Process the image
            results = image_process(image, holistic)
            draw_landmarks(image, results)
            keypoints.append(keypoint_extraction(results))
            
            # Prediction logic
            if len(keypoints) == 10:
                keypoints_array = np.array(keypoints)
                prediction = model.predict(keypoints_array[np.newaxis, :, :])
                keypoints = []
                
                if np.amax(prediction) > 0.9:
                    if last_prediction != actions[np.argmax(prediction)]:
                        sentence.append(actions[np.argmax(prediction)])
                        last_prediction = actions[np.argmax(prediction)]
            
            # Limit sentence length
            if len(sentence) > 7:
                sentence = sentence[-7:]
            
            # Capitalize first word
            if sentence:
                sentence[0] = sentence[0].capitalize()
            
            # Combine letters
            if len(sentence) >= 2:
                if sentence[-1] in string.ascii_lowercase or sentence[-1] in string.ascii_uppercase:
                    if sentence[-2] in string.ascii_lowercase or sentence[-2] in string.ascii_uppercase or (
                        sentence[-2] not in actions and 
                        sentence[-2] not in list(x.capitalize() for x in actions)
                    ):
                        sentence[-1] = sentence[-2] + sentence[-1]
                        sentence.pop(len(sentence) - 2)
                        sentence[-1] = sentence[-1].capitalize()
            
            # Draw text on image
            baseline_y = 470
            display_text = grammar_result if grammar_result else ' '.join(sentence)
            
            if display_text:
                (text_width, text_height), baseline = cv2.getTextSize(
                    display_text, cv2.FONT_HERSHEY_SIMPLEX, 1, 2
                )
                text_X_coord = (image.shape[1] - text_width) // 2
                
                x1 = text_X_coord - 10
                y1 = baseline_y - text_height - 10
                x2 = text_X_coord + text_width + 10
                y2 = baseline_y + baseline + 10
                
                cv2.rectangle(image, (x1, y1), (x2, y2), (0, 0, 0), -1)
                cv2.putText(
                    image, display_text, (text_X_coord, baseline_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA
                )
            
            # Store frame
            with frame_lock:
                ret, buffer = cv2.imencode('.jpg', image)
                current_frame = buffer.tobytes()
    
    cap.release()

def generate_frames():
    while True:
        with frame_lock:
            if current_frame is not None:
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + current_frame + b'\r\n')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(
        generate_frames(),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )

@app.route('/get_sentence')
def get_sentence():
    return {'sentence': ' '.join(sentence), 'grammar': grammar_result}

@app.route('/reset')
def reset():
    global sentence, keypoints, last_prediction, grammar_result
    sentence, keypoints, last_prediction, grammar_result = [], [], [], ""
    return {'status': 'reset'}

@app.route('/grammar_check')
def grammar_check():
    global grammar_result, tool
    if tool is not None and sentence:
        text = ' '.join(sentence)
        try:
            grammar_result = tool.correct(text)
        except Exception as e:
            print("Grammar check error:", e)
            grammar_result = ""
    return {'grammar': grammar_result}

if __name__ == '__main__':
    # Start video processing in separate thread
    video_thread = threading.Thread(target=process_video, daemon=True)
    video_thread.start()
    
    # Start Flask server
    app.run(debug=False, host='0.0.0.0', port=5000)