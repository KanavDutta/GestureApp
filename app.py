from flask import Flask, request, jsonify
from flask_cors import CORS
import base64
import numpy as np
import cv2
import mediapipe as mp

app = Flask(__name__)
CORS(app)  # Allow requests from your React frontend

def decode_image(base64_string):
    encoded_data = base64_string.split(',')[1]
    np_arr = np.frombuffer(base64.b64decode(encoded_data), np.uint8)
    img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    return img

def finger_is_extended(hand_landmarks, tip_id, pip_id, dip_id, mcp_id):
    tip = hand_landmarks.landmark[tip_id]
    pip = hand_landmarks.landmark[pip_id]
    dip = hand_landmarks.landmark[dip_id]
    mcp = hand_landmarks.landmark[mcp_id]

    # A finger is considered extended if its tip is significantly higher than its PIP joint (y-coordinate is smaller)
    # and the PIP joint is higher than the DIP and MCP joints. This is a basic heuristic.
    # For thumb, we check x-coordinate relative to wrist or other landmarks as it moves differently.
    if tip_id == mp.solutions.hands.HandLandmark.THUMB_TIP:
        # Thumb extended logic can be more complex, but a simple check against the MCP or wrist works for some cases
        return tip.x < mcp.x if hand_landmarks.landmark[mp.solutions.hands.HandLandmark.WRIST].x < mcp.x else tip.x > mcp.x
    else:
        return tip.y < pip.y and pip.y < dip.y and dip.y < mcp.y

@app.route('/recognize', methods=['POST'])
def recognize():
    data = request.get_json()
    image_data = data.get('image', None)
    if image_data is None:
        return jsonify({'gesture': 'No image received'}), 400

    img = decode_image(image_data)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.5)
    results = hands.process(img_rgb)

    gesture = "No Hand Detected"

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            extended_fingers = []

            # Check each finger
            # Thumb
            if finger_is_extended(hand_landmarks, mp_hands.HandLandmark.THUMB_TIP, mp_hands.HandLandmark.THUMB_IP, mp_hands.HandLandmark.THUMB_MCP, mp_hands.HandLandmark.WRIST):
                extended_fingers.append("Thumb")
            # Index Finger
            if finger_is_extended(hand_landmarks, mp_hands.HandLandmark.INDEX_FINGER_TIP, mp_hands.HandLandmark.INDEX_FINGER_PIP, mp_hands.HandLandmark.INDEX_FINGER_DIP, mp_hands.HandLandmark.INDEX_FINGER_MCP):
                extended_fingers.append("Index")
            # Middle Finger
            if finger_is_extended(hand_landmarks, mp_hands.HandLandmark.MIDDLE_FINGER_TIP, mp_hands.HandLandmark.MIDDLE_FINGER_PIP, mp_hands.HandLandmark.MIDDLE_FINGER_DIP, mp_hands.HandLandmark.MIDDLE_FINGER_MCP):
                extended_fingers.append("Middle")
            # Ring Finger
            if finger_is_extended(hand_landmarks, mp_hands.HandLandmark.RING_FINGER_TIP, mp_hands.HandLandmark.RING_FINGER_PIP, mp_hands.HandLandmark.RING_FINGER_DIP, mp_hands.HandLandmark.RING_FINGER_MCP):
                extended_fingers.append("Ring")
            # Pinky Finger
            if finger_is_extended(hand_landmarks, mp_hands.HandLandmark.PINKY_TIP, mp_hands.HandLandmark.PINKY_PIP, mp_hands.HandLandmark.PINKY_DIP, mp_hands.HandLandmark.PINKY_MCP):
                extended_fingers.append("Pinky")

            num_extended_fingers = len(extended_fingers)

            if num_extended_fingers == 0:
                gesture = "Closed Fist"
            elif num_extended_fingers == 1:
                if "Index" in extended_fingers:
                    gesture = "One Finger (Index)"
                elif "Thumb" in extended_fingers:
                    gesture = "Thumb Up"
                else:
                    gesture = f"{extended_fingers[0]} Up"
            elif num_extended_fingers == 2:
                if "Index" in extended_fingers and "Middle" in extended_fingers:
                    gesture = "Peace Sign"
                elif "Thumb" in extended_fingers and "Pinky" in extended_fingers:
                    gesture = "Rock On"
                else:
                    gesture = f"{extended_fingers[0]} and {extended_fingers[1]} Up"
            elif num_extended_fingers == 5:
                gesture = "Open Palm"
            else:
                gesture = f"{num_extended_fingers} Fingers Up"
            
            return jsonify({'gesture': gesture, 'extended_fingers': extended_fingers, 'num_extended_fingers': num_extended_fingers})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)