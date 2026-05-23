import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import time
import math
import numpy as np
import os

try:
    import torch
    from src.cnn_model import GestureCNN
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

class GestureTracker:
    def __init__(self):
        self.cap = cv2.VideoCapture(0)
        
        try:
            base_options = python.BaseOptions(model_asset_path='models/hand_landmarker.task')
            options = vision.HandLandmarkerOptions(
                base_options=base_options,
                running_mode=vision.RunningMode.VIDEO,
                num_hands=2, # ENABLED MULTIPLAYER: Tracking up to 2 hands!
                min_hand_detection_confidence=0.5,
                min_hand_presence_confidence=0.5,
                min_tracking_confidence=0.5
            )
            self.detector = vision.HandLandmarker.create_from_options(options)
            self.detector_ready = True
        except Exception as e:
            print("Failed to load hand landmarker model:", e)
            self.detector_ready = False

        self.cnn_model = None
        if HAS_TORCH and os.path.exists('models/gesture_cnn_v2.pth'):
            try:
                self.cnn_model = GestureCNN(num_classes=3)
                self.cnn_model.load_state_dict(torch.load('models/gesture_cnn_v2.pth', weights_only=True))
                self.cnn_model.eval()
                print("Custom CNN v2 loaded successfully!")
            except Exception as e:
                print("Failed to load custom CNN:", e)

    def crop_hand(self, frame, landmarks):
        h, w, c = frame.shape
        x_min, y_min = w, h
        x_max, y_max = 0, 0
        
        for lm in landmarks:
            x, y = int(lm.x * w), int(lm.y * h)
            if x < x_min: x_min = x
            if y < y_min: y_min = y
            if x > x_max: x_max = x
            if y > y_max: y_max = y
            
        pad = 40
        x_min = max(0, x_min - pad)
        y_min = max(0, y_min - pad)
        x_max = min(w, x_max + pad)
        y_max = min(h, y_max + pad)
        
        crop = frame[y_min:y_max, x_min:x_max]
        if crop.size == 0: return None
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        return cv2.resize(gray, (64, 64))

    def get_hands_data(self):
        ret, frame = self.cap.read()
        if not ret:
            return [], frame

        frame = cv2.flip(frame, 1) # Mirror display
        hands_data = []

        if self.detector_ready:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            
            try:
                timestamp_ms = int(time.time() * 1000)
                result = self.detector.detect_for_video(mp_image, timestamp_ms)
                
                if result and result.hand_landmarks:
                    for hand_landmarks in result.hand_landmarks:
                        # Index finger tip
                        index_tip = hand_landmarks[8]
                        # Thumb tip
                        thumb_tip = hand_landmarks[4]
                        
                        is_fist = False
                        
                        # Use CNN if available!
                        if self.cnn_model is not None:
                            cropped = self.crop_hand(frame, hand_landmarks)
                            if cropped is not None:
                                input_tensor = torch.tensor(cropped, dtype=torch.float32).unsqueeze(0).unsqueeze(0) / 255.0
                                with torch.no_grad():
                                    prediction = self.cnn_model(input_tensor)
                                    pred_class = torch.argmax(prediction, dim=1).item()
                                    is_pinched = bool(pred_class == 1)
                                    is_fist = bool(pred_class == 2)
                        else:
                            # Fallback: PINCH DETECTION via Math
                            dist = math.hypot(index_tip.x - thumb_tip.x, index_tip.y - thumb_tip.y)
                            is_pinched = dist < 0.05
                        
                        hands_data.append({
                            "x": index_tip.x,
                            "y": index_tip.y,
                            "is_pinched": is_pinched,
                            "is_fist": is_fist
                        })
                        
                        # Draw visual feedback on webcam
                        h, w, c = frame.shape
                        cx, cy = int(index_tip.x * w), int(index_tip.y * h)
                        # Turn red if pinching
                        color = (0, 0, 255) if is_pinched else (0, 255, 0)
                        cv2.circle(frame, (cx, cy), 15, color, cv2.FILLED)
            except (ValueError, RuntimeError) as e:
                print(f"Hand detection error: {e}")
                
        return hands_data, frame
        
    def release(self):
        self.cap.release()
