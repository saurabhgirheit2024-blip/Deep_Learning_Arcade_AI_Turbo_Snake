import cv2
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from src.cnn_model import GestureCNN
from src.object_detection import GestureTracker
import os
import time

def crop_hand(frame, landmarks):
    h, w, c = frame.shape
    x_min = w
    y_min = h
    x_max = 0
    y_max = 0
    
    for lm in landmarks:
        x, y = int(lm.x * w), int(lm.y * h)
        if x < x_min: x_min = x
        if y < y_min: y_min = y
        if x > x_max: x_max = x
        if y > y_max: y_max = y
        
    # Add padding
    pad = 40
    x_min = max(0, x_min - pad)
    y_min = max(0, y_min - pad)
    x_max = min(w, x_max + pad)
    y_max = min(h, y_max + pad)
    
    crop = frame[y_min:y_max, x_min:x_max]
    if crop.size == 0: return None
    
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (64, 64))
    return resized

def collect_data(tracker, label_name, num_frames=100):
    print(f"--- Get ready to collect data for: {label_name} ---")
    time.sleep(2)
    frames = []
    
    while len(frames) < num_frames:
        ret, frame = tracker.cap.read()
        if not ret or frame is None:
            print("ERROR: Could not read from webcam. Make sure the Snake Game is closed before running the training tool!")
            break
            
        frame = cv2.flip(frame, 1)
        
        # We manually process it to get landmarks
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        import mediapipe as mp
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        result = tracker.detector.detect_for_video(mp_image, int(time.time() * 1000))
        
        if result and result.hand_landmarks:
            cropped = crop_hand(frame, result.hand_landmarks[0])
            if cropped is not None:
                frames.append(cropped)
                cv2.putText(frame, f"Collected: {len(frames)}/{num_frames}", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        cv2.imshow("Data Collection", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
    return frames

def train_custom_cnn():
    tracker = GestureTracker()
    print("Initializing webcam...")
    
    # 1. Collect Data
    open_hand_imgs = collect_data(tracker, "OPEN HAND", 150)
    pinch_imgs = collect_data(tracker, "PINCH (Boost)", 150)
    fist_imgs = collect_data(tracker, "FIST (Shield)", 150)
    
    cv2.destroyAllWindows()
    tracker.release()
    
    if len(open_hand_imgs) < 50 or len(pinch_imgs) < 50 or len(fist_imgs) < 50:
        print("Not enough data collected!")
        return

    print("Data collected! Preparing for CNN training...")
    
    # 2. Data Augmentation — triple the dataset for robustness
    print("Applying data augmentation (flip, brightness, rotation)...")
    all_imgs = open_hand_imgs + pinch_imgs + fist_imgs
    all_labels = [0]*len(open_hand_imgs) + [1]*len(pinch_imgs) + [2]*len(fist_imgs)
    
    augmented_imgs = []
    augmented_labels = []
    for img, label in zip(all_imgs, all_labels):
        augmented_imgs.append(img)
        augmented_labels.append(label)
        
        # Horizontal flip
        augmented_imgs.append(cv2.flip(img, 1))
        augmented_labels.append(label)
        
        # Random brightness shift
        bright = np.clip(img.astype(np.int16) + np.random.randint(-30, 30), 0, 255).astype(np.uint8)
        augmented_imgs.append(bright)
        augmented_labels.append(label)
        
        # Small rotation (-15 to +15 degrees)
        angle = np.random.uniform(-15, 15)
        M = cv2.getRotationMatrix2D((32, 32), angle, 1.0)
        rotated = cv2.warpAffine(img, M, (64, 64))
        augmented_imgs.append(rotated)
        augmented_labels.append(label)

    print(f"Augmented dataset: {len(all_imgs)} → {len(augmented_imgs)} samples")
    
    X = np.array(augmented_imgs, dtype=np.float32) / 255.0
    X = np.expand_dims(X, axis=1) # Add channel dimension -> (N, 1, 64, 64)
    y = np.array(augmented_labels, dtype=np.int64)
    
    # 3. Train/Validation Split (80/20)
    perm = np.random.permutation(len(X))
    split = int(len(X) * 0.8)
    X_train, X_val = X[perm[:split]], X[perm[split:]]
    y_train, y_val = y[perm[:split]], y[perm[split:]]
    
    X_train_t = torch.tensor(X_train)
    y_train_t = torch.tensor(y_train)
    X_val_t = torch.tensor(X_val)
    y_val_t = torch.tensor(y_val)
    
    print(f"Training samples: {len(X_train)} | Validation samples: {len(X_val)}")
    
    # 4. Train CNN
    model = GestureCNN()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    epochs = 15
    batch_size = 16
    
    for epoch in range(epochs):
        model.train()
        permutation = torch.randperm(X_train_t.size()[0])
        epoch_loss = 0
        for i in range(0, X_train_t.size()[0], batch_size):
            indices = permutation[i:i+batch_size]
            batch_x, batch_y = X_train_t[indices], y_train_t[indices]
            
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        
        # Validation accuracy
        model.eval()
        with torch.no_grad():
            val_out = model(X_val_t)
            val_preds = torch.argmax(val_out, dim=1)
            val_acc = (val_preds == y_val_t).float().mean().item() * 100
            
        print(f"Epoch [{epoch+1}/{epochs}] | Loss: {epoch_loss:.4f} | Val Accuracy: {val_acc:.1f}%")
        
    os.makedirs('models', exist_ok=True)
    torch.save(model.state_dict(), 'models/gesture_cnn_v2.pth')
    print(f"\n✅ Model saved! Final Validation Accuracy: {val_acc:.1f}%")
    print("The snake game will now use your CNN!")

if __name__ == "__main__":
    train_custom_cnn()
