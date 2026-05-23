# 🐍 Deep Learning Arcade: AI Turbo Snake

An advanced, interactive deep learning project that transforms a classic arcade game into a high-octane, hands-free experience driven by Computer Vision and Convolutional Neural Networks.

## ✨ Ultimate Portfolio Features

- **Custom PyTorch CNN**: Integrated a custom-trained Convolutional Neural Network (CNN) that classifies real-time hand gestures.
- **Gesture Power-Ups**: 
  - **Steer:** Point your index finger to guide the snake.
  - **Boost:** Pinch your fingers to activate turbo speed.
  - **Shield:** Close your hand into a Fist to activate an invincible glowing aura, allowing you to pass through your own tail!
- **Intelligent AI Opponent (Autopilot)**: Press **'A'** to spawn an autonomous AI snake that calculates the optimal path to the food while dodging walls and dynamically utilizing the boost mechanic.
- **Dynamic Procedural Biomes**: The game environment organically evolves as your score increases. Watch the map violently shake and transform from a shadowy Jungle, to a neon Cyberpunk grid, and into a deep Ocean abyss!
- **Realistic Physics & Anatomy**: Replaced rigid grid-movement with smooth 360° Inverse Kinematics. The snakes feature highly detailed diamond-scale textures and flickering forked tongues.
- **Robust UI / UX**: Features a premium heads-up display (HUD), persistent High Score tracking via JSON, and a dynamic webcam feed that automatically dodges the apple so your view is never obstructed!

## 🛠️ Technology Stack
- **Deep Learning**: PyTorch, Torchvision
- **Computer Vision**: OpenCV, MediaPipe Tasks API
- **Game Engine**: Pygame-ce (Custom physics and particle rendering)
- **Dashboard**: Streamlit (Interactive UI for model training and game launching)

## 🚀 Quick Start

1. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Launch the Dashboard**
   ```bash
   streamlit run app.py
   ```

3. **Train Your CNN Model**
   - Click **"📸 Launch Custom CNN Training Tool"** to collect your own hand data for the Open, Pinch, and Fist gestures.
   - The model will automatically train and save to `/models/gesture_cnn_v2.pth`.

4. **Play the Game**
   - Click **"🎮 Launch Turbo Snake"**.
   - Steer with your index finger, pinch to boost, and make a fist to shield!
   - (A second player can drop their hand into the frame at any time for Local Multiplayer).
