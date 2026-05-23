import streamlit as st
import subprocess
import os

st.set_page_config(page_title="Snake AI Arcade", layout="wide", page_icon="🐍")

st.title("🐍 AI Arcade: Realistic Turbo Snake")

st.markdown("""
### Welcome to the Next-Gen AI Snake Game!
This application uses **OpenCV** and **MediaPipe** to track your hands. 

**Ultimate Features:**
- **🧠 Custom CNN Training:** You can now collect data and train your very own Convolutional Neural Network (using PyTorch) to recognize your specific hand gestures!
- **Realistic 360° Slithering:** The snake no longer moves on a jagged grid. It features smooth inverse kinematics, curving naturally exactly where you point!
- **💥 Neon Juice:** Satisfying screen shakes, glowing effects, and particle explosions.
- **🤏 Pinch-to-Boost:** Pinch your index finger and thumb together to sprint!
- **👐 Multiplayer Drop-in:** Bring a friend! The AI automatically tracks up to **two hands**. Hand 1 is Green, Hand 2 is Blue.

""")

st.info("Ensure your webcam is not being used by another application before launching.")

col1, col2 = st.columns([1, 1])

with col1:
    st.header("Game Controls")
    if st.button("🎮 Launch Turbo Snake", use_container_width=True):
        st.success("Starting game... Please check the new Pygame window!")
        script_path = os.path.join(os.path.dirname(__file__), "src", "main.py")
        subprocess.Popen(["python", script_path])
        
    st.markdown("---")
    st.header("🧠 Train Custom CNN")
    st.markdown("Train a PyTorch CNN to recognize your exact 'Pinch' gesture!")
    if st.button("📸 Open Training Tool", use_container_width=True):
        st.info("Opening webcam. Follow the on-screen prompts to collect data!")
        script_path = os.path.join(os.path.dirname(__file__), "train_cnn.py")
        subprocess.Popen(["python", script_path])

with col2:
    st.header("Instructions")
    st.markdown("""
    - **Steer:** Move your index finger in the direction you want to go. The snake curves smoothly towards it.
    - **Boost:** Pinch index and thumb together to activate turbo speed.
    - **Shield:** Make a Fist to become invincible!
    - **AI Bot:** Press **'A'** to spawn an intelligent purple snake that races you for apples!
    - **Eat:** Red apples give you points and make you grow.
    - **Avoid:** Walls and your own tail!
    - **Restart:** Press **'R'** on your keyboard if you lose.
    """)

st.markdown("---")
st.markdown("Developed by Saurabh using **Pygame**, **OpenCV**, and **MediaPipe**.")
