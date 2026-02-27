🎯 Face Tracking Project

Real-Time Head Tracking for Simulation Games (Python + Computer Vision)

A real-time facial tracking system that transforms natural head movements into direct in-game camera control for driving simulators.

This project was developed in Python with a strong focus on computer vision, geometric processing, signal filtering, and real-time protocol integration. It connects directly to simulation games through OpenTrack using the FreeTrack 2.0 Enhanced protocol.

📌 Overview

Instead of relying on mouse emulation, this system integrates directly with OpenTrack, transmitting head rotation data via UDP using the FreeTrack protocol — natively supported by many simulators.

The application detects 468 facial landmarks in real time, calculates head rotation (Yaw and Pitch), applies normalization and smoothing, and sends the processed data to compatible games.

🧠 Architecture

The system is structured as a complete real-time computer vision pipeline:

Video Capture

Facial Landmark Detection (468 points)

Geometric Normalization

Angular Calculation (Yaw & Pitch)

Dead Zones & Limits

Exponential Smoothing (Low-Pass Filter)

UDP Communication (FreeTrack 2.0 Enhanced)

Game Integration via OpenTrack

🛠 Technologies Used
Library	Purpose
OpenCV (cv2)	Video capture and visual interface
NumPy	Mathematical processing and normalization
MediaPipe	Face detection and 468-landmark tracking
socket (UDP)	Real-time communication
struct	Binary packet formatting (FreeTrack protocol)
🔎 Face Detection

The project uses MediaPipe to extract 468 facial landmarks in real time.

Strategic points used for rotation calculation:

👃 Nose tip → primary directional reference

👂 Left & right ears → horizontal center (Yaw)

👁️ Eyes → vertical midline reference

🧑 Forehead + chin → head height normalization (Pitch)

⚙️ Technical Features

🎯 Configurable Yaw dead zone

📉 Linear Pitch with adjustable limits

🧩 Parametric smoothing filter

🎛 Real-time calibration

🔄 Quick reset

📊 Live visual monitoring interface

⚡ Low-latency UDP transmission

🔗 OpenTrack Integration

The system sends rotation data via UDP formatted according to FreeTrack 2.0 Enhanced.

OpenTrack receives the data and forwards it to the game as if it came from a dedicated head-tracking device — ensuring:

✅ Multi-game compatibility

✅ Native FreeTrack engine support

✅ Curve & axis fine-tuning

✅ Stable real-time performance

🚛 Simulator Compatibility

Compatible with any game supporting FreeTrack/OpenTrack.
