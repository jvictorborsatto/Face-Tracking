import cv2
import mediapipe as mp
import numpy as np
import os
import sys
import time
import socket
import struct
import math

print("=== FACE TRACKING - FREETRACK 2.0 PROTOCOL ===")
print("Initializing...")

# ==============================
# CONFIGURATION
# ==============================
MODEL_PATH = "face_landmarker.task"
UDP_IP = "127.0.0.1"
UDP_PORT = 4242

# ==============================
# PARAMETERS - ADJUST THESE FOR YOUR PREFERENCE
# ==============================
# Base sensitivity (how much raw movement affects angles)
YAW_SENSITIVITY = 60.0        # Higher = more yaw movement
PITCH_SENSITIVITY = 40.0      # Higher = more pitch movement
ROLL_SENSITIVITY = 0.0        # Roll disabled

# Smoothing - higher values = smoother but more delay
SMOOTHING_FACTOR = 0.2        # 0.0 = no smoothing, 1.0 = instant

# Inversion (adjust based on your setup)
INVERT_PITCH = True            # Usually True
INVERT_YAW = False             # Usually False

# ==============================
# YAW CUSTOM CURVE PARAMETERS
# ==============================
YAW_DEAD_ZONE = 20.0      # Values between -YAW_DEAD_ZONE and YAW_DEAD_ZONE become 0
YAW_OUTPUT_VALUE = 40.0        # Output value when outside dead zone (± this value)

def apply_yaw_curve(yaw_input):
    """
    Simplified Yaw curve:
    - Between -YAW_DEAD_ZONE and YAW_DEAD_ZONE: 0 (dead zone - no movement)
    - Greater than YAW_DEAD_ZONE: +YAW_OUTPUT_VALUE (full left)
    - Less than -YAW_DEAD_ZONE: -YAW_OUTPUT_VALUE (full right)
    
    This creates a binary on/off effect - either centered or full lock
    """
    # Dead zone: values between -YAW_DEAD_ZONE and YAW_DEAD_ZONE become 0
    if abs(yaw_input) < YAW_DEAD_ZONE:
        return 0.0
    
    # Outside dead zone: always output ±YAW_OUTPUT_VALUE
    if yaw_input > YAW_DEAD_ZONE:
        return YAW_OUTPUT_VALUE
    elif yaw_input < -YAW_DEAD_ZONE:
        return -YAW_OUTPUT_VALUE
    
    return 0.0  # Fallback (should never reach here)

# ==============================
# PITCH PROCESSING (linear with dead zone and limits)
# ==============================
PITCH_DEAD_ZONE = 10.0         # Values between -10 and 10 become 0
PITCH_MAX_LIMIT = 50.0         # Maximum pitch angle (±50°)

print(f"\nSettings:")
print(f"Yaw: ±{YAW_SENSITIVITY}° | Pitch: ±{PITCH_SENSITIVITY}°")
print(f"Pitch dead zone: ±{PITCH_DEAD_ZONE}°")
print(f"Pitch max limit: ±{PITCH_MAX_LIMIT}°")
print(f"\nYaw custom curve:")
print(f"  |input| < {YAW_DEAD_ZONE}° → 0° (dead zone)")
print(f"  input > {YAW_DEAD_ZONE}° → +{YAW_OUTPUT_VALUE}° (full left)")
print(f"  input < -{YAW_DEAD_ZONE}° → -{YAW_OUTPUT_VALUE}° (full right)")

# ==============================
# CHECK MODEL FILE
# ==============================
if not os.path.exists(MODEL_PATH):
    print("ERROR: Model file not found!")
    print("Download from: https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task")
    sys.exit()
print("✓ Model found")

# ==============================
# INITIALIZE MEDIAPIPE
# ==============================
try:
    BaseOptions = mp.tasks.BaseOptions
    FaceLandmarker = mp.tasks.vision.FaceLandmarker
    FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
    VisionRunningMode = mp.tasks.vision.RunningMode

    options = FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=VisionRunningMode.VIDEO,
        num_faces=1
    )

    face_landmarker = FaceLandmarker.create_from_options(options)
    print("✓ MediaPipe initialized")
except Exception as e:
    print("ERROR MediaPipe:", e)
    sys.exit()

# ==============================
# CAMERA SETUP
# ==============================
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
print("✓ Camera OK")

# ==============================
# UDP SOCKET
# ==============================
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
print(f"✓ UDP Socket: {UDP_IP}:{UDP_PORT}")

print("\n" + "="*70)
print("OPENTRACK SETUP INSTRUCTIONS:")
print("="*70)
print("1. Input: 'UDP over network' (port 4242)")
print("2. Output: 'freetrack 2.0 Enhanced'")
print("3. Go to 'Options' → 'Axis Configuration'")
print("4. UNCHECK: X, Y, Z, Yaw, Pitch, Roll")
print("5. CHECK: 'Axis 1', 'Axis 2', 'Axis 3'")
print("6. For each axis, select the source:")
print("   - Axis 1 → Yaw")
print("   - Axis 2 → Pitch")
print("   - Axis 3 → Roll")
print("="*70 + "\n")

input("Press ENTER to start...\n")

# ==============================
# VARIABLES
# ==============================
# Smoothed values (with filtering)
smoothed_yaw = 0.0
smoothed_pitch = 0.0
smoothed_roll = 0.0

# Calibration offsets
calibration_yaw = 0.0
calibration_pitch = 0.0
calibration_roll = 0.0
calibrated = False

# For curve visualization
raw_yaw_value = 0.0
mapped_yaw_value = 0.0

print("🟢 TRACKING ACTIVE")
print("-"*80)

start_time = time.time()
frame_count = 0

while True:
    # Read frame from camera
    success, frame = cap.read()
    if not success:
        break

    # Mirror the frame (more natural feeling)
    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    h, w, _ = frame.shape

    # Create black background for aesthetic display
    black_frame = np.zeros((h, w, 3), dtype=np.uint8)

    # Prepare image for MediaPipe
    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_frame
    )

    # Process frame with MediaPipe
    timestamp = int((time.time() - start_time) * 1000)
    results = face_landmarker.detect_for_video(mp_image, timestamp)

    frame_count += 1
    
    # Check if face detected
    if results.face_landmarks:
        face_landmarks = results.face_landmarks[0]
        
        # Extract all 468 facial landmarks
        points = []
        for landmark in face_landmarks:
            x = int(landmark.x * w)
            y = int(landmark.y * h)
            points.append((x, y))
        
        if len(points) > 450:
            # =====================================
            # KEY LANDMARKS (MediaPipe indices)
            # =====================================
            nose = points[1]              # Tip of nose
            left_ear = points[234]         # Left ear
            right_ear = points[454]        # Right ear
            left_eye = points[33]          # Left eye
            right_eye = points[263]         # Right eye
            forehead = points[10]           # Forehead
            chin = points[152]              # Chin
            
            # Draw landmarks on black frame (visual feedback)
            for i, (x, y) in enumerate(points):
                cv2.circle(black_frame, (x, y), 1, (100, 100, 100), -1)
            
            # Highlight key points
            cv2.circle(black_frame, nose, 5, (255, 255, 255), -1)  # Nose (white)
            cv2.circle(black_frame, left_eye, 3, (255, 255, 0), -1)  # Left eye (cyan)
            cv2.circle(black_frame, right_eye, 3, (255, 255, 0), -1)  # Right eye (cyan)
            
            # =====================================
            # ANGLE CALCULATION
            # =====================================
            
            # Center points
            ear_center_x = (left_ear[0] + right_ear[0]) // 2  # Horizontal center of head
            eye_center_y = (left_eye[1] + right_eye[1]) // 2   # Vertical center of eyes
            
            # Head dimensions for normalization
            head_width = abs(right_ear[0] - left_ear[0])
            head_height = abs(chin[1] - forehead[1])
            
            # ----- YAW (left/right rotation) -----
            # Based on nose position relative to head center
            if head_width > 20:
                yaw_raw = (nose[0] - ear_center_x) / (head_width * 0.35)
                yaw_raw = np.clip(yaw_raw, -1.0, 1.0)  # Normalize to -1..1
            else:
                yaw_raw = 0.0
            
            # ----- PITCH (up/down rotation) -----
            # Based on nose position relative to eye level
            if head_height > 20:
                pitch_raw = (nose[1] - eye_center_y) / (head_height * 0.4)
                pitch_raw = np.clip(pitch_raw, -1.0, 1.0)
            else:
                pitch_raw = 0.0
            
            # ----- ROLL (tilt) - Disabled -----
            roll_raw = 0.0
            
            # Apply sensitivity multipliers
            yaw = yaw_raw * YAW_SENSITIVITY
            pitch = pitch_raw * PITCH_SENSITIVITY
            roll = roll_raw * ROLL_SENSITIVITY
            
            # Apply inversion if needed
            if INVERT_YAW:
                yaw = -yaw
            if INVERT_PITCH:
                pitch = -pitch
            
            # Apply calibration offset (if calibrated)
            if calibrated:
                yaw -= calibration_yaw
                pitch -= calibration_pitch
                roll -= calibration_roll
            
            # Store raw value for visualization
            raw_yaw_value = yaw
            
            # =====================================
            # APPLY YAW CUSTOM CURVE
            # =====================================
            # This is where the magic happens - binary on/off effect
            yaw = apply_yaw_curve(yaw)
            mapped_yaw_value = yaw
            
            # =====================================
            # PROCESS PITCH (dead zone and limits)
            # =====================================
            
            # Dead zone: ignore small movements
            if abs(pitch) < PITCH_DEAD_ZONE:
                pitch = 0.0
            
            # Limit maximum pitch angle
            if pitch > PITCH_MAX_LIMIT:
                pitch = PITCH_MAX_LIMIT
            elif pitch < -PITCH_MAX_LIMIT:
                pitch = -PITCH_MAX_LIMIT
            
            # =====================================
            # SMOOTHING (low-pass filter)
            # =====================================
            # Prevents jittery movements
            smoothed_yaw = smoothed_yaw * (1 - SMOOTHING_FACTOR) + yaw * SMOOTHING_FACTOR
            smoothed_pitch = smoothed_pitch * (1 - SMOOTHING_FACTOR) + pitch * SMOOTHING_FACTOR
            smoothed_roll = smoothed_roll * (1 - SMOOTHING_FACTOR) + roll * SMOOTHING_FACTOR
            
            # =====================================
            # SEND UDP DATA TO OPENTRACK
            # =====================================
            # Freetrack 2.0 protocol expects 6 doubles in order:
            # [X, Y, Z, Yaw, Pitch, Roll]
            # X,Y,Z are position (mm) - we keep them at 0 (center)
            
            data = struct.pack('dddddd',
                            0.0,                          # X position (mm)
                            0.0,                          # Y position (mm)
                            0.0,                          # Z position (mm)
                            float(smoothed_yaw),          # Yaw (degrees)
                            float(smoothed_pitch),        # Pitch (degrees)
                            float(smoothed_roll))         # Roll (degrees)
            
            sock.sendto(data, (UDP_IP, UDP_PORT))
            
            # =====================================
            # VISUALIZATION (on screen)
            # =====================================
            
            # Draw vertical center line
            cv2.line(black_frame, (ear_center_x, 0), (ear_center_x, h), (50, 50, 50), 1)
            
            # ----- Yaw visualization bar -----
            bar_center_x = w // 2
            bar_width = 200
            
            # Calculate bar position based on current yaw
            bar_x = int(bar_center_x + (smoothed_yaw / YAW_OUTPUT_VALUE) * bar_width)
            bar_x = np.clip(bar_x, bar_center_x - bar_width, bar_center_x + bar_width)
            
            # Draw dead zone area (center gray zone)
            dead_zone_width = int((YAW_DEAD_ZONE / YAW_OUTPUT_VALUE) * bar_width)
            cv2.rectangle(black_frame, 
                         (bar_center_x - dead_zone_width, 25), 
                         (bar_center_x + dead_zone_width, 45), 
                         (30, 30, 30), -1)  # Dark gray
            
            # Draw bar background
            cv2.rectangle(black_frame, (bar_center_x - bar_width, 30), 
                         (bar_center_x + bar_width, 40), (50, 50, 50), 1)
            
            # Draw current position
            cv2.rectangle(black_frame, (bar_x - 5, 25), (bar_x + 5, 45), (255, 255, 255), -1)
            
            # Draw text labels
            cv2.putText(black_frame, f"-{YAW_OUTPUT_VALUE:.0f}°", (bar_center_x - bar_width - 40, 35), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (100, 100, 100), 1)
            cv2.putText(black_frame, f"+{YAW_OUTPUT_VALUE:.0f}°", (bar_center_x + bar_width + 10, 35), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (100, 100, 100), 1)
            cv2.putText(black_frame, "DEAD ZONE", (bar_center_x - 40, 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (100, 100, 100), 1)
            
            # ----- Value displays -----
            # Color coding: gray when in dead zone, cyan when active
            yaw_color = (100, 100, 100) if abs(smoothed_yaw) < 0.1 else (255, 255, 0)
            pitch_color = (100, 100, 100) if abs(smoothed_pitch) < 0.1 else (255, 255, 0)
            
            # Show raw and mapped values for debugging
            cv2.putText(black_frame, f"Yaw raw: {raw_yaw_value:+5.1f}°", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)
            cv2.putText(black_frame, f"Yaw out: {smoothed_yaw:+5.1f}°", (10, 50), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, yaw_color, 1)
            cv2.putText(black_frame, f"Pitch: {smoothed_pitch:+5.1f}°", (10, 70), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, pitch_color, 1)
            
            # Calibration indicator
            if calibrated:
                cv2.putText(black_frame, "CAL", (w-60, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)
            
            # Console output every 30 frames
            if frame_count % 30 == 0:
                cal = " [CAL]" if calibrated else ""
                print(f"Frame {frame_count:5d} | Yaw: {raw_yaw_value:+6.1f}° → {smoothed_yaw:+6.1f}° | Pitch: {smoothed_pitch:+6.1f}°{cal}")
            
    else:
        # No face detected
        cv2.putText(black_frame, "NO FACE DETECTED", (150, 240), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (50, 50, 50), 2)
        
        # Send zeros when no face
        data = struct.pack('dddddd', 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        sock.sendto(data, (UDP_IP, UDP_PORT))
    
    # Display the frame
    cv2.imshow("Face Tracking - Binary Yaw Mode", black_frame)
    
    # =====================================
    # KEYBOARD CONTROLS
    # =====================================
    key = cv2.waitKey(1) & 0xFF
    if key == 27:  # ESC key
        break
    elif key == ord('c') or key == ord('C'):
        # Calibrate: set current position as center
        if results.face_landmarks:
            calibration_yaw = yaw_raw * YAW_SENSITIVITY
            calibration_pitch = pitch_raw * PITCH_SENSITIVITY
            calibration_roll = roll_raw * ROLL_SENSITIVITY
            calibrated = True
            print(f"\n✓ Calibrated! Current position set as center")
        else:
            print("\n✗ No face detected for calibration")
    elif key == ord('r') or key == ord('R'):
        # Reset calibration
        calibrated = False
        calibration_yaw = calibration_pitch = calibration_roll = 0.0
        smoothed_yaw = smoothed_pitch = smoothed_roll = 0.0
        print("\n✓ Reset complete")

# ======================================
# CLEANUP
# ======================================
cap.release()
cv2.destroyAllWindows()
sock.close()
print("\n=== TRACKING STOPPED ===")