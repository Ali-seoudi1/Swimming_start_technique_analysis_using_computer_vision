import cv2
import mediapipe as mp
import numpy as np
import math
import matplotlib.pyplot as plt
import seaborn as sns
import os
import numpy as np

mp_pose = mp.solutions.pose

def calculate_angle(a, b, c):
    """Calculate the angle between three points (in 2D space)"""
    a = np.array(a[:2])  # First point (x,y)
    b = np.array(b[:2])  # Mid point (x,y)
    c = np.array(c[:2])  # End point (x,y)
    
    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    angle = np.abs(radians*180.0/np.pi)
    
    if angle > 180.0:
        angle = 360 - angle
        
    return angle


def synchronize_videos(user_video_path, reference_video_path, output_path="static/synchronized.mp4"):
    print(f"User Video Path: {user_video_path}")
    print(f"Reference Video Path: {reference_video_path}")
    print(f"Output Path: {output_path}")
    
    cap_user = cv2.VideoCapture(user_video_path)
    cap_ref = cv2.VideoCapture(reference_video_path)

    # Check if both videos are opened correctly
    if not cap_user.isOpened():
        print("Error: Cannot open user video!")
    if not cap_ref.isOpened():
        print("Error: Cannot open reference video!")
    
    fps_user = cap_user.get(cv2.CAP_PROP_FPS)
    fps_ref = cap_ref.get(cv2.CAP_PROP_FPS)
    fps = min(fps_user, fps_ref)
    width = int(cap_ref.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap_ref.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print(f"FPS (User, Ref, Final): {fps_user}, {fps_ref}, {fps}")
    print(f"Resolution (Width x Height): {width} x {height}")

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width * 2, height))

    frame_count = 0

    while True:
        ret_user, frame_user = cap_user.read()
        ret_ref, frame_ref = cap_ref.read()

        if not ret_user or not ret_ref:
            print(f"Frame reading stopped at frame {frame_count}")
            break

        if frame_user is None or frame_ref is None:
            print(f"Empty frame detected at frame {frame_count}")
            continue
        
        # Resize frames to match
        frame_user = cv2.resize(frame_user, (width, height))
        frame_ref = cv2.resize(frame_ref, (width, height))

        # Concatenate frames side by side
        synchronized_frame = np.hstack((frame_ref, frame_user))

        # Display timestamp
        timestamp = cap_ref.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        cv2.putText(synchronized_frame, f"Time: {timestamp:.2f}s", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        # Debug: Save first 3 frames to disk to check
        if frame_count < 3:
            cv2.imwrite(f"static/debug_frame_{frame_count}.jpg", synchronized_frame)


        out.write(synchronized_frame)
        frame_count += 1
    
    print(f"Total frames written: {frame_count}")

    cap_user.release()
    cap_ref.release()
    out.release()

    # Check if the file is actually created and its size
    if os.path.exists(output_path):
        print(f"Video written successfully at {output_path}. Size: {os.path.getsize(output_path)} bytes")
    else:
        print("Error: Video file was not created!")

def generate_time_based_graph(video_path, save_path='static/time_analysis.jpg'):
    cap = cv2.VideoCapture(video_path)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    times = []
    shoulder_angles = []
    hip_angles = []
    knee_angles = []

    frame_number = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Calculate timestamp in seconds
        timestamp = frame_number / fps
        times.append(timestamp)

        # Extract landmarks and angles
        landmarks = extract_pose_landmarks(frame)
        if landmarks is not None:
            angles = extract_joint_angles(landmarks)
            shoulder_angles.append(angles.get('left_shoulder', np.nan))
            hip_angles.append(angles.get('left_hip', np.nan))
            knee_angles.append(angles.get('left_knee', np.nan))
        else:
            shoulder_angles.append(np.nan)
            hip_angles.append(np.nan)
            knee_angles.append(np.nan)

        frame_number += 1

    cap.release()

    # Plotting the time-based graph
    plt.figure(figsize=(10, 5))
    plt.plot(times, shoulder_angles, label="Left Shoulder Angle", color="blue")
    plt.plot(times, hip_angles, label="Left Hip Angle", color="green")
    plt.plot(times, knee_angles, label="Left Knee Angle", color="red")
    plt.xlabel("Time (s)")
    plt.ylabel("Angle (°)")
    plt.title("Time-Based Joint Angle Analysis")
    plt.legend()
    plt.grid(True)

    # Save the graph to a file
    plt.savefig(save_path)
    plt.close()


def generate_time_based_graph_reference(video_path, save_path='static/time_analysis_reference.jpg'):
    cap = cv2.VideoCapture(video_path)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    times = []
    shoulder_angles = []
    hip_angles = []
    knee_angles = []

    frame_number = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Calculate timestamp in seconds
        timestamp = frame_number / fps
        times.append(timestamp)

        # Extract landmarks and angles
        landmarks = extract_pose_landmarks(frame)
        if landmarks is not None:
            angles = extract_joint_angles(landmarks)
            shoulder_angles.append(angles.get('left_shoulder', np.nan))
            hip_angles.append(angles.get('left_hip', np.nan))
            knee_angles.append(angles.get('left_knee', np.nan))
        else:
            shoulder_angles.append(np.nan)
            hip_angles.append(np.nan)
            knee_angles.append(np.nan)

        frame_number += 1

    cap.release()

    # Plotting the time-based graph
    plt.figure(figsize=(10, 5))
    plt.plot(times, shoulder_angles, label="Left Shoulder Angle", color="blue")
    plt.plot(times, hip_angles, label="Left Hip Angle", color="green")
    plt.plot(times, knee_angles, label="Left Knee Angle", color="red")
    plt.xlabel("Time (s)")
    plt.ylabel("Angle (°)")
    plt.title("Time-Based Joint Angle Analysis")
    plt.legend()
    plt.grid(True)

    # Save the graph to a file
    plt.savefig(save_path)
    plt.close()



def generate_heatmap(angle_differences, save_path='static/heatmap.jpg'):
    # Include only left-side joints
    left_joints = {joint: data for joint, data in angle_differences.items() if 'left' in joint}

    # Sort joints by descending difference (worst to best)
    sorted_joints = sorted(left_joints.items(), key=lambda item: item[1]['difference'], reverse=True)

    # Format joint names: remove "left_" prefix
    joint_names = [joint.replace('left_', '') for joint, _ in sorted_joints]
    differences = [data['difference'] for _, data in sorted_joints]

    # Plot
    plt.figure(figsize=(12, 3))
    sns.heatmap(
        np.array([differences]),
        cmap='RdYlGn_r',  # red (bad) to green (good)
        vmin=0, vmax=90,
        cbar_kws={'label': 'Angle Difference (°)'},
        xticklabels=False
    )

    # Adjust labels (no "left_" prefix)
    plt.xticks(ticks=np.arange(len(joint_names)) + 0.5, labels=joint_names, rotation=45, ha='right')
    plt.yticks([], [])
    plt.tight_layout()

    # Save to static folder
    plt.savefig(save_path)
    plt.close()


def extract_joint_angles(landmarks):
    """Calculate key joint angles from landmarks"""
    if landmarks is None:
        return None
    
    angles = {}
    
    # Shoulder angle (11-13-15 for left, 12-14-16 for right)
    if len(landmarks) > 15:
        angles['left_shoulder'] = calculate_angle(landmarks[11], landmarks[13], landmarks[15])
        angles['right_shoulder'] = calculate_angle(landmarks[12], landmarks[14], landmarks[16])
    
    # Hip angle (23-25-27 for left, 24-26-28 for right)
    if len(landmarks) > 27:
        angles['left_hip'] = calculate_angle(landmarks[23], landmarks[25], landmarks[27])
        angles['right_hip'] = calculate_angle(landmarks[24], landmarks[26], landmarks[28])
    
    # Knee angle (25-27-31 for left, 26-28-32 for right)
    if len(landmarks) > 31:
        angles['left_knee'] = calculate_angle(landmarks[25], landmarks[27], landmarks[31])
        angles['right_knee'] = calculate_angle(landmarks[26], landmarks[28], landmarks[32])

    # Elbow angle (13-15-19 for left, 14-16-20 for right)
    if len(landmarks) > 19:
        angles['left_elbow'] = calculate_angle(landmarks[13], landmarks[15], landmarks[19])
        angles['right_elbow'] = calculate_angle(landmarks[14], landmarks[16], landmarks[20])

    # Ankle angle (27-31-29 for left, 28-32-30 for right)
    if len(landmarks) > 31:
        angles['left_ankle'] = calculate_angle(landmarks[27], landmarks[31], landmarks[29])
        angles['right_ankle'] = calculate_angle(landmarks[28], landmarks[32], landmarks[30])
    
    return angles


def extract_pose_landmarks(image):
    with mp_pose.Pose(static_image_mode=True, min_detection_confidence=0.5) as pose:
        results = pose.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        if results.pose_landmarks:
            landmarks = []
            for lm in results.pose_landmarks.landmark:
                landmarks.append([lm.x, lm.y, lm.z, lm.visibility])
            return np.array(landmarks)
        else:
            return None

def calculate_pose_similarity(landmarks1, landmarks2):
    if landmarks1 is None or landmarks2 is None:
        return float('inf')
    return np.linalg.norm(landmarks1[:, :2] - landmarks2[:, :2])  # compare X and Y only

def calculate_angle_similarity(angles1, angles2):
    """Compare two sets of joint angles and return mean absolute difference"""
    if angles1 is None or angles2 is None:
        return float('inf')
    
    common_joints = set(angles1.keys()) & set(angles2.keys())
    if not common_joints:
        return float('inf')

    differences = [abs(angles1[joint] - angles2[joint]) for joint in common_joints]
    return sum(differences) / len(differences)


def draw_side_view_skeleton(frame):
    mp_pose = mp.solutions.pose
    mp_drawing = mp.solutions.drawing_utils

    pose = mp_pose.Pose(static_image_mode=True, min_detection_confidence=0.5)
    results = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    if results.pose_landmarks:
        left_shoulder_x = results.pose_landmarks.landmark[11].x
        right_shoulder_x = results.pose_landmarks.landmark[12].x

        if left_shoulder_x < right_shoulder_x:
            near_side_landmarks = [11, 13, 15, 23, 25, 27, 31]
            connections = [
                (11, 13), (13, 15), (23, 25), (25, 27), (27, 31), (11, 23)
            ]
        else:
            near_side_landmarks = [12, 14, 16, 24, 26, 28, 32]
            connections = [
                (12, 14), (14, 16), (24, 26), (26, 28), (28, 32), (12, 24)
            ]

        side_landmarks = results.pose_landmarks
        for idx in range(33):
            if idx not in near_side_landmarks:
                side_landmarks.landmark[idx].visibility = 0

        mp_drawing.draw_landmarks(
            frame,
            side_landmarks,
            connections,
            mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
            mp_drawing.DrawingSpec(color=(255, 0, 0), thickness=2, circle_radius=2)
        )

    return frame

def find_best_match_frame(video_path, ref_frame_path):
    cap = cv2.VideoCapture(video_path)
    ref_image = cv2.imread(ref_frame_path)
    if ref_image is None:
        return None, None, "Reference frame not found."

    ref_landmarks = extract_pose_landmarks(ref_image)
    if ref_landmarks is None:
        return None, None, "Could not detect pose in reference frame."

    ref_angles = extract_joint_angles(ref_landmarks)
    if ref_angles is None:
        return None, None, "Could not calculate angles for reference pose."

    best_similarity = float('inf')
    best_frame = None
    best_angles = None

    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        user_landmarks = extract_pose_landmarks(frame)
        similarity = calculate_pose_similarity(ref_landmarks, user_landmarks)

        if similarity < best_similarity:
            best_similarity = similarity
            best_frame = frame.copy()
            best_angles = extract_joint_angles(user_landmarks)

        frame_count += 1

    cap.release()

    if best_frame is not None and best_angles is not None:
        return best_frame, {'reference': ref_angles, 'user': best_angles}, None
    else:
        return None, None, "No pose detected in user's video."