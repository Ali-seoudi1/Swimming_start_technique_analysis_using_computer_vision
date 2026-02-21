import cv2
import mediapipe as mp
import os


# Initialize MediaPipe Pose
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(static_image_mode=True, min_detection_confidence=0.5, min_tracking_confidence=0.5)

# Initialize MediaPipe drawing utilities
mp_drawing = mp.solutions.drawing_utils

# Define custom connections for side-view skeleton
LEFT_SIDE_CONNECTIONS = [
    # Upper body (left side)
    (11, 13),  # Left shoulder to left elbow
    (13, 15),  # Left elbow to left wrist
    # Lower body (left side)
    (23, 25),  # Left hip to left knee
    (25, 27),  # Left knee to left ankle
    (27, 31),  # Left ankle to left foot index
    # Body midline
    (11, 23),  # Left shoulder to left hip
]

RIGHT_SIDE_CONNECTIONS = [
    # Upper body (right side)
    (12, 14),  # Right shoulder to right elbow
    (14, 16),  # Right elbow to right wriststatic/reference_start.mp4
    # Lower body (right side)
    (24, 26),  # Right hip to right knee
    (26, 28),  # Right knee to right ankle
    (28, 32),  # Right ankle to right foot index
    # Body midline
    (12, 24),  # Right shoulder to right hip
]

# Open the video file
video_path = "testw.mp4"  # Replace with your video file path
cap = cv2.VideoCapture(video_path)

# Create an output folder to save frames
output_folder = "output_frames1"
os.makedirs(output_folder, exist_ok=True)

# Get video properties
fps = int(cap.get(cv2.CAP_PROP_FPS))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# Frame counter
frame_count = 0

while cap.isOpened():
    # Read a frame from the video
    success, frame = cap.read()
    if not success:
        break

    # Convert the frame to RGB (MediaPipe requires RGB images)
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Process the frame with MediaPipe Pose
    results = pose.process(frame_rgb)

    # Draw the side-view skeleton on the frame
    if results.pose_landmarks:
        # Get the x-coordinates of the shoulders
        left_shoulder_x = results.pose_landmarks.landmark[11].x  # Left shoulder
        right_shoulder_x = results.pose_landmarks.landmark[12].x  # Right shoulder

        # Determine the near side (the side with the smaller x-coordinate)
        if left_shoulder_x < right_shoulder_x:
            near_side = "left"
            near_side_landmarks = [11, 13, 15, 23, 25, 27, 31]  # Left-side landmarks
            connections = LEFT_SIDE_CONNECTIONS  # Use left-side connections
        else:
            near_side = "right"
            near_side_landmarks = [12, 14, 16, 24, 26, 28, 32]  # Right-side landmarks
            connections = RIGHT_SIDE_CONNECTIONS  # Use right-side connections

        # Create a copy of the landmarks list
        side_landmarks = results.pose_landmarks

        # Hide landmarks not needed for the near side
        for idx in range(33):  # Iterate through all landmarks
            if idx not in near_side_landmarks:  # Keep only near-side landmarks
                side_landmarks.landmark[idx].visibility = 0  # Hide other landmarks

        # Draw landmarks and connections
        mp_drawing.draw_landmarks(
            frame,  # Image to draw on
            side_landmarks,  # Filtered landmarks (near side)
            connections,  # Use the appropriate connections
            mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),  # Landmark color (green)
            mp_drawing.DrawingSpec(color=(255, 0, 0), thickness=2, circle_radius=2)  # Connection color (blue)
        )

    # Save the processed frame as an image
    output_frame_path = os.path.join(output_folder, f"frame_{frame_count:04d}.jpg")
    cv2.imwrite(output_frame_path, frame)

    # Increment frame counter
    frame_count += 1

    # Display the frame
    cv2.imshow('Side-View Skeleton', frame)

    # Exit on 'q' key press
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()

print(f"Processed {frame_count} frames. Frames saved to: {output_folder}")