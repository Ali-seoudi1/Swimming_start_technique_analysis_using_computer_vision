import cv2
import mediapipe as mp
import os
import numpy as np

# Initialize MediaPipe Pose
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(static_image_mode=False, min_detection_confidence=0.5, min_tracking_confidence=0.5)

# Initialize MediaPipe drawing utilities
mp_drawing = mp.solutions.drawing_utils

# Define custom connections for side-view skeleton (right side)
SIDE_VIEW_CONNECTIONS = [
    # Upper body (right side)
    (11, 13),  # Right shoulder to right elbow
    (13, 15),  # Right elbow to right wrist
    # Lower body (right side)
    (23, 25),  # Right hip to right knee
    (25, 27),  # Right knee to right ankle
    (29, 31),  # Right heel to right foot index
    # Body midline
    (11, 23),  # Right shoulder to right hip
]

# Open the video file
video_path = "input_video5.mp4"  # Replace with your video file path
cap = cv2.VideoCapture(video_path)

# Create an output folder to save frames
output_folder = "output_frames"
os.makedirs(output_folder, exist_ok=True)

# Get video properties
fps = int(cap.get(cv2.CAP_PROP_FPS))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# Define the output video writer
output_path = "output_video.mp4"
fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # Codec for .mp4 files
out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

# List to store landmark coordinates for interpolation
landmark_data = []

# Frame counter
frame_count = 0

# Function to interpolate missing landmarks
def interpolate_landmarks(landmark_data):
    # Convert the list to a NumPy array
    landmark_array = np.array(landmark_data, dtype=object)

    # Iterate over each landmark
    for landmark_idx in range(1, landmark_array.shape[1]):
        # Find missing indices
        missing_indices = np.where(landmark_array[:, landmark_idx] == None)[0]

        for idx in missing_indices:
            prev_idx = idx - 1
            next_idx = idx + 1

            # Find the nearest previous valid landmark
            while prev_idx >= 0 and landmark_array[prev_idx, landmark_idx] == None:
                prev_idx -= 1

            # Find the nearest next valid landmark
            while next_idx < landmark_array.shape[0] and landmark_array[next_idx, landmark_idx] == None:
                next_idx += 1

            # Case 1: Interpolation when both prev and next exist
            if prev_idx >= 0 and next_idx < landmark_array.shape[0]:
                prev_value = landmark_array[prev_idx, landmark_idx]
                next_value = landmark_array[next_idx, landmark_idx]
                landmark_array[idx, landmark_idx] = (prev_value + next_value) / 2  # Linear interpolation
            
            # Case 2: No future point, use last known value (hold previous)
            elif prev_idx >= 0:
                landmark_array[idx, landmark_idx] = landmark_array[prev_idx, landmark_idx]

            # Case 3: No previous value, use next valid value (rare case)
            elif next_idx < landmark_array.shape[0]:
                landmark_array[idx, landmark_idx] = landmark_array[next_idx, landmark_idx]

    return landmark_array

# Process the video and extract landmarks
while cap.isOpened():
    # Read a frame from the video
    success, frame = cap.read()
    if not success:
        break

    # Convert the frame to RGB (MediaPipe requires RGB images)
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Process the frame with MediaPipe Pose
    results = pose.process(frame_rgb)

    # Initialize landmark coordinates for the current frame
    current_landmarks = [frame_count]

    if results.pose_landmarks:
        # Extract (x, y) coordinates for each landmark
        for landmark in results.pose_landmarks.landmark:
            current_landmarks.append(landmark.x)  # Normalized x coordinate (0 to 1)
            current_landmarks.append(landmark.y)  # Normalized y coordinate (0 to 1)
    else:
        # If no landmarks are detected, fill with None
        for _ in range(33):
            current_landmarks.append(None)
            current_landmarks.append(None)

    # Add current landmarks to the list for interpolation
    landmark_data.append(current_landmarks)

    # Increment frame counter
    frame_count += 1

# Release resources
cap.release()
out.release()
cv2.destroyAllWindows()

# Interpolate missing landmarks
interpolated_landmarks = interpolate_landmarks(landmark_data)

# Reopen the video and draw the skeleton using interpolated landmarks
cap = cv2.VideoCapture(video_path)
frame_count = 0

while cap.isOpened():
    # Read a frame from the video
    success, frame = cap.read()
    if not success:
        break

    # Get interpolated landmarks for the current frame
    current_landmarks = interpolated_landmarks[frame_count]

    # Create a NormalizedLandmarkList object
    from mediapipe.framework.formats import landmark_pb2
    pose_landmarks = landmark_pb2.NormalizedLandmarkList()

    for landmark_idx in range(33):
        x = current_landmarks[1 + 2 * landmark_idx]
        y = current_landmarks[2 + 2 * landmark_idx]
        if x is not None and y is not None:
            pose_landmarks.landmark.append(
                landmark_pb2.NormalizedLandmark(x=x, y=y, z=0)
            )
        else:
            pose_landmarks.landmark.append(
                landmark_pb2.NormalizedLandmark(x=0, y=0, z=0)  # Default to (0,0,0) if missing
            )

    # Draw the side-view skeleton on the frame
    # Draw only selected landmarks (dots) and connections
    for connection in SIDE_VIEW_CONNECTIONS:
        start_idx, end_idx = connection
        start_landmark = pose_landmarks.landmark[start_idx]
        end_landmark = pose_landmarks.landmark[end_idx]

        if start_landmark.x > 0 and start_landmark.y > 0 and end_landmark.x > 0 and end_landmark.y > 0:
            # Convert normalized coordinates to pixel coordinates
            h, w, _ = frame.shape
            start_point = (int(start_landmark.x * w), int(start_landmark.y * h))
            end_point = (int(end_landmark.x * w), int(end_landmark.y * h))

            # Draw connection line
            cv2.line(frame, start_point, end_point, (255, 0, 0), 2)  # Blue color for connections

            # Draw dots for the landmarks in SIDE_VIEW_CONNECTIONS only
            cv2.circle(frame, start_point, 4, (0, 255, 0), -1)  # Green dots
            cv2.circle(frame, end_point, 4, (0, 255, 0), -1)    # Green dots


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

print(f"Processed {frame_count} frames with interpolated landmarks.")