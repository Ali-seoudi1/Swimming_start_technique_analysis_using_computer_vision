from flask import Flask, render_template, request, redirect, url_for, session
import os
from skeleton_analyzer import (
    find_best_match_frame,
    synchronize_videos,
    draw_side_view_skeleton,
    generate_heatmap,
    generate_time_based_graph_reference,
    generate_time_based_graph
)
import cv2
import numpy as np

app = Flask(__name__)
app.secret_key = 'your_secret_key'  # Required for session management
UPLOAD_FOLDER = "static/uploads"
RESULT_FOLDER = "static/results"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["RESULT_FOLDER"] = RESULT_FOLDER

# Ensure directories exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

# Video file paths for different categories
VIDEO_FILES = {
    "start": "new1.mp4",
    "streamline": "reference_streamline.mp4",
    "stroke": "reference_stroke.mp4"
}

# ===========================
# ROUTES
# ===========================

@app.route("/")
def home():
    return render_template("startIndex.html")


@app.route('/analyze')
def analyze():
    return render_template('analyze.html')


@app.route('/analysis')
def mistakes():
    return render_template('analysis.html')


@app.route('/analyze/<category>')
def analyze_category(category):
    if category in VIDEO_FILES:
        video_path = VIDEO_FILES[category]
        return render_template('analyze_video.html', category=category.capitalize(), video_path=video_path)
    else:
        return "Invalid category", 404


# ===========================
# UPLOAD HANDLING
# ===========================

@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return "No file part"

    file = request.files['file']
    if file.filename == '':
        return "No selected file"

    # Save the uploaded file
    upload_path = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
    file.save(upload_path)

    # Store the path in session for synchronization
    session['user_video_path'] = upload_path

    # Reference frame path
    ref_frame_path = os.path.join("static", "reference_frame1.jpg")
    best_frame, angles_data, error = find_best_match_frame(upload_path, ref_frame_path)

    if best_frame is not None:
        # Draw skeleton on best match frame
        processed_frame = draw_side_view_skeleton(best_frame)

        # Save the processed image
        output_path = os.path.join("static", "best_match.jpg")
        cv2.imwrite(output_path, processed_frame)

        # Calculate angle differences
        angle_differences = {}
        if angles_data and 'reference' in angles_data and 'user' in angles_data:
            for joint in angles_data['reference']:
                ref_angle = angles_data['reference'][joint]
                user_angle = angles_data['user'].get(joint, 0)
                angle_differences[joint] = {
                    'reference': round(ref_angle, 1),
                    'user': round(user_angle, 1),
                    'difference': round(abs(ref_angle - user_angle), 1)
                }

        # Generate visualizations
        has_mistakes = any(data['difference'] > 25 for data in angle_differences.values())
        generate_heatmap(angle_differences, save_path='static/heatmap.jpg')
        #generate_time_based_graph(upload_path, save_path='static/time_analysis.jpg')
        #generate_time_based_graph_reference('static/new1.mp4', save_path='static/time_analysis_reference.jpg')

        # Render the analysis page
        return render_template("analysis.html", 
                               ref_image="reference_frame1.jpg", 
                               user_image="best_match.jpg",
                               heatmap_image="heatmap.jpg",
                               angles=angle_differences if angle_differences else None,
                               has_mistakes=has_mistakes
                               )
    else:
        return error


# ===========================
# SYNCHRONIZATION ROUTE
# ===========================

#@app.route('/synchronize')
#def synchronize():
    # Retrieve the uploaded user video path from the session
    user_video_path = session.get('user_video_path')
    
    # Handle the case where the user didn't upload a video
    if not user_video_path or not os.path.exists(user_video_path):
        return "No uploaded video found. Please upload a video first."

    # Paths for synchronization
    reference_video_path = 'static/new1.mp4'
    output_path = os.path.join('static/synchronized.mp4')

    # Perform synchronization
    synchronize_videos(user_video_path, reference_video_path, output_path)

    # Render the synchronization page
    return render_template("synchronize.html", video_path="synchronized.mp4")


# ===========================
# RUN APP
# ===========================

if __name__ == "__main__":
    app.run(debug=True)
