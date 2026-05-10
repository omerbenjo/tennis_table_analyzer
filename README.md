Table Tennis Match Analyzer - Computer Vision Project

Introduction
This project provide a complete system for analyzing table tennis matches using Computer Vision. The system track players (using skeletons), the ball, and the scoreboard in real time to generate statistics and visual insights like heatmaps and score charts.

Key Features

Player Tracking: Uses YOLOv11-pose model to detect players and draw skeletons.

Ball Detection: Dual-layer detection using a custom Roboflow model with a local YOLOv11 fallback for better reliability.

Advanced Scoreboard OCR: A robust OCR pipeline that use Otsu's thresholding and image splitting to read the score and ignore visual noise (like the server indicator).

Automated Data Cleaning: Filters out close-ups and replays to keep only actual gameplay data.

Visual Analytics: Generates player/ball heatmaps and score progression charts automatically.

Installation

Install Tesseract OCR:

On macOS: brew install tesseract

Ensure pytesseract can find the path.

Install Python Dependencies:
pip install -r requirements.txt

Environment Setup:
Create a .env file and add your Roboflow API Key:
ROBOFLOW_API_KEY=your_key_here
Note: If no key is provided, the system will use the local YOLO model for the ball.

Usage

Place your video file named input.mp4 in the root directory and run:
python table_tennis_analyzer.py

The script will process the video and generate:

Table_Tennis_5Min_Analysis.mp4: The annotated video.

analysis_data_5min.csv: Raw detection data.

score_chart.png, player_heatmap.png, ball_heatmap.png: Final visualizations.

Technical Highlights

OCR Robustness: The system splits the scoreboard ROI into two rows to increase Tesseract accuracy and uses a custom filter to remove the "4" noise often caused by the blue server triangle.

Coordinate System: The ROI for the scoreboard is optimized at (370, 850) to capture only digits and avoid flags or names.

Performance: Uses GPU acceleration (MPS/CUDA) when available for faster YOLO inference.

Project Structure

table_tennis_analyzer.py: The main analysis engine.

clean_csv.py: Logic for filtering non-gameplay frames.

requirements.txt: List of necessary Python libraries.