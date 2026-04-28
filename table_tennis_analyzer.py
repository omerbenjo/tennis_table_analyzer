import cv2
import csv
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
from ultralytics import YOLO
import easyocr
import re, sys
import ssl
import os
import shutil
from roboflow import Roboflow
import torch
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Get Roboflow API key from environment
ROBOFLOW_API_KEY = os.getenv('ROBOFLOW_API_KEY')
if ROBOFLOW_API_KEY is None:
    raise ValueError(
        "Roboflow API key not found. Please create a .env file with "
        "ROBOFLOW_API_KEY=your_api_key or set the ROBOFLOW_API_KEY environment variable."
    )

# Fix SSL certificate issues on macOS for EasyOCR model download
try:
    ssl._create_default_https_context = ssl._create_unverified_context
except Exception:
    pass

# --- Workspace Cleanup & Organization ---
# Create debug_output directory structure
debug_dir = "debug_output"
raw_roi_dir = os.path.join(debug_dir, "raw_roi")
processed_roi_dir = os.path.join(debug_dir, "processed_roi")
os.makedirs(raw_roi_dir, exist_ok=True)
os.makedirs(processed_roi_dir, exist_ok=True)

def cleanup_debug_files():
    """Delete all existing files in the root directory that start with debug_scoreboard_."""
    for filename in os.listdir("."):
        if filename.startswith("debug_scoreboard_"):
            try:
                os.remove(filename)
                print(f"Cleaned up: {filename}")
            except Exception as e:
                print(f"Could not remove {filename}: {e}")

# Clean up old debug files
cleanup_debug_files()

START_FRAME = 0
END_FRAME = 600

SKELETON_CONNECTIONS = [
    ([0, 1], (255, 0, 0)),      # nose -> left_eye (blue)
    ([0, 2], (0, 255, 0)),      # nose -> right_eye (green)
    ([1, 3], (255, 255, 0)),   # left_eye -> left_ear (cyan)
    ([2, 4], (0, 255, 255)),   # right_eye -> right_ear (yellow)
    ([5, 6], (255, 0, 255)),   # left_shoulder -> right_shoulder (magenta)
    ([5, 7], (255, 165, 0)),   # left_shoulder -> left_elbow (orange)
    ([7, 9], (255, 128, 0)),   # left_elbow -> left_wrist (dark orange)
    ([6, 8], (128, 0, 128)),  # right_shoulder -> right_elbow (purple)
    ([8, 10], (128, 0, 255)),  # right_elbow -> right_wrist (violet)
    ([5, 11], (0, 255, 128)),  # left_shoulder -> left_hip (teal)
    ([6, 12], (0, 128, 255)), # right_shoulder -> right_hip (olive)
    ([11, 12], (255, 0, 128)),# left_hip -> right_hip (rose)
    ([11, 13], (0, 0, 255)),  # left_hip -> left_knee (red)
    ([13, 15], (255, 0, 0)),  # left_knee -> left_ankle (blue)
    ([12, 14], (0, 128, 128)),# right_hip -> right_knee (dark cyan)
    ([14, 16], (128, 128, 0)),# right_knee -> right_ankle (dark yellow)
]


def is_valid_frame(detections, frame_width, frame_height,
                   min_players=2, max_relative_size=0.15,
                   min_x_distance_ratio=0.25):
    """
    Determine if a frame represents actual gameplay (wide shot with both players).

    Args:
        detections: List of tuples (center_x, center_y, x1, y1, x2, y2, kp)
        frame_width, frame_height: Video dimensions
        min_players: Minimum number of players required (typically 2)
        max_relative_size: Max allowed bounding box area as fraction of total frame
        min_x_distance_ratio: Minimum X distance between players as fraction of frame width

    Returns:
        bool: True if frame is valid gameplay, False if close-up/replay
    """
    if len(detections) != min_players:
        return False

    # Calculate bounding box areas and check they're not too large (not close-ups)
    for center_x, center_y, x1, y1, x2, y2, kp in detections:
        box_area = (x2 - x1) * (y2 - y1)
        frame_area = frame_width * frame_height
        relative_size = box_area / frame_area

        # If any person takes up more than max_relative_size of frame, reject
        if relative_size > max_relative_size:
            return False

    # Check X-distance between the two players
    # They should be reasonably far apart (on opposite sides of the table)
    x_positions = [d[0] for d in detections]
    x_distance = abs(x_positions[0] - x_positions[1])
    min_x_distance = min_x_distance_ratio * frame_width

    if x_distance < min_x_distance:
        return False

    return True


def draw_skeleton(frame, kp_data, box_coords):
    """Draw full colorful skeleton lines connecting joints."""
    x1, y1, x2, y2 = box_coords

    for joint_idx, color in SKELETON_CONNECTIONS:
        idx1, idx2 = joint_idx
        if idx1 < len(kp_data) and idx2 < len(kp_data):
            j1x, j1y = int(kp_data[idx1][0]), int(kp_data[idx1][1])
            j2x, j2y = int(kp_data[idx2][0]), int(kp_data[idx2][1])

            if j1x > 0 and j1y > 0 and j2x > 0 and j2y > 0:
                if x1 <= j1x <= x2 and y1 <= j1y <= y2 and x1 <= j2x <= x2 and y1 <= j2y <= y2:
                    cv2.line(frame, (j1x, j1y), (j2x, j2y), color, 3)

    for joint in kp_data:
        jx, jy = int(joint[0]), int(joint[1])
        if jx > 0 and jy > 0:
            if x1 <= jx <= x2 and y1 <= jy <= y2:
                cv2.circle(frame, (jx, jy), 5, (0, 255, 255), -1)


def parse_ocr_detections(detections, frame_height):
    """
    Row-based scoreboard parsing with spatial column logic.
    Scoreboard has two columns: LEFT 60% = Games, RIGHT 40% = Points.
    Within each column, numbers appear top-to-bottom as: [Player1] [Player2].
    Returns dict with p1_games, p1_points, p2_games, p2_points (None if not detected).
    """
    # Helper: extract ONLY digits using regex, print all detected strings for debugging
    def extract_num(text):
        import re, sys
        # Print every detected string for debugging (flush for real-time output)
        print(f"  OCR detected string: '{text}'", flush=True, file=sys.stdout)
        # Apply OCR error corrections
        t_clean = text.replace("O", "0").replace("o", "0")
        t_clean = t_clean.replace("I", "1").replace("l", "1").replace("|", "1")
        t_clean = "".join(t_clean.split())
        # Use regex to extract ALL digit sequences, take the LAST one
        numbers = re.findall(r"\d+", t_clean)
        if numbers:
            num_str = numbers[-1]
            return int(num_str)
        return None

    items = []  # (y_center, x_center, number)
    for bbox, text, conf in detections:
        if conf < 0.30:  # Lowered threshold for better OCR recall
            continue
        num = extract_num(text)
        if num is None:
            continue
        y = (bbox[0][1] + bbox[2][1]) / 2
        x = (bbox[0][0] + bbox[2][0]) / 2
        items.append((y, x, num))

    if len(items) < 2:
        return None

    items.sort(key=lambda x: x[0])

    y_thresh = 0.015 * frame_height
    rows = []
    cur = [items[0]]
    for it in items[1:]:
        if abs(it[0] - cur[0][0]) <= y_thresh:
            cur.append(it)
        else:
            rows.append(cur)
            cur = [it]
    rows.append(cur)

    if len(rows) < 2:
        return None
    rows = rows[:2]

    all_x = [it[1] for it in items]
    if len(all_x) < 2:
        return None
    x_min, x_max = min(all_x), max(all_x)
    x_range = x_max - x_min
    if x_range < 1:
        return None
    x_split = x_min + 0.60 * x_range

    result = {}
    for row_idx, row in enumerate(rows):
        player_key = "p1" if row_idx == 0 else "p2"
        games = [it[2] for it in row if it[1] <= x_split]
        points = [it[2] for it in row if it[1] > x_split]
        result[f"{player_key}_games"] = games[0] if games else None
        result[f"{player_key}_points"] = points[0] if points else None

    if result["p1_games"] is None and result["p2_games"] is None:
        return None

    return result
def _preprocess_roi_for_ocr(roi_img):
    """
    Pre-process ROI before OCR to improve digit recognition.
    Applies grayscale conversion, thresholding with THRESH_BINARY_INV
    (makes blue background white and white digits black - classic OCR trick),
    and 2x upscaling to enhance small digit recognition.
    """
    # Convert to grayscale
    gray = cv2.cvtColor(roi_img, cv2.COLOR_BGR2GRAY)
    # Apply Gaussian blur to reduce noise
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    # Apply binary threshold with inversion: blue background becomes white,
    # white digits become black - ideal for OCR
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    # Upscale by 2x to help OCR recognize small digits
    h, w = thresh.shape
    upscaled = cv2.resize(thresh, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)
    return upscaled


def _update_score_with_confidence(parsed, score_state, last_known_score, frame_num, last_detected, last_detected_frame):
    """
    Confidence-based score update with monotonic logic.
    Handles OCR glitches by checking if the new score is plausible
    (monotonically non-decreasing) and using confidence to decide.
    """
    # Calculate total scores (games * 10 + points) for monotonic check
    new_p1 = parsed.get('p1_games', score_state['p1_games'])
    new_p2 = parsed.get('p2_games', score_state['p2_games'])
    new_p1p = parsed.get('p1_points', score_state['p1_points'])
    new_p2p = parsed.get('p2_points', score_state['p2_points'])

    # Handle None values from parsed
    if new_p1 is None:
        new_p1 = score_state['p1_games']
    if new_p2 is None:
        new_p2 = score_state['p2_games']
    if new_p1p is None:
        new_p1p = score_state['p1_points']
    if new_p2p is None:
        new_p2p = score_state['p2_points']

    new_p1_calc = new_p1 * 10 + new_p1p
    new_p2_calc = new_p2 * 10 + new_p2p
    old_p1_calc = score_state['p1_games'] * 10 + score_state['p1_points']
    old_p2_calc = score_state['p2_games'] * 10 + score_state['p2_points']

    # Monotonic check: scores should not decrease
    # Individual components must also not decrease (stronger validation)
    if (new_p1_calc >= old_p1_calc and new_p2_calc >= old_p2_calc and
        new_p1 >= score_state['p1_games'] and new_p2 >= score_state['p2_games'] and
        new_p1p >= score_state['p1_points'] and new_p2p >= score_state['p2_points']):
        # Additional plausibility check: score shouldn't jump too much in one frame
        # (max 11 points per frame: 1 game = 10 points + 1 point, or just 1 point)
        p1_jump = new_p1_calc - old_p1_calc
        p2_jump = new_p2_calc - old_p2_calc

        if p1_jump <= 11 and p2_jump <= 11:
            # Update scores - only update last_known_score when we have valid column mapping
            for key in ['p1_games', 'p2_games', 'p1_points', 'p2_points']:
                if parsed[key] is not None:
                    score_state[key] = parsed[key]
            last_known_score.update(score_state)
            return True
        else:
            print(f"REJECTED: Score jump too large - P1: {p1_jump}, P2: {p2_jump}. Detected P1:{new_p1_calc} P2:{new_p2_calc} but current P1:{old_p1_calc} P2:{old_p2_calc}. Check if columns are swapped.", flush=True)
            return False
    else:
        # Log rejection reason
        reasons = []
        if new_p1_calc < old_p1_calc:
            reasons.append(f"P1 decreased {old_p1_calc}->{new_p1_calc}")
        if new_p2_calc < old_p2_calc:
            reasons.append(f"P2 decreased {old_p2_calc}->{new_p2_calc}")
        if new_p1 < score_state['p1_games']:
            reasons.append(f"P1 games decreased")
        if new_p2 < score_state['p2_games']:
            reasons.append(f"P2 games decreased")
        if new_p1p < score_state['p1_points']:
            reasons.append(f"P1 points decreased")
        if new_p2p < score_state['p2_points']:
            reasons.append(f"P2 points decreased")
        print(f"REJECTED: {'; '.join(reasons)}. Detected P1:{new_p1_calc} P2:{new_p2_calc} but current P1:{old_p1_calc} P2:{old_p2_calc}. Check if columns are swapped.", flush=True)
        return False

def analyze_video(input_path, output_video_path, output_csv_path):
    # Use YOLOv11 for player detection
    model = YOLO("yolo11n-pose.pt")

    # GPU Acceleration: Explicitly set device for YOLO
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model.to(device)

    cap = cv2.VideoCapture(input_path)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))

    # Initialize EasyOCR reader with GPU acceleration (MPS on Mac)
    try:
        ocr_reader = easyocr.Reader(['en'], gpu=True)
    except Exception as e:
        print(f"Warning: EasyOCR init failed ({e}); OCR disabled.")
        ocr_reader = None

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if END_FRAME == 0:
        end_frame = total_frames
    else:
        end_frame = min(END_FRAME, total_frames)

    fourcc = cv2.VideoWriter_fourcc(*'avc1')
    out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))

    csv_file = open(output_csv_path, 'w', newline='')
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(['frame', 'player1_x', 'player1_y', 'player2_x', 'player2_y', 'ball_x', 'ball_y', 'p1_score', 'p2_score'])

    # Scoreboard ROI (bottom-left where numbers are) - TIGHTER FOCUS on blue score boxes
    roi_x = int(width * 0.02)
    roi_y = int(height * 0.80)
    roi_w = int(width * 0.22)   # Increased to give numbers more space
    roi_h = int(height * 0.15)  # Increased to prevent cutting off digits
    score_state = {'p1_games': 0, 'p2_games': 0, 'p1_points': 0, 'p2_points': 0}
    last_known_score = {'p1_games': 0, 'p2_games': 0, 'p1_points': 0, 'p2_points': 0}
    # Temporal smoothing: track last detected numbers for consecutive frame validation
    last_detected = {'p1_games': None, 'p2_games': None, 'p1_points': None, 'p2_points': None}
    last_detected_frame = {'p1_games': -100, 'p2_games': -100, 'p1_points': -100, 'p2_points': -100}

    # Ball tracking state
    last_ball_pos = None
    ball_trail = []  # For trajectory trail effect
    ball_detection_interval = 2  # frames between ball detections
    # Ball speed tracking
    prev_ball_pos = None
    pixels_per_meter = width / 1.525  # Table width is 1.525m

    # Initialize Roboflow API client for ball detection (primary)
    roboflow_client = None
    try:
        rf = Roboflow(api_key=ROBOFLOW_API_KEY)
        # Use workspace 'omers-workspace-9riz7', project 'my-first-project-emlbz' version 1
        project = rf.workspace('omers-workspace-9riz7').project('my-first-project-emlbz')
        roboflow_client = project.version(1).model
        print("Roboflow API client initialized for ball detection")
    except Exception as e:
        print(f"Warning: Roboflow API initialization failed ({e}). Will rely on local fallback only.")

    # Try to load a local ball detection model (YOLOv11) as fallback
    ball_model = None
    try:
        ball_model = YOLO("yolov11n.pt")
        ball_model.to(device)
        print("Local YOLOv11 model loaded for ball detection (fallback)")
    except Exception as e:
        print(f"Local ball model not available ({e}). Roboflow API will be the only ball detection method.")
        ball_model = None

    # Batch frame buffer for API-based ball detection
    batch_frames = []
    batch_indices = []
    BATCH_SIZE = 8  # Process multiple frames in one API call

    cap.set(cv2.CAP_PROP_POS_FRAMES, START_FRAME)

    frame_num = START_FRAME
    while frame_num < end_frame:
        ret, frame = cap.read()
        if not ret:
            break

        # --- Scoreboard OCR (every 30 frames for speed) ---
        if ocr_reader is not None and frame_num % 30 == 0:
            fh, fw = frame.shape[:2]
            y1 = roi_y
            y2 = min(roi_y + roi_h, fh)
            x1 = roi_x
            x2 = min(roi_x + roi_w, fw)
            if y2 > y1 and x2 > x1:
                roi_img = frame[y1:y2, x1:x2]
                # OCR Pre-processing: grayscale + threshold before calling readtext
                roi_processed = _preprocess_roi_for_ocr(roi_img)
                # Save debug images (both raw and pre-processed) for Frame 0 and every 500 frames
                if True:  # Save every OCR attempt for debugging
                    cv2.imwrite(os.path.join(raw_roi_dir, f"debug_scoreboard_raw_frame_{frame_num}.jpg"), roi_img)
                    cv2.imwrite(os.path.join(processed_roi_dir, f"debug_scoreboard_thresh_frame_{frame_num}.jpg"), roi_processed)
                try:
                    ocr_detections = ocr_reader.readtext(roi_processed, detail=1, paragraph=False)
                    parsed = parse_ocr_detections(ocr_detections, fh)
                    if parsed:
                        # Confidence-based update with monotonic logic
                        _update_score_with_confidence(parsed, score_state, last_known_score, frame_num, last_detected, last_detected_frame)
                except Exception:
                    pass

        # Use last known score for frames without OCR (persist between detections)
        p1_calc = last_known_score['p1_games'] * 10 + last_known_score['p1_points']
        p2_calc = last_known_score['p2_games'] * 10 + last_known_score['p2_points']

        # --- Ball Detection (every N frames) ---
        ball_x, ball_y = None, None
        if frame_num % ball_detection_interval == 0:
            # Priority 1: Try Roboflow API first
            if roboflow_client is not None:
                try:
                    # Roboflow inference - returns list of predictions
                    predictions = roboflow_client.predict(frame, confidence=0.25, overlap=0.5).json()
                    # Extract predictions
                    if 'predictions' in predictions and len(predictions['predictions']) > 0:
                        # Find best ball detection (highest confidence)
                        best_pred = None
                        best_conf = 0
                        for pred in predictions['predictions']:
                            # Roboflow returns class info; look for 'ball' class
                            class_name = pred.get('class', '')
                            conf = pred.get('confidence', 0)
                            if 'ball' in class_name.lower() and conf > best_conf:
                                best_conf = conf
                                best_pred = pred
                        if best_pred is not None:
                            # Roboflow returns x, y as center coordinates
                            ball_x = best_pred['x']
                            ball_y = best_pred['y']
                            last_ball_pos = (ball_x, ball_y)
                            if frame_num % 100 == 0:
                                print(f"Ball found via Roboflow API at ({ball_x:.1f}, {ball_y:.1f}) conf={best_conf:.2f}")
                except Exception as e:
                    if frame_num % 500 == 0:
                        print(f"Roboflow API error: {e}")

            # Priority 2: Fallback to local YOLOv11 model if Roboflow didn't detect
            if ball_x is None or ball_y is None:
                if ball_model is not None:
                    try:
                        results = ball_model(frame, conf=0.25, iou=0.5, verbose=False)
                        if results and len(results) > 0:
                            result = results[0]
                            if result.boxes is not None and len(result.boxes) > 0:
                                best_box = None
                                best_conf = 0
                                for box in result.boxes:
                                    conf = box.conf.cpu().numpy()[0]
                                    if conf > best_conf:
                                        best_conf = conf
                                        best_box = box
                                if best_box is not None and best_conf >= 0.25:
                                    x1, y1, x2, y2 = best_box.xyxy[0].cpu().numpy()
                                    ball_x = (x1 + x2) / 2
                                    ball_y = (y1 + y2) / 2
                                    last_ball_pos = (ball_x, ball_y)
                                    if frame_num % 100 == 0:
                                        print(f"Ball found via local YOLO at ({ball_x:.1f}, {ball_y:.1f}) conf={best_conf:.2f}")
                    except Exception as e:
                        if frame_num % 500 == 0:
                            print(f"Local ball detection error: {e}")

        # Use last known ball position if not detected this frame
        if (ball_x is None or ball_y is None) and last_ball_pos is not None:
            ball_x, ball_y = last_ball_pos

        # --- Ball Speed Calculation ---
        ball_speed_kmh = None
        if ball_x is not None and ball_y is not None:
            if prev_ball_pos is not None:
                # Calculate pixel distance moved
                dx = ball_x - prev_ball_pos[0]
                dy = ball_y - prev_ball_pos[1]
                pixel_distance = (dx**2 + dy**2)**0.5
                # Convert to meters (table width = 1.525m)
                meters_per_frame = pixel_distance / pixels_per_meter
                # Convert to km/h: meters/frame * (fps frames/sec) * (3600 sec/hour) / 1000
                ball_speed_kmh = meters_per_frame * fps * 3.6
            prev_ball_pos = (ball_x, ball_y)

        # --- Player Detection (YOLOv11) ---
        results = model(frame)

        player_positions = []
        for result in results:
            boxes = result.boxes
            keypoints = result.keypoints

            if boxes is None or keypoints is None:
                continue

            for box, kp in zip(boxes, keypoints):
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

                center_x = (x1 + x2) // 2
                center_y = (y1 + y2) // 2

                # Filter out detections that are too high in the frame (likely referee)
                if center_y >= 0.35 * height:
                    player_positions.append((center_x, center_y, x1, y1, x2, y2, kp))

        # Validate frame
        is_valid = is_valid_frame(player_positions, width, height)

        # If more than 2 players, take the two lowest (closest to camera)
        if len(player_positions) > 2:
            player_positions.sort(key=lambda p: p[1], reverse=True)
            player_positions = player_positions[:2]

        # Sort by X to determine Player 1 (leftmost) and Player 2 (rightmost)
        player_positions.sort(key=lambda p: p[0])

        # Select players based on validity
        if is_valid:
            selected_players = player_positions
        elif len(player_positions) >= 1:
            selected_players = []
        else:
            selected_players = []

        # Draw skeletons for selected players
        for pos in selected_players:
            center_x, center_y, x1, y1, x2, y2, kp = pos
            kp_data = kp.data[0].cpu().numpy()
            draw_skeleton(frame, kp_data, (x1, y1, x2, y2))

        # Write CSV row with ball position
        if is_valid and len(selected_players) == 2:
            p1 = selected_players[0]
            p2 = selected_players[1]
            csv_writer.writerow([frame_num, p1[0], p1[1], p2[0], p2[1], ball_x, ball_y, p1_calc, p2_calc])
            
            # FPS-Style Corner Bounding Boxes (Warzone style)
            corner_len = 25
            line_width = 3
            
            # Player 1 - Neon Green (#39FF14)
            neon_green = (0, 255, 0)
            x1, y1, x2, y2 = p1[2], p1[3], p1[4], p1[5]
            # Top-left corner
            cv2.line(frame, (x1, y1), (x1 + corner_len, y1), neon_green, line_width)
            cv2.line(frame, (x1, y1), (x1, y1 + corner_len), neon_green, line_width)
            # Top-right corner
            cv2.line(frame, (x2, y1), (x2 - corner_len, y1), neon_green, line_width)
            cv2.line(frame, (x2, y1), (x2, y1 + corner_len), neon_green, line_width)
            # Bottom-left corner
            cv2.line(frame, (x1, y2), (x1 + corner_len, y2), neon_green, line_width)
            cv2.line(frame, (x1, y2), (x1, y2 - corner_len), neon_green, line_width)
            # Bottom-right corner
            cv2.line(frame, (x2, y2), (x2 - corner_len, y2), neon_green, line_width)
            cv2.line(frame, (x2, y2), (x2, y2 - corner_len), neon_green, line_width)
            # Filled ID tag above head
            tag_w, tag_h = 70, 24
            tag_x = x1 + (x2 - x1) // 2 - tag_w // 2
            tag_y = y1 - 10
            cv2.rectangle(frame, (tag_x, tag_y - tag_h), (tag_x + tag_w, tag_y), (0, 200, 0), -1)
            cv2.putText(frame, "P1", (tag_x + tag_w // 2 - 8, tag_y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Player 2 - Electric Blue (#7DF9FF)
            electric_blue = (255, 165, 0)  # OpenCV BGR: blue=255, green=165, red=0
            x1, y1, x2, y2 = p2[2], p2[3], p2[4], p2[5]
            # Top-left corner
            cv2.line(frame, (x1, y1), (x1 + corner_len, y1), electric_blue, line_width)
            cv2.line(frame, (x1, y1), (x1, y1 + corner_len), electric_blue, line_width)
            # Top-right corner
            cv2.line(frame, (x2, y1), (x2 - corner_len, y1), electric_blue, line_width)
            cv2.line(frame, (x2, y1), (x2, y1 + corner_len), electric_blue, line_width)
            # Bottom-left corner
            cv2.line(frame, (x1, y2), (x1 + corner_len, y2), electric_blue, line_width)
            cv2.line(frame, (x1, y2), (x1, y2 - corner_len), electric_blue, line_width)
            # Bottom-right corner
            cv2.line(frame, (x2, y2), (x2 - corner_len, y2), electric_blue, line_width)
            cv2.line(frame, (x2, y2), (x2, y2 - corner_len), electric_blue, line_width)
            # Filled ID tag above head
            tag_x = x1 + (x2 - x1) // 2 - tag_w // 2
            tag_y = y1 - 10
            cv2.rectangle(frame, (tag_x, tag_y - tag_h), (tag_x + tag_w, tag_y), (200, 100, 0), -1)
            cv2.putText(frame, "P2", (tag_x + tag_w // 2 - 8, tag_y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
        elif is_valid and len(selected_players) == 1:
            p1 = selected_players[0]
            csv_writer.writerow([frame_num, p1[0], p1[1], '', '', ball_x, ball_y, p1_calc, p2_calc])
            # Single player - still draw FPS corners
            corner_len = 25
            line_width = 3
            neon_green = (0, 255, 0)
            x1, y1, x2, y2 = p1[2], p1[3], p1[4], p1[5]
            cv2.line(frame, (x1, y1), (x1 + corner_len, y1), neon_green, line_width)
            cv2.line(frame, (x1, y1), (x1, y1 + corner_len), neon_green, line_width)
            cv2.line(frame, (x2, y1), (x2 - corner_len, y1), neon_green, line_width)
            cv2.line(frame, (x2, y1), (x2, y1 + corner_len), neon_green, line_width)
            cv2.line(frame, (x1, y2), (x1 + corner_len, y2), neon_green, line_width)
            cv2.line(frame, (x1, y2), (x1, y2 - corner_len), neon_green, line_width)
            cv2.line(frame, (x2, y2), (x2 - corner_len, y2), neon_green, line_width)
            cv2.line(frame, (x2, y2), (x2, y2 - corner_len), neon_green, line_width)
            tag_w, tag_h = 70, 24
            tag_x = x1 + (x2 - x1) // 2 - tag_w // 2
            tag_y = y1 - 10
            cv2.rectangle(frame, (tag_x, tag_y - tag_h), (tag_x + tag_w, tag_y), (0, 200, 0), -1)
            cv2.putText(frame, "P1", (tag_x + tag_w // 2 - 8, tag_y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        else:
            csv_writer.writerow([frame_num, '', '', '', '', ball_x, ball_y, p1_calc, p2_calc])

        # --- Professional HUD: Semi-transparent dark grey scoreboard (Top-Left) ---
        # Create overlay for HUD
        hud_height = 120
        hud_width = 300
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (10 + hud_width, 10 + hud_height), (30, 30, 30), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        # High-contrast white text for names and scores
        cv2.putText(frame, "[P1] BATRA", (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, "[P2] SUH", (20, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Score values in bright green/red
        cv2.putText(frame, f"{p1_calc}", (180, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(frame, f"{p2_calc}", (180, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 100, 255), 2)
        
        # Ball Speed display (only when ball is in active play)
        if ball_speed_kmh is not None and ball_speed_kmh > 5:  # Only show when moving fast enough
            cv2.putText(frame, f"Ball Speed: {ball_speed_kmh:.1f} km/h", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
        
        # Frame counter
        cv2.putText(frame, f"Frame: {frame_num}", (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
        
        # Auto-save every 1000 frames for crash recovery
        if frame_num % 1000 == 0 and frame_num > 0:
            csv_file.flush()
            try:
                generate_score_chart(output_csv_path, f"progress_chart_frame_{frame_num}.png")
                print(f"Auto-saved progress at frame {frame_num}")
            except Exception as e:
                print(f"Auto-save warning: {e}")
        
        # Ball position trail (last 3 positions with decreasing opacity)
        if ball_x is not None and ball_y is not None:
            # Add current position to trail
            ball_trail.append((int(ball_x), int(ball_y)))
            if len(ball_trail) > 3:
                ball_trail.pop(0)
            
            # Draw trail (older positions with lower opacity)
            for i, (trail_x, trail_y) in enumerate(ball_trail[:-1]):
                alpha = 0.3 * (i + 1) / len(ball_trail)  # Decreasing opacity
                radius = max(1, 10 - i * 3)
                overlay_trail = frame.copy()
                cv2.circle(overlay_trail, (trail_x, trail_y), radius, (0, 255, 0), -1)
                cv2.addWeighted(overlay_trail, alpha, frame, 1 - alpha, 0, frame)
            
            # Ball Halo: White 2px outer ring + Green fill
            cv2.circle(frame, (int(ball_x), int(ball_y)), 14, (255, 255, 255), 2)  # White ring
            cv2.circle(frame, (int(ball_x), int(ball_y)), 12, (0, 255, 0), -1)  # Green fill
        else:
            ball_trail = []

        # Write frame to output video
        out.write(frame)

        # Log progress every 100 frames
        if frame_num % 100 == 0:
            print(f"Frame {frame_num} written to video", flush=True)

        frame_num += 1

    cap.release()
    out.release()
    csv_file.close()

    print(f"Video saved to {output_video_path}")
    print(f"CSV saved to {output_csv_path}")

    # Generate cleaned CSV
    clean_csv(output_csv_path, "player_positions_cleaned.csv")

    # Generate visualizations
    generate_score_chart("player_positions_cleaned.csv", "score_chart.png")
    generate_heatmap("player_positions_cleaned.csv", "player_heatmap.png", input_path)
    generate_ball_heatmap("player_positions_cleaned.csv", "ball_heatmap.png", input_path)


def clean_csv(input_csv, output_csv, frame_width=1920, frame_height=1080):
    df = pd.read_csv(input_csv)

    # Keep only rows where both players have valid coordinates
    valid_rows = df.dropna(subset=['player1_x', 'player1_y', 'player2_x', 'player2_y'])

    # Calculate X distance between players for each row
    valid_rows['x_distance'] = abs(valid_rows['player1_x'] - valid_rows['player2_x'])

    # Minimum X distance threshold (25% of frame width)
    min_x_distance = 0.25 * frame_width

    # Additionally filter: players should not be too close to edges simultaneously
    margin = 0.05 * frame_width
    valid_rows['p1_near_edge'] = (valid_rows['player1_x'] < margin) | (valid_rows['player1_x'] > frame_width - margin)
    valid_rows['p2_near_edge'] = (valid_rows['player2_x'] < margin) | (valid_rows['player2_x'] > frame_width - margin)
    valid_rows['both_left'] = (valid_rows['player1_x'] < frame_width * 0.3) & (valid_rows['player2_x'] < frame_width * 0.3)
    valid_rows['both_right'] = (valid_rows['player1_x'] > frame_width * 0.7) & (valid_rows['player2_x'] > frame_width * 0.7)

    cleaned = valid_rows[
        (valid_rows['x_distance'] >= min_x_distance) &
        ~(valid_rows['both_left']) &
        ~(valid_rows['both_right'])
    ].copy()

    # Drop helper columns (preserves p1_score, p2_score)
    cleaned = cleaned.drop(columns=['x_distance', 'p1_near_edge', 'p2_near_edge', 'both_left', 'both_right'])

    # Sort by frame number
    cleaned = cleaned.sort_values('frame')

    print(f"Original frames: {len(df)}")
    print(f"Valid gameplay frames: {len(cleaned)}")
    print(f"Filtered out: {len(df) - len(cleaned)} frames (close-ups/replays)")

    cleaned.to_csv(output_csv, index=False)
    print(f"Cleaned CSV saved to: {output_csv}")


def generate_heatmap(csv_path, output_path, input_video_path="input.mp4"):
    from scipy.ndimage import gaussian_filter
    import matplotlib.cm as cm
    from matplotlib.colors import Normalize, LogNorm

    df = pd.read_csv(csv_path)

    player1_x = df['player1_x'].dropna().astype(int).values
    player1_y = df['player1_y'].dropna().astype(int).values
    player2_x = df['player2_x'].dropna().astype(int).values
    player2_y = df['player2_y'].dropna().astype(int).values

    # Combine coordinates from both players
    all_x = np.concatenate([player1_x, player2_x])
    all_y = np.concatenate([player1_y, player2_y])

    # Extract video dimensions and first frame from input video
    cap = cv2.VideoCapture(input_video_path)
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    ret, first_frame = cap.read()
    cap.release()

    if not ret:
        print(f"Warning: Could not read first frame from {input_video_path}")
        first_frame_rgb = np.ones((frame_height, frame_width, 3), dtype=np.uint8) * 50
    else:
        first_frame_rgb = cv2.cvtColor(first_frame, cv2.COLOR_BGR2RGB)

    # Create single plot with overlay style
    fig, ax = plt.subplots(figsize=(16, 9))

    # Display background frame (original court)
    ax.imshow(first_frame_rgb)

    # Create heatmap from player positions
    heatmap, xedges, yedges = np.histogram2d(all_x, all_y, bins=50, range=[[0, frame_width], [0, frame_height]])
    heatmap = gaussian_filter(heatmap, sigma=2.0)

    # Normalize heatmap for better visualization
    heatmap_normalized = (heatmap - np.min(heatmap)) / (np.max(heatmap) - np.min(heatmap))

    # Create custom colormap: transparent blue -> bright blue
    colors = [(0, 0, 1, 0), (0, 0, 1, 0.8)]  # blue with increasing alpha
    n_bins = 100
    custom_cmap = LinearSegmentedColormap.from_list("custom_blue", colors, N=n_bins)

    # Plot heatmap overlay
    extent = [0, frame_width, 0, frame_height]
    ax.imshow(heatmap_normalized.T, extent=extent, origin='lower', cmap=custom_cmap, alpha=0.7)

    ax.set_xlim(0, frame_width)
    ax.set_ylim(0, frame_height)
    ax.invert_yaxis()  # Match image coordinates
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_frame_on(False)
    ax.set_title("Combined Player Position Heatmap", fontsize=16, pad=20)

    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches='tight')
    plt.close()

    print(f"Heatmap saved to {output_path}")


def generate_ball_heatmap(csv_path, output_path, input_video_path="input.mp4"):
    from scipy.ndimage import gaussian_filter
    import matplotlib.cm as cm
    from matplotlib.colors import Normalize, LogNorm

    df = pd.read_csv(csv_path)

    # Filter rows where ball was detected
    ball_df = df.dropna(subset=['ball_x', 'ball_y'])
    if len(ball_df) == 0:
        print("No ball detections found for heatmap")
        return

    ball_x = ball_df['ball_x'].dropna().astype(int).values
    ball_y = ball_df['ball_y'].dropna().astype(int).values

    # Extract video dimensions and first frame from input video
    cap = cv2.VideoCapture(input_video_path)
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    ret, first_frame = cap.read()
    cap.release()

    if not ret:
        print(f"Warning: Could not read first frame from {input_video_path}")
        first_frame_rgb = np.ones((frame_height, frame_width, 3), dtype=np.uint8) * 50
    else:
        first_frame_rgb = cv2.cvtColor(first_frame, cv2.COLOR_BGR2RGB)

    # Create single plot with overlay style
    fig, ax = plt.subplots(figsize=(16, 9))

    # Display background frame (original court)
    ax.imshow(first_frame_rgb)

    # Create heatmap from ball positions
    if len(ball_x) > 0:
        heatmap, xedges, yedges = np.histogram2d(ball_x, ball_y, bins=50, range=[[0, frame_width], [0, frame_height]])
        heatmap = gaussian_filter(heatmap, sigma=1.5)  # Lower sigma for ball (more localized)

        # Normalize heatmap for better visualization
        if np.max(heatmap) > np.min(heatmap):
            heatmap_normalized = (heatmap - np.min(heatmap)) / (np.max(heatmap) - np.min(heatmap))
        else:
            heatmap_normalized = heatmap

        # Create custom colormap: transparent yellow -> bright yellow -> red (hot zones)
        colors = [(1, 1, 0, 0), (1, 1, 0, 0.6), (1, 0, 0, 0.8)]  # yellow to red with increasing alpha
        n_bins = 100
        custom_cmap = LinearSegmentedColormap.from_list("custom_ball", colors, N=n_bins)

        # Plot heatmap overlay
        extent = [0, frame_width, 0, frame_height]
        ax.imshow(heatmap_normalized.T, extent=extent, origin='lower', cmap=custom_cmap, alpha=0.7)

    ax.set_xlim(0, frame_width)
    ax.set_ylim(0, frame_height)
    ax.invert_yaxis()  # Match image coordinates
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_frame_on(False)
    ax.set_title("Ball Position Heatmap", fontsize=16, pad=20)

    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches='tight')
    plt.close()

    print(f"Ball heatmap saved to {output_path}")


def generate_score_chart(csv_path, output_path='score_chart.png'):
    df = pd.read_csv(csv_path)
    required_cols = ['p1_score', 'p2_score']
    if not all(col in df.columns for col in required_cols):
        print("Error: CSV missing required score columns.")
        return
    for col in required_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    df[required_cols] = df[required_cols].ffill()
    if len(df) >= 2000:
        df_plot = df.iloc[::10]
    else:
        df_plot = df
    plt.figure(figsize=(12, 6))
    plt.plot(df_plot['frame'], df_plot['p1_score'], label='Player 1', color='blue', linewidth=2)
    plt.plot(df_plot['frame'], df_plot['p2_score'], label='Player 2', color='red', linewidth=2)
    plt.xlabel('Frame')
    plt.ylabel('Score')
    plt.title('Score Over Time')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Score chart saved to {output_path}")


if __name__ == "__main__":
    analyze_video("input.mp4", "UI_Design_Test.mp4", "player_positions.csv")
    # Use cleaned CSV for score chart (filters out close-ups/replays)
    generate_score_chart("player_positions_cleaned.csv", "score_chart.png")
    # Use cleaned CSV for player position heatmap (filtered to gameplay frames only)
    generate_heatmap("player_positions_cleaned.csv", "player_heatmap.png", "input.mp4")
    # Use cleaned CSV for ball heatmap (filtered to gameplay frames only)
    generate_ball_heatmap("player_positions_cleaned.csv", "ball_heatmap.png", "input.mp4")