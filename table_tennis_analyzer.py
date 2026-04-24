import cv2
import csv
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
from ultralytics import YOLO
import easyocr
import re
import ssl
import os

# Fix SSL certificate issues on macOS for EasyOCR model download
try:
    ssl._create_default_https_context = ssl._create_unverified_context
except Exception:
    pass

START_FRAME = 0
END_FRAME = 3000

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
    Row-based scoreboard parsing.
    Scoreboard has two rows (top = Player 1, bottom = Player 2).
    Within each row, numbers appear left-to-right as: [Games] [Points].
    Returns dict with p1_games, p1_points, p2_games, p2_points (None if not detected).
    """
    # Helper: accept only if text is purely digits after OCR-error correction
    def extract_num(text):
        t = text.replace('O', '0').replace('o', '0')
        t = t.replace('I', '1').replace('l', '1').replace('|', '1')
        t = ''.join(t.split())
        if t.isdigit():
            return int(t)
        return None

    items = []  # (y_center, x_center, number)
    for bbox, text, conf in detections:
        num = extract_num(text)
        if num is None:
            continue
        y = (bbox[0][1] + bbox[2][1]) / 2
        x = (bbox[0][0] + bbox[2][0]) / 2
        items.append((y, x, num))

    if len(items) < 2:  # need at least one per row
        return None

    # Group into two rows by Y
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

    # Ensure we only take first two rows
    rows = rows[:2]
    row_vals = []
    for r in rows:
        r_sorted = sorted(r, key=lambda x: x[1])
        nums = [num for _, _, num in r_sorted]
        row_vals.append(nums)

    # row_vals[0] -> Player 1 (top), row_vals[1] -> Player 2 (bottom)
    p1g = row_vals[0][0] if len(row_vals[0]) >= 1 else None
    p1p = row_vals[0][1] if len(row_vals[0]) >= 2 else None
    p2g = row_vals[1][0] if len(row_vals[1]) >= 1 else None
    p2p = row_vals[1][1] if len(row_vals[1]) >= 2 else None

    # Range validation
    if p1g is not None and not (0 <= p1g <= 4):
        p1g = None
    if p2g is not None and not (0 <= p2g <= 4):
        p2g = None
    if p1p is not None and not (0 <= p1p <= 11):
        p1p = None
    if p2p is not None and not (0 <= p2p <= 11):
        p2p = None

    # Must have at least one valid games number to update anything
    if p1g is None and p2g is None:
        return None

    return {'p1_games': p1g, 'p1_points': p1p, 'p2_games': p2g, 'p2_points': p2p}

def analyze_video(input_path, output_video_path, output_csv_path):
    model = YOLO("yolo26n-pose.pt")
    
    cap = cv2.VideoCapture(input_path)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    
    # Initialize EasyOCR reader
    try:
        ocr_reader = easyocr.Reader(['en'], gpu=False)
    except Exception as e:
        print(f"Warning: EasyOCR init failed ({e}); OCR disabled.")
        ocr_reader = None
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if END_FRAME == 0:
        end_frame = total_frames
    else:
        end_frame = END_FRAME
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))
    
    csv_file = open(output_csv_path, 'w', newline='')
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(['frame', 'player1_x', 'player1_y', 'player2_x', 'player2_y', 'p1_score', 'p2_score'])
    
    # Scoreboard ROI (bottom-left) and OCR state
    roi_x = int(width * 0.05)
    roi_y = int(height * 0.80)
    roi_w = int(width * 0.35)
    roi_h = int(height * 0.15)
    score_state = {'p1_games': 0, 'p2_games': 0, 'p1_points': 0, 'p2_points': 0}
    
    cap.set(cv2.CAP_PROP_POS_FRAMES, START_FRAME)
    
    frame_num = START_FRAME
    while frame_num < end_frame:
        ret, frame = cap.read()
        if not ret:
            break
        
        # --- Scoreboard OCR (every 15 frames for speed) ---
        if ocr_reader is not None and frame_num % 15 == 0:
            fh, fw = frame.shape[:2]
            y1 = roi_y
            y2 = min(roi_y + roi_h, fh)
            x1 = roi_x
            x2 = min(roi_x + roi_w, fw)
            if y2 > y1 and x2 > x1:
                roi_img = frame[y1:y2, x1:x2]
                # Save debug image every 100 frames
                if frame_num % 100 == 0:
                    cv2.imwrite(f"debug_scoreboard_frame_{frame_num}.jpg", roi_img)
                try:
                    ocr_detections = ocr_reader.readtext(roi_img, detail=1, paragraph=False)
                    # Debug: show OCR results every 100 frames
                    if frame_num % 100 == 0:
                        print(f"[Frame {frame_num}] OCR raw: {[(txt, round(conf,3)) for _, txt, conf in ocr_detections]}")
                        # Also print bbox info
                        for bbox, txt, conf in ocr_detections:
                            y = (bbox[0][1] + bbox[2][1]) / 2
                            x = (bbox[0][0] + bbox[2][0]) / 2
                            print(f"  text='{txt}' x={x:.1f} y={y:.1f} conf={conf:.3f}")
                    parsed = parse_ocr_detections(ocr_detections, fh)
                    if parsed:
                        # Debug: show raw OCR and parsed when any score is non-zero
                        if any(parsed.get(k, 0) for k in ['p1_games', 'p1_points', 'p2_games', 'p2_points']):
                            print(f"[Frame {frame_num}] OCR raw: {[(txt, conf) for _, txt, conf in ocr_detections]}")
                            print(f"[Frame {frame_num}] Parsed: {parsed}")
                        # Only update scores if they increase (monotonic - prevents OCR regressions)
                        new_p1 = parsed.get('p1_games', score_state['p1_games'])
                        new_p2 = parsed.get('p2_games', score_state['p2_games'])
                        new_p1p = parsed.get('p1_points', score_state['p1_points'])
                        new_p2p = parsed.get('p2_points', score_state['p2_points'])
                        new_p1_calc = (new_p1 if new_p1 is not None else score_state['p1_games']) * 10 + (new_p1p if new_p1p is not None else score_state['p1_points'])
                        new_p2_calc = (new_p2 if new_p2 is not None else score_state['p2_games']) * 10 + (new_p2p if new_p2p is not None else score_state['p2_points'])
                        old_p1_calc = score_state['p1_games'] * 10 + score_state['p1_points']
                        old_p2_calc = score_state['p2_games'] * 10 + score_state['p2_points']
                        if new_p1_calc >= old_p1_calc and new_p2_calc >= old_p2_calc:
                            for key in ['p1_games', 'p2_games', 'p1_points', 'p2_points']:
                                if parsed[key] is not None:
                                    score_state[key] = parsed[key]
                            if frame_num % 100 == 0:
                                print(f"[Frame {frame_num}] ScoreState updated: {score_state}")
                except Exception as e:
                    if frame_num % 100 == 0:
                        print(f"[Frame {frame_num}] OCR error: {e}")
                    pass
        p1_calc = score_state['p1_games'] * 10 + score_state['p1_points']
        p2_calc = score_state['p2_games'] * 10 + score_state['p2_points']
        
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
                # Players are at the bottom of the frame; referee is seated higher up
                # Keep only detections where the bounding box center Y is in the bottom 65% of frame
                if center_y >= 0.35 * height:
                    player_positions.append((center_x, center_y, x1, y1, x2, y2, kp))
        
        # Validate frame: ensure we have exactly 2 players who are not too large
        # and are reasonably far apart (actual gameplay, not close-up/replay)
        is_valid = is_valid_frame(player_positions, width, height)
        
        # Better Logic: If we have more than 2 low detections, sort by Y descending
        # and take the two lowest (highest Y values = closest to camera/bottom of frame)
        if len(player_positions) > 2:
            player_positions.sort(key=lambda p: p[1], reverse=True)
            player_positions = player_positions[:2]
        
        # Now sort the 1-2 remaining detections by X to determine Player 1 (leftmost) and Player 2 (rightmost)
        player_positions.sort(key=lambda p: p[0])
        
        # Only use these positions if frame is valid
        if is_valid:
            selected_players = player_positions
        elif len(player_positions) >= 1:
            # For invalid frames, don't track any players (skip writing)
            selected_players = []
        else:
            selected_players = []
        
        for pos in selected_players:
            center_x, center_y, x1, y1, x2, y2, kp = pos
            
            kp_data = kp.data[0].cpu().numpy()
            draw_skeleton(frame, kp_data, (x1, y1, x2, y2))
        
        if is_valid and len(selected_players) == 2:
            p1 = selected_players[0]
            p2 = selected_players[1]
            csv_writer.writerow([frame_num, p1[0], p1[1], p2[0], p2[1], p1_calc, p2_calc])
            cv2.rectangle(frame, (p1[2], p1[3]), (p1[4], p1[5]), (0, 255, 0), 2)
            cv2.rectangle(frame, (p2[2], p2[3]), (p2[4], p2[5]), (0, 255, 0), 2)
            cv2.putText(frame, "Player 1", (p1[2], p1[3] - 10), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(frame, "Player 2", (p2[2], p2[3] - 10), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        elif is_valid and len(selected_players) == 1:
            p1 = selected_players[0]
            csv_writer.writerow([frame_num, p1[0], p1[1], '', '', p1_calc, p2_calc])
            cv2.rectangle(frame, (p1[2], p1[3]), (p1[4], p1[5]), (0, 255, 0), 2)
            cv2.putText(frame, "Player 1", (p1[2], p1[3] - 10), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        else:
            # Invalid frame or no players detected - write empty row, no drawing
            csv_writer.writerow([frame_num, '', '', '', '', p1_calc, p2_calc])
        
        out.write(frame)
        
        if frame_num % 50 == 0:
            print(f"Processed frame {frame_num}/{end_frame}")
        
        frame_num += 1
    
    cap.release()
    out.release()
    csv_file.close()
    
    print(f"Video saved to {output_video_path}")
    print(f"CSV saved to {output_csv_path}")
    
    # Generate cleaned CSV with score columns preserved
    clean_csv(output_csv_path, "player_positions_cleaned.csv")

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
    ax.imshow(first_frame_rgb, extent=[0, frame_width, frame_height, 0])
    
    if len(all_x) > 0:
        # Adjust gridsize for natural-looking clouds on court
        hb = ax.hexbin(all_x, all_y, gridsize=55, cmap='jet',
                      extent=[0, frame_width, 0, frame_height],
                      alpha=0.5, mincnt=1, edgecolors='none')
        
        # Apply Gaussian blur for "glowing" effect
        counts = hb.get_array()
        smoothed = gaussian_filter(counts, sigma=2.0)
        
        hb.remove()
        hb_smooth = ax.hexbin(all_x, all_y, gridsize=55, cmap='jet',
                             extent=[0, frame_width, 0, frame_height],
                             alpha=0.6, mincnt=1, edgecolors='none')
        hb_smooth.set_array(smoothed)
        
        # Colorbar with LogNorm for better dynamic range
        vmax = np.max(smoothed)
        vmin = 1  # LogNorm requires vmin > 0
        norm = LogNorm(vmin=vmin, vmax=vmax)
        hb_smooth.set_norm(norm)
        
        plt.colorbar(hb_smooth, ax=ax, label='Position Density (Log Scale)', fraction=0.03, pad=0.04)
    
    # Clean look: remove axes and ticks
    ax.set_xlim(0, frame_width)
    ax.set_ylim(frame_height, 0)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_frame_on(False)
    ax.set_title("Combined Player Position Heatmap", fontsize=16, pad=20)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches='tight')
    plt.close()
    
    print(f"Heatmap saved to {output_path}")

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
    analyze_video("input.mp4", "output_with_detections.mp4", "player_positions.csv")
    # Use cleaned CSV for score chart (filters out close-ups/replays)
    generate_score_chart("player_positions_cleaned.csv", "score_chart.png")
    # Use cleaned CSV for heatmap (filtered to gameplay frames only)
    generate_heatmap("player_positions_cleaned.csv", "player_position_heatmap.png", "input.mp4")