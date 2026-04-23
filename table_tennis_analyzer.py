import cv2
import csv
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
from ultralytics import YOLO

START_FRAME = 0
END_FRAME = 2000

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

def analyze_video(input_path, output_video_path, output_csv_path):
    model = YOLO("yolo26n-pose.pt")
    
    cap = cv2.VideoCapture(input_path)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if END_FRAME == 0:
        end_frame = total_frames
    else:
        end_frame = END_FRAME
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))
    
    csv_file = open(output_csv_path, 'w', newline='')
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(['frame', 'player1_x', 'player1_y', 'player2_x', 'player2_y'])
    
    cap.set(cv2.CAP_PROP_POS_FRAMES, START_FRAME)
    
    frame_num = START_FRAME
    while frame_num < end_frame:
        ret, frame = cap.read()
        if not ret:
            break
        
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
        
        # Better Logic: If we have more than 2 low detections, sort by Y descending
        # and take the two lowest (highest Y values = closest to camera/bottom of frame)
        if len(player_positions) > 2:
            player_positions.sort(key=lambda p: p[1], reverse=True)
            player_positions = player_positions[:2]
        
        # Now sort the 1-2 remaining detections by X to determine Player 1 (leftmost) and Player 2 (rightmost)
        player_positions.sort(key=lambda p: p[0])
        
        selected_players = player_positions
        
        for pos in selected_players:
            center_x, center_y, x1, y1, x2, y2, kp = pos
            
            kp_data = kp.data[0].cpu().numpy()
            draw_skeleton(frame, kp_data, (x1, y1, x2, y2))
        
        if len(selected_players) == 2:
            p1 = selected_players[0]
            p2 = selected_players[1]
            csv_writer.writerow([frame_num, p1[0], p1[1], p2[0], p2[1]])
            cv2.rectangle(frame, (p1[2], p1[3]), (p1[4], p1[5]), (0, 255, 0), 2)
            cv2.rectangle(frame, (p2[2], p2[3]), (p2[4], p2[5]), (0, 255, 0), 2)
            cv2.putText(frame, "Player 1", (p1[2], p1[3] - 10), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(frame, "Player 2", (p2[2], p2[3] - 10), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        elif len(selected_players) == 1:
            p1 = selected_players[0]
            csv_writer.writerow([frame_num, p1[0], p1[1], '', ''])
            cv2.rectangle(frame, (p1[2], p1[3]), (p1[4], p1[5]), (0, 255, 0), 2)
            cv2.putText(frame, "Player 1", (p1[2], p1[3] - 10), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        else:
            csv_writer.writerow([frame_num, '', '', '', ''])
        
        out.write(frame)
        
        if frame_num % 50 == 0:
            print(f"Processed frame {frame_num}/{end_frame}")
        
        frame_num += 1
    
    cap.release()
    out.release()
    csv_file.close()
    
    print(f"Video saved to {output_video_path}")
    print(f"CSV saved to {output_csv_path}")

def generate_heatmap(csv_path, output_path, input_video_path="input.mp4"):
    from scipy.ndimage import gaussian_filter
    import matplotlib.cm as cm
    from matplotlib.colors import Normalize
    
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
        # Use smaller hexagons for more detail
        hb = ax.hexbin(all_x, all_y, gridsize=60, cmap='jet',
                      extent=[0, frame_width, 0, frame_height],
                      alpha=0.7, mincnt=0, edgecolors='none')
        
        # Apply Gaussian blur for "glowing" effect
        counts = hb.get_array()
        # Smooth the density counts
        smoothed = gaussian_filter(counts, sigma=2.5)
        
        # Remove original hexbin and plot smoothed density with more vibrant colors
        hb.remove()
        hb_smooth = ax.hexbin(all_x, all_y, gridsize=60, cmap='jet',
                             extent=[0, frame_width, 0, frame_height],
                             alpha=0.75, mincnt=0, edgecolors='none')
        hb_smooth.set_array(smoothed)
        
        # Colorbar with adjusted limits to show low counts vibrantly
        # Use a normalization that amplifies lower values
        vmax = np.max(smoothed)
        vmin = 0
        norm = Normalize(vmin=vmin, vmax=vmax)
        hb_smooth.set_norm(norm)
        
        plt.colorbar(hb_smooth, ax=ax, label='Position Density', fraction=0.03, pad=0.04)
    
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

if __name__ == "__main__":
    analyze_video("input.mp4", "output_with_detections.mp4", "player_positions.csv")
    generate_heatmap("player_positions.csv", "player_position_heatmap.png", "input.mp4")