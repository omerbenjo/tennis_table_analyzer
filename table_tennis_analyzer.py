import cv2
import csv
from ultralytics import YOLO

START_FRAME = 0
END_FRAME = 200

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
                
                player_positions.append((center_x, center_y, x1, y1, x2, y2, kp))
                
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                
                kp_data = kp.data[0].cpu().numpy()
                for joint in kp_data:
                    jx, jy = int(joint[0]), int(joint[1])
                    if jx > 0 and jy > 0:
                        cv2.circle(frame, (jx, jy), 5, (0, 0, 255), -1)
        
        player_positions.sort(key=lambda p: p[0])
        
        if len(player_positions) >= 2:
            p1 = player_positions[0]
            p2 = player_positions[1]
            csv_writer.writerow([frame_num, p1[0], p1[1], p2[0], p2[1]])
            cv2.putText(frame, "Player 1", (p1[2], p1[3] - 10), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(frame, "Player 2", (p2[2], p2[3] - 10), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        elif len(player_positions) == 1:
            p1 = player_positions[0]
            csv_writer.writerow([frame_num, p1[0], p1[1], '', ''])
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

if __name__ == "__main__":
    analyze_video("input.mp4", "output_with_detections.mp4", "player_positions.csv")