import cv2
from ultralytics import YOLO

def analyze_pose(image_path, output_path=None):
    model = YOLO("yolo26n-pose.pt")
    
    results = model(image_path)
    
    img = cv2.imread(image_path)
    
    for result in results:
        keypoints = result.keypoints
        if keypoints is None:
            continue
            
        boxes = result.boxes
        if boxes is None:
            continue
            
        for box, kp in zip(boxes, keypoints):
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            kp_data = kp.data[0].cpu().numpy()
            for joint in kp_data:
                x, y = int(joint[0]), int(joint[1])
                if x > 0 and y > 0:
                    cv2.circle(img, (x, y), 5, (0, 0, 255), -1)
    
    if output_path:
        cv2.imwrite(output_path, img)
        print(f"Result saved to {output_path}")
    else:
        cv2.imshow("Result", img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    
    return img

if __name__ == "__main__":
    analyze_pose("test_image.png", "result.png")