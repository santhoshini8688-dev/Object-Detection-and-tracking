import cv2
import numpy as np
from ultralytics import YOLO
from sort_tracker import SortTracker
import collections
import time

# Define beautiful light BGR pastel colors for classes/tracks
# These colors represent the elegant light theme requested
PASTEL_COLORS = [
    (197, 209, 79),   # Soft Teal
    (219, 157, 179),  # Soft Purple
    (249, 202, 144),  # Soft Blue
    (167, 214, 165),  # Soft Green
    (130, 224, 255),  # Soft Yellow
    (145, 171, 255),  # Soft Coral
    (177, 143, 244),  # Soft Pink
    (210, 180, 140),  # Soft Tan
    (180, 220, 110),  # Soft Mint
    (220, 160, 220)   # Soft Plum
]

def get_color(idx):
    """Returns a BGR color tuple based on index."""
    return PASTEL_COLORS[idx % len(PASTEL_COLORS)]

class ModelManager:
    def __init__(self, model_name="yolov8n.pt"):
        self.model_name = model_name
        self.model = YOLO(model_name)
        self.custom_tracker = SortTracker(max_age=25, min_hits=2, iou_threshold=0.25)
        
        # Track history for drawing tails: maps track_id -> deque of centroids
        self.track_history = collections.defaultdict(lambda: collections.deque(maxlen=20))
        # Keep track of last seen timestamp to clean up old track history
        self.track_last_seen = {}
        
        # YOLO Class names list
        self.class_names = self.model.names

    def load_model(self, model_name):
        """Loads a different YOLO model dynamically."""
        if self.model_name != model_name:
            print(f"Loading model: {model_name}...")
            self.model = YOLO(model_name)
            self.model_name = model_name
            self.class_names = self.model.names
            # Reset trackers when switching models
            self.custom_tracker = SortTracker(max_age=25, min_hits=2, iou_threshold=0.25)
            self.track_history.clear()
            self.track_last_seen.clear()

    def draw_tech_box(self, img, x1, y1, x2, y2, color, label, track_id=None):
        """Draws a premium high-tech bounding box with corner brackets and a badge."""
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        h, w = img.shape[:2]
        
        # Clip coordinates to image boundary
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)
        
        # Draw main rectangle with very low opacity
        overlay = img.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 1)
        cv2.addWeighted(overlay, 0.35, img, 0.65, 0, img)
        
        # Draw tech corner brackets (solid, 2px thick)
        length = min(12, int(min(x2-x1, y2-y1) * 0.2))
        thickness = 2
        
        # Top-Left
        cv2.line(img, (x1, y1), (x1 + length, y1), color, thickness)
        cv2.line(img, (x1, y1), (x1, y1 + length), color, thickness)
        
        # Top-Right
        cv2.line(img, (x2, y1), (x2 - length, y1), color, thickness)
        cv2.line(img, (x2, y1), (x2, y1 + length), color, thickness)
        
        # Bottom-Left
        cv2.line(img, (x1, y2), (x1 + length, y2), color, thickness)
        cv2.line(img, (x1, y2), (x1, y2 - length), color, thickness)
        
        # Bottom-Right
        cv2.line(img, (x2, y2), (x2 - length, y2), color, thickness)
        cv2.line(img, (x2, y2), (x2, y2 - length), color, thickness)
        
        # Draw badge for label
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.38
        font_thickness = 1
        
        badge_text = f"#{track_id} {label}" if track_id is not None else label
        (text_width, text_height), baseline = cv2.getTextSize(badge_text, font, font_scale, font_thickness)
        
        # Badge position (above box, or inside if too close to top)
        badge_y1 = max(0, y1 - text_height - 6)
        badge_y2 = y1
        if y1 - text_height - 6 < 0:
            badge_y1 = y1
            badge_y2 = y1 + text_height + 6
            
        badge_x1 = x1
        badge_x2 = x1 + text_width + 10
        
        # Draw badge background (semi-transparent filled box)
        overlay = img.copy()
        cv2.rectangle(overlay, (badge_x1, badge_y1), (badge_x2, badge_y2), color, -1)
        cv2.addWeighted(overlay, 0.85, img, 0.15, 0, img)
        
        # Draw badge text (dark slate color for light theme contrast: BGR: 42, 23, 15)
        text_color = (42, 23, 15)
        text_y = badge_y1 + text_height + 3
        cv2.putText(img, badge_text, (badge_x1 + 5, text_y), font, font_scale, text_color, font_thickness, cv2.LINE_AA)

    def draw_trails(self, img, active_ids):
        """Draws elegant fading tracking paths for active tracks."""
        for track_id in active_ids:
            points = self.track_history[track_id]
            if len(points) < 2:
                continue
                
            color = get_color(track_id)
            
            # Draw line segments with fading thickness
            for i in range(1, len(points)):
                pt1 = points[i-1]
                pt2 = points[i]
                
                # Thickness fades as we go older in history (earlier in array)
                thickness = int(np.sqrt(float(i + 1) / len(points) * 12.0))
                thickness = max(1, thickness)
                
                # Draw line segment
                cv2.line(img, pt1, pt2, color, thickness, cv2.LINE_AA)

    def process_frame(self, frame, conf_threshold=0.25, iou_threshold=0.45, tracker_type="sort", filter_classes=None):
        """
        Runs object detection and tracking on a single frame.
        Parameters:
          - frame: OpenCV image frame (numpy array)
          - conf_threshold: YOLO confidence threshold
          - iou_threshold: IoU threshold for NMS/association
          - tracker_type: "sort" (custom), "bytetrack" (YOLO), "botsort" (YOLO)
          - filter_classes: list of class integer IDs to include (None = all)
        Returns:
          - annotated_frame: frame with bounding boxes and paths drawn
          - telemetry: dictionary containing stats for this frame
        """
        start_time = time.time()
        annotated_frame = frame.copy()
        
        # List of active IDs in this frame
        active_ids = []
        
        # Telemetry counts
        current_detections = []
        
        # 1. Run YOLO Object Detection / Native Tracking
        if tracker_type in ["bytetrack", "botsort"]:
            # YOLO Native tracking
            tracker_file = "bytetrack.yaml" if tracker_type == "bytetrack" else "botsort.yaml"
            results = self.model.track(
                frame, 
                persist=True, 
                conf=conf_threshold, 
                iou=iou_threshold, 
                tracker=tracker_file, 
                verbose=False
            )
            
            boxes = results[0].boxes
            if boxes is not None and len(boxes) > 0:
                xyxy = boxes.xyxy.cpu().numpy()
                conf = boxes.conf.cpu().numpy()
                
                # Use tracking ID if available, otherwise fallback to index + 1000
                if boxes.id is not None:
                    ids = boxes.id.int().cpu().numpy()
                else:
                    ids = np.arange(len(boxes)) + 1000
                    
                cls = boxes.cls.int().cpu().numpy()
                
                for i in range(len(xyxy)):
                    class_id = int(cls[i])
                    confidence = float(conf[i])
                    track_id = int(ids[i])
                    
                    # Apply class filter
                    if filter_classes is not None and class_id not in filter_classes:
                        continue
                        
                    x1, y1, x2, y2 = xyxy[i]
                    class_name = self.class_names.get(class_id, f"class_{class_id}")
                    color = get_color(track_id)
                    
                    # Store centroid in history
                    cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
                    self.track_history[track_id].append((cx, cy))
                    self.track_last_seen[track_id] = start_time
                    active_ids.append(track_id)
                    
                    # Draw box
                    self.draw_tech_box(annotated_frame, x1, y1, x2, y2, color, class_name, track_id)
                    
                    current_detections.append({
                        "id": track_id,
                        "class": class_name,
                        "conf": confidence
                    })
        else:
            # Custom SORT tracker pipeline
            # Run standard YOLO detection
            results = self.model.predict(
                frame, 
                conf=conf_threshold, 
                iou=iou_threshold, 
                verbose=False
            )
            
            boxes = results[0].boxes
            dets_list = []
            
            if boxes is not None and len(boxes) > 0:
                xyxy = boxes.xyxy.cpu().numpy()
                conf = boxes.conf.cpu().numpy()
                cls = boxes.cls.int().cpu().numpy()
                
                for i in range(len(xyxy)):
                    class_id = int(cls[i])
                    confidence = float(conf[i])
                    
                    # Filter before tracking to optimize SORT calculations
                    if filter_classes is not None and class_id not in filter_classes:
                        continue
                        
                    x1, y1, x2, y2 = xyxy[i]
                    dets_list.append([x1, y1, x2, y2, confidence, class_id])
            
            if len(dets_list) > 0:
                dets = np.array(dets_list)
            else:
                dets = np.empty((0, 6))
                
            # Update Custom SORT Tracker
            tracks = self.custom_tracker.update(dets)
            
            # Draw SORT tracks
            for trk in tracks:
                x1, y1, x2, y2, track_id, class_id, confidence = trk
                track_id = int(track_id)
                class_id = int(class_id)
                class_name = self.class_names.get(class_id, f"class_{class_id}")
                color = get_color(track_id)
                
                # Store centroid in history
                cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
                self.track_history[track_id].append((cx, cy))
                self.track_last_seen[track_id] = start_time
                active_ids.append(track_id)
                
                # Draw box
                self.draw_tech_box(annotated_frame, x1, y1, x2, y2, color, class_name, track_id)
                
                current_detections.append({
                    "id": track_id,
                    "class": class_name,
                    "conf": float(confidence)
                })

        # 2. Draw Trails
        self.draw_trails(annotated_frame, active_ids)
        
        # 3. Clean up old track histories (not seen for > 5 seconds)
        current_time = time.time()
        expired_ids = [tid for tid, last_seen in self.track_last_seen.items() if current_time - last_seen > 5.0]
        for tid in expired_ids:
            if tid in self.track_history:
                del self.track_history[tid]
            del self.track_last_seen[tid]
            
        latency = (time.time() - start_time) * 1000.0  # in ms
        fps = 1000.0 / latency if latency > 0 else 0.0
        
        # Count classes in current frame
        class_counts = {}
        for det in current_detections:
            c = det["class"]
            class_counts[c] = class_counts.get(c, 0) + 1
            
        telemetry = {
            "active_tracks": len(active_ids),
            "latency_ms": round(latency, 1),
            "fps": round(fps, 1),
            "detections": current_detections,
            "class_counts": class_counts
        }
        
        return annotated_frame, telemetry
