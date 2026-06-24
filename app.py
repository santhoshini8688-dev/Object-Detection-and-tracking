import os
import time
import asyncio
import threading
import shutil
import requests
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, UploadFile, File, Query
from fastapi.responses import StreamingResponse, JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import cv2

# Import custom modules
from model_manager import ModelManager

# Define App Configurations
class AppConfig:
    def __init__(self):
        self.model_name = "yolov8n.pt"
        self.tracker_type = "sort"
        self.conf_threshold = 0.25
        self.iou_threshold = 0.45
        self.filter_classes = None  # List of integers, or None
        self.source_type = "sample"  # "sample", "webcam", "upload"
        self.is_paused = False

config = AppConfig()

# Initialize FastAPI App
app = FastAPI(title="VisionFlow Server")

# Ensure static and templates exist
os.makedirs("static/css", exist_ok=True)
os.makedirs("static/js", exist_ok=True)
os.makedirs("templates", exist_ok=True)

# Mount static files
app.mount("/static", StaticFiles(directory="static"), name="static")

# WebSocket connections tracking
active_websockets = set()

async def broadcast_telemetry(data):
    """Broadcasts telemetry data to all active WebSocket clients."""
    if not active_websockets:
        return
    disconnected = []
    for ws in active_websockets:
        try:
            await ws.send_json(data)
        except Exception:
            disconnected.append(ws)
    for ws in disconnected:
        active_websockets.remove(ws)

async def broadcast_system_log(message):
    """Sends a system log event to all connected WebSockets."""
    await broadcast_telemetry({"system_log": message})

def download_sample_video():
    """Downloads a public sample video for testing if it doesn't exist."""
    sample_path = "sample.mp4"
    if not os.path.exists(sample_path):
        url = "https://github.com/intel-iot-devkit/sample-videos/raw/master/person-bicycle-car-detection.mp4"
        print(f"Downloading sample video from {url}...")
        try:
            response = requests.get(url, stream=True, timeout=20)
            if response.status_code == 200:
                with open(sample_path, "wb") as f:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)
                print("Sample video downloaded successfully!")
            else:
                print(f"Failed to download sample video: HTTP Status {response.status_code}")
        except Exception as e:
            print(f"Error downloading sample video: {e}")

# Producer-Consumer Video Broadcaster class
class VideoBroadcaster:
    def __init__(self):
        self.latest_frame = None
        self.is_running = False
        self.thread = None
        self.model_manager = ModelManager()
        self.cap = None
        self.current_source = None
        self.loop = None

    def start(self, loop):
        self.loop = loop
        self.is_running = True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def stop(self):
        self.is_running = False
        if self.cap:
            self.cap.release()

    def _run(self):
        # 1. Download sample video if not present
        download_sample_video()
        
        # 2. Start default capture
        self.current_source = "sample"
        self.cap = cv2.VideoCapture("sample.mp4")
        
        target_fps = 30
        frame_time = 1.0 / target_fps
        
        print("Broadcaster thread started.")
        
        while self.is_running:
            start_time = time.time()
            
            # A. Check for source type changes
            if config.source_type != self.current_source:
                print(f"Switching source from {self.current_source} to {config.source_type}...")
                if self.cap:
                    self.cap.release()
                
                if config.source_type == "sample":
                    self.cap = cv2.VideoCapture("sample.mp4")
                    self.current_source = "sample"
                elif config.source_type == "webcam":
                    self.cap = cv2.VideoCapture(0)
                    if not self.cap.isOpened():
                        print("Webcam not available! Falling back to sample video.")
                        self.cap = cv2.VideoCapture("sample.mp4")
                        self.current_source = "sample"
                        config.source_type = "sample"
                        if self.loop:
                            asyncio.run_coroutine_threadsafe(
                                broadcast_system_log("Failed to access Webcam. Reverted to Sample Video."),
                                self.loop
                            )
                    else:
                        self.current_source = "webcam"
                elif config.source_type == "upload":
                    self.cap = cv2.VideoCapture("uploaded_video.mp4")
                    self.current_source = "upload"
                    
                # Reset tracking history for new source session
                self.model_manager.custom_tracker = self.model_manager.custom_tracker.__class__(
                    max_age=25, min_hits=2, iou_threshold=0.25
                )
                self.model_manager.track_history.clear()
                self.model_manager.track_last_seen.clear()
            
            # B. Pause handler
            if config.is_paused:
                time.sleep(0.1)
                continue
                
            # C. Capture frames
            if not self.cap or not self.cap.isOpened():
                time.sleep(0.1)
                continue
                
            ret, frame = self.cap.read()
            if not ret:
                # Loop video files if they reach the end
                if self.current_source in ["sample", "upload"]:
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                else:
                    time.sleep(0.1)
                    continue
            
            # Resize image to reasonable width (e.g. 720px) to boost performance on standard CPUs
            h, w = frame.shape[:2]
            if w > 720:
                scale = 720.0 / w
                frame = cv2.resize(frame, (720, int(h * scale)))
                
            # Load new model if selected in settings
            if self.model_manager.model_name != config.model_name:
                self.model_manager.load_model(config.model_name)
                
            # D. Run Object Detection and Tracking
            annotated_frame, telemetry = self.model_manager.process_frame(
                frame,
                conf_threshold=config.conf_threshold,
                iou_threshold=config.iou_threshold,
                tracker_type=config.tracker_type,
                filter_classes=config.filter_classes
            )
            
            # E. Encode annotated image
            ret_enc, jpeg = cv2.imencode('.jpg', annotated_frame)
            if ret_enc:
                self.latest_frame = jpeg.tobytes()
                
            # F. Broadcast Telemetry metrics
            if self.loop:
                asyncio.run_coroutine_threadsafe(
                    broadcast_telemetry(telemetry),
                    self.loop
                )
                
            # G. Regulate frame rate to match target FPS
            elapsed = time.time() - start_time
            sleep_duration = frame_time - elapsed
            if sleep_duration > 0:
                time.sleep(sleep_duration)

broadcaster = VideoBroadcaster()

# App Startup event handler
main_loop = None

@app.on_event("startup")
async def startup_event():
    global main_loop
    main_loop = asyncio.get_running_loop()
    # Start background capture thread
    broadcaster.start(main_loop)

@app.on_event("shutdown")
def shutdown_event():
    broadcaster.stop()

# Routes
@app.get("/")
async def get_index():
    """Serves the dashboard dashboard HTML page."""
    return FileResponse("templates/index.html")

@app.get("/video_feed")
async def get_video_feed():
    """Streams the processed video frames in MJPEG streaming format."""
    async def feed_generator():
        while True:
            frame = broadcaster.latest_frame
            if frame is None:
                await asyncio.sleep(0.04)
                continue
            
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
            await asyncio.sleep(0.04) # cap stream to ~25 FPS to save bandwidth
            
    return StreamingResponse(feed_generator(), media_type="multipart/x-mixed-replace; boundary=frame")

@app.post("/change_source")
async def post_change_source(source_type: str = Query(..., description="Target video source: sample, webcam, upload")):
    if source_type not in ["sample", "webcam", "upload"]:
        return JSONResponse(status_code=400, content={"message": "Invalid source type"})
        
    config.source_type = source_type
    return {"status": "ok", "message": f"Video source changing to {source_type}."}

@app.post("/upload_video")
async def post_upload_video(file: UploadFile = File(...)):
    """Saves the uploaded file and switches source selection to uploaded video."""
    try:
        # Check extensions
        file_ext = os.path.splitext(file.filename)[1].lower()
        if file_ext not in [".mp4", ".avi", ".mov", ".mkv"]:
            return JSONResponse(status_code=400, content={"message": "Unsupported file format. Use mp4, avi, mov, or mkv."})
            
        save_path = "uploaded_video.mp4"
        with open(save_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
            
        # Switch source to uploaded
        config.source_type = "upload"
        return {"status": "ok", "message": "Video uploaded successfully."}
    except Exception as e:
        return JSONResponse(status_code=500, content={"message": f"Upload failed: {str(e)}"})

@app.post("/pause_stream")
async def post_pause_stream():
    config.is_paused = True
    return {"status": "paused"}

@app.post("/resume_stream")
async def post_resume_stream():
    config.is_paused = False
    return {"status": "resumed"}

# WebSocket Endpoint
@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    active_websockets.add(websocket)
    print("New WebSocket client connected.")
    
    await websocket.send_json({"system_log": "Telemetry stream connected successfully."})
    
    try:
        while True:
            # Wait for any messages from client (configurations)
            data = await websocket.receive_json()
            if data.get("action") == "update_config":
                # Update configurations
                config.model_name = data.get("model_name", config.model_name)
                config.tracker_type = data.get("tracker_type", config.tracker_type)
                config.conf_threshold = data.get("conf_threshold", config.conf_threshold)
                config.iou_threshold = data.get("iou_threshold", config.iou_threshold)
                config.filter_classes = data.get("filter_classes", None) # List or None
                
    except WebSocketDisconnect:
        print("WebSocket client disconnected.")
        if websocket in active_websockets:
            active_websockets.remove(websocket)
    except Exception as e:
        print(f"WebSocket exception: {e}")
        if websocket in active_websockets:
            active_websockets.remove(websocket)
