import cv2
import numpy as np
import threading
import time
import os
from flask import Flask, render_template, Response, jsonify, request

# Try importing ultralytics for YOLO
YOLO_AVAILABLE = False
try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    pass

app = Flask(__name__)

# ─── Global States ────────────────────────────────────────────────────────────
class SystemState:
    def __init__(self):
        self.camera_source = "0"  # default webcam 0
        self.model_path = "runs/segment/train-4/weights/best.pt"
        self.enable_ai = True
        
        self.yolo_model = None
        self.model_loaded = False
        self.model_status = "AI Not Loaded"
        
        self.cap = None
        self.is_running = False
        
        # Frames
        self.current_frame = None
        self.annotated_frame = None
        self.frame_lock = threading.Lock()
        
        # Stats
        self.class_counts = {name: 0 for name in [
            "brush_holder", "brush_setter", "fixer", "gloves",
            "gsl_bracket", "insert", "rubber_brush", "rubber_bush"
        ]}
        self.assembly_passed = False
        self.rules_status = {
            "bracket": False,
            "inserts": False,
            "brush": False,
            "bushes": False,
            "ratio": False,
            "gloves": False
        }
        self.current_step = "STEP_1"
        self.step_description = "Assemble insert & rubber bush on fixer (0/4 done)"
        self.fps = 0
        self.latency_ms = 0
        self.connection_status = "Disconnected"

state = SystemState()

CLASS_NAMES = [
    "brush_holder", "brush_setter", "fixer", "gloves",
    "gsl_bracket", "insert", "rubber_brush", "rubber_bush"
]

CLASS_COLORS = [
    (255, 99, 71),   # brush_holder: Tomato
    (238, 130, 238), # brush_setter: Violet
    (30, 144, 255),  # fixer: Dodger blue
    (46, 139, 87),   # gloves: Sea green
    (255, 215, 0),   # gsl_bracket: Gold
    (0, 255, 127),   # insert: Spring green
    (255, 127, 80),  # rubber_brush: Coral
    (218, 112, 214)  # rubber_bush: Orchid
]

# ─── Model Loading ────────────────────────────────────────────────────────────
def load_yolo_model():
    if not YOLO_AVAILABLE:
        state.model_status = "Error: ultralytics not installed"
        state.model_loaded = False
        return False
    
    if not os.path.exists(state.model_path):
        state.model_status = f"Error: {state.model_path} not found"
        state.model_loaded = False
        return False
    
    state.model_status = "Loading..."
    try:
        model = YOLO(state.model_path)
        state.yolo_model = model
        state.model_loaded = True
        state.model_status = f"Loaded: {os.path.basename(state.model_path)}"
        return True
    except Exception as e:
        state.model_status = f"Load failed: {str(e)[:30]}"
        state.model_loaded = False
        return False

# ─── Frame Processing & Capture Loop ──────────────────────────────────────────
def capture_and_inference_loop():
    fps_counter = 0
    fps_start = time.time()
    
    while state.is_running:
        if state.cap is None or not state.cap.isOpened():
            # Try to connect
            source = state.camera_source
            if source.isdigit():
                source = int(source)
            
            state.connection_status = "Connecting..."
            cap = cv2.VideoCapture(source)
            if cap.isOpened():
                state.cap = cap
                state.connection_status = "Connected"
            else:
                state.connection_status = "Connection Failed"
                time.sleep(2.0)
                continue
        
        ret, frame = state.cap.read()
        if not ret:
            state.connection_status = "Signal Lost"
            time.sleep(0.5)
            continue
        
        fps_counter += 1
        now = time.time()
        if now - fps_start >= 1.0:
            state.fps = fps_counter
            fps_counter = 0
            fps_start = now
        
        temp_counts = {name: 0 for name in CLASS_NAMES}
        temp_passed = False
        temp_rules = {
            "bracket": False,
            "inserts": False,
            "brush": False,
            "bushes": False,
            "ratio": False,
            "gloves": False
        }
        annotated = None
        
        if state.enable_ai and state.model_loaded and state.yolo_model is not None:
            t0 = time.time()
            try:
                results = state.yolo_model.predict(frame, imgsz=320, verbose=False)
                state.latency_ms = int((time.time() - t0) * 1000)
                
                annotated = frame.copy()
                
                if results and len(results) > 0:
                    r = results[0]
                    # Update counts
                    if r.boxes is not None:
                        for box in r.boxes:
                            cls_id = int(box.cls[0])
                            if 0 <= cls_id < len(CLASS_NAMES):
                                name = CLASS_NAMES[cls_id]
                                temp_counts[name] += 1
                    
                    # Apply quality validation rules
                    bracket_count = temp_counts.get("gsl_bracket", 0)
                    insert_count = temp_counts.get("insert", 0)
                    brush_count = temp_counts.get("rubber_brush", 0)
                    bush_count = temp_counts.get("rubber_bush", 0)
                    gloves_count = temp_counts.get("gloves", 0)

                    temp_rules["bracket"] = bracket_count >= 1
                    temp_rules["inserts"] = insert_count >= 4
                    temp_rules["brush"] = brush_count >= 1
                    temp_rules["bushes"] = bush_count >= 8
                    
                    # 2 bushes per insert rule
                    ratio_ok = (bush_count >= 2 * insert_count) if insert_count > 0 else False
                    temp_rules["ratio"] = ratio_ok
                    temp_rules["gloves"] = gloves_count > 0
                    
                    # Quality passed check (independent of gloves presence for completed assembly)
                    temp_passed = (
                        temp_rules["bracket"] and 
                        temp_rules["inserts"] and 
                        temp_rules["brush"] and 
                        temp_rules["bushes"] and 
                        temp_rules["ratio"]
                    )

                    # Track assembly sequence step
                    if bracket_count == 0:
                        # Sub-assembly phase on the fixer
                        completed_subs = min(insert_count, bush_count)
                        if completed_subs < 4:
                            temp_step = "STEP_1"
                            temp_desc = f"Assemble insert & rubber bush on fixer ({completed_subs}/4 done)"
                        else:
                            temp_step = "STEP_2"
                            temp_desc = "4 sub-assemblies ready on fixer. Place GSL bracket."
                    else:
                        # Bracket present phase
                        if insert_count < 4 or bush_count < 4:
                            temp_step = "STEP_2"
                            temp_desc = f"Place GSL bracket & insert 4 sub-assemblies ({insert_count}/4 inserted)"
                        elif bush_count < 8:
                            temp_step = "STEP_3"
                            temp_desc = f"Turn over GSL bracket & add 4 rubber bushes on top ({bush_count}/8 total)"
                        elif brush_count < 1:
                            temp_step = "STEP_4"
                            temp_desc = "Place rubber brush (seal) on assembly"
                        else:
                            temp_step = "COMPLETE"
                            temp_desc = "GSL Assembly Fully Verified"
                    
                    # Draw segmentation overlays
                    if r.masks is not None and len(r.masks.xy) > 0:
                        overlay = annotated.copy()
                        for mask_xy, cls_tensor in zip(r.masks.xy, r.boxes.cls):
                            cls_id = int(cls_tensor)
                            if 0 <= cls_id < len(CLASS_NAMES):
                                color = CLASS_COLORS[cls_id]
                                pts = mask_xy.astype(np.int32)
                                cv2.fillPoly(overlay, [pts], color)
                                cv2.polylines(annotated, [pts], True, color, 2)
                        
                        # Blend transparency overlay
                        cv2.addWeighted(overlay, 0.4, annotated, 0.6, 0, annotated)
            except Exception as e:
                print(f"Inference error: {e}")
                state.latency_ms = 0
        
        with state.frame_lock:
            state.current_frame = frame.copy()
            state.annotated_frame = annotated.copy() if annotated is not None else None
            state.class_counts = temp_counts
            state.assembly_passed = temp_passed
            state.rules_status = temp_rules
            state.current_step = temp_step if 'temp_step' in locals() else "STEP_1"
            state.step_description = temp_desc if 'temp_desc' in locals() else "Assemble insert & rubber bush on fixer (0/4 done)"

        # Sleep slightly to prevent CPU maxing out
        time.sleep(0.01)
    
    if state.cap:
        state.cap.release()
        state.cap = None
    state.connection_status = "Disconnected"

def start_capture():
    if not state.is_running:
        state.is_running = True
        threading.Thread(target=capture_and_inference_loop, daemon=True).start()

def stop_capture():
    state.is_running = False

# ─── Flask Routes ─────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")

def gen_frames():
    while True:
        with state.frame_lock:
            # Use annotated frame if AI enabled & available, otherwise raw frame
            frame = None
            if state.enable_ai and state.annotated_frame is not None:
                frame = state.annotated_frame.copy()
            elif state.current_frame is not None:
                frame = state.current_frame.copy()
        
        if frame is not None:
            ret, buffer = cv2.imencode('.jpg', frame)
            if ret:
                frame_bytes = buffer.tobytes()
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        
        time.sleep(0.04)  # ~25 FPS stream rate

@app.route("/video_feed")
def video_feed():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route("/api/status")
def api_status():
    return jsonify({
        "connection_status": state.connection_status,
        "model_status": state.model_status,
        "model_loaded": state.model_loaded,
        "enable_ai": state.enable_ai,
        "class_counts": state.class_counts,
        "assembly_passed": state.assembly_passed,
        "rules_status": state.rules_status,
        "current_step": state.current_step,
        "step_description": state.step_description,
        "fps": state.fps,
        "latency_ms": state.latency_ms
    })

@app.route("/api/settings", methods=["POST"])
def api_settings():
    data = request.json
    if not data:
        return jsonify({"success": False, "error": "No data received"}), 400
    
    # Update camera source if changed
    new_source = str(data.get("camera_source", "0")).strip()
    source_changed = (new_source != state.camera_source)
    
    # Update model path if changed
    new_model = str(data.get("model_path", "")).strip()
    model_changed = (new_model and new_model != state.model_path)
    
    # Update enable AI status
    state.enable_ai = bool(data.get("enable_ai", True))
    
    if source_changed:
        state.camera_source = new_source
        if state.cap:
            state.cap.release()
            state.cap = None  # Force capture loop to reconnect
    
    if model_changed:
        state.model_path = new_model
        load_yolo_model()
        
    return jsonify({"success": True})

# ─── Server Startup ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Attempt to load model at start
    load_yolo_model()
    # Start live feed reader thread
    start_capture()
    # Run server
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
