"""AI engine adapter: reuses fall_detection_all_in_one.py as-is (no algorithm code is copied here)."""
import base64, os, shutil, subprocess, sys, threading, time
import torch
from collections import deque
from datetime import datetime
from typing import Any, Dict, Optional

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
import cv2

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

print(f"[Detector] Using device: {DEVICE}")
if DEVICE.startswith("cuda"):
    print(f"[Detector] GPU: {torch.cuda.get_device_name(0)}")

try:
    import fall_detection_all_in_one as fd
    ENGINE_ERROR: Optional[str] = None
except Exception as exc:                      # web must still open if the engine cannot import
    fd, ENGINE_ERROR = None, f"{type(exc).__name__}: {exc}"

YOLO_MODELS = {"YOLOv8n-Pose": "yolov8n-pose.pt", "YOLOv8s-Pose": "yolov8s-pose.pt",
               "YOLOv8m-Pose": "yolov8m-pose.pt", "YOLO11s-Pose": "yolo11s-pose.pt"}
FEATURES = ("torso_angle", "vertical_velocity", "angular_velocity", "aspect_ratio", "height_ratio", "stillness_energy")
LOGS: deque = deque(maxlen=500)
STATS = {"rapid": 0, "falls": 0, "confirmed": 0, "people": 0, "fps": 0.0, "ml_conf": None, "persons": []}
_lock = threading.Lock()


def available_models() -> Dict[str, bool]:
    return {label: os.path.exists(os.path.join(ROOT, f)) for label, f in YOLO_MODELS.items()}


def build_pipeline(model_file: str, fps: float = 30.0):
    if fd is None:
        raise RuntimeError(f"Fall detection engine could not be imported ({ENGINE_ERROR})")
    path = os.path.join(ROOT, model_file)
    if model_file not in YOLO_MODELS.values() or not os.path.exists(path):
        raise FileNotFoundError(f"YOLO model file '{model_file}' was not found in {ROOT}")
    return fd.FallDetectionPipeline(model_name=path, fps=fps, device=DEVICE)    # also loads the MLP once (or disables it)


def ml_available(pipe=None) -> bool:
    if pipe is not None:
        return bool(pipe.ml_support.available)
    return all(os.path.exists(os.path.join(ROOT, f)) for f in
               ("rapid_descent_mlp.pkl", "rapid_descent_scaler.pkl", "rapid_descent_feature_columns.pkl"))


def snapshot(pipe) -> list:
    """Per-person data read from the pipeline's tracklets (read-only)."""
    out = []
    for t in pipe.tracker.tracklets.values():
        if not t.confirmed or t.last_data is None:
            continue
        if not t.is_visible and t.state not in fd.ALERT_STATES:
            continue
        f, ml = t.last_data["features"], t.ml_result
        out.append({"person_id": t.track_id, "state": t.state,
                    "features": {k: round(float(f[k]), 3) for k in FEATURES},
                    "ml": {"label": ml["label"], "probability": round(ml["prob"], 4), "pct_text": ml["pct_text"]} if ml else None})
    return out


def nice(x):
    return x.replace("_", " ")


def track_events(persons: list, last: dict, counters: dict, update_global: bool = True):
    """Detects state / ML changes -> detection log + counters (no per-frame spam)."""
    for p in persons:
        pid, st, ml = p["person_id"], p["state"], p["ml"]
        key = (st, ml["pct_text"] if ml else None)
        if last.get(pid) == key:
            continue
        prev_state = last.get(pid, (None,))[0]
        last[pid] = key
        if st != prev_state:
            for name, state in (("rapid", "RAPID_DESCENT"), ("falls", "FALL_DETECTED"), ("confirmed", "CONFIRMED_FALL")):
                if st == state:
                    counters[name] = counters.get(name, 0) + 1
                    if update_global:
                        STATS[name] += 1
        if ml and update_global:
            counters.setdefault("ml", []).append(ml["probability"])
        with _lock:
            LOGS.appendleft({"time": datetime.now().strftime("%H:%M:%S"), "person": pid, "state": st,
                             "ml_label": ml["label"] if ml else None, "confidence": ml["pct_text"] if ml else None,
                             "event": f"State → {nice(st)}" if st != prev_state else "ML prediction updated"})


def _to_h264(src: str, dst: str):
    """cv2 writes mp4v which browsers cannot play -> re-encode to H.264 when ffmpeg is available."""
    try:
        import imageio_ffmpeg
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-i", src, "-c:v", "libx264", "-pix_fmt", "yuv420p",
                        "-movflags", "+faststart", "-an", dst], check=True, capture_output=True)
        os.remove(src)
    except Exception:
        shutil.move(src, dst)


def process_video(job: Dict[str, Any], src: str, dst: str, model_file: str):
    """Offline processing of an uploaded video with the original pipeline. Never raises."""
    t0, cap, writer = time.time(), None, None
    try:
        cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            raise ValueError("Cannot open this video file (corrupted or unsupported codec)")
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        fps = 30.0 if fps <= 0 or fps > 120 else fps
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        job["status"] = "loading_model"
        pipe = build_pipeline(model_file, fps)
        job["status"] = "processing"
        tmp, n, last, counters, people = dst + ".tmp.mp4", 0, {}, {}, set()
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            vis, _ = pipe.process_frame(frame, n / fps)
            writer.write(vis)
            persons = snapshot(pipe)
            people.update(p["person_id"] for p in persons)
            track_events(persons, last, counters)
            n += 1
            job["progress"] = min(99, int(n / total * 100))
        writer.release(); writer = None
        _to_h264(tmp, dst)
        ml = counters.get("ml")
        job.update(status="done", progress=100, summary={
            "people_detected": len(people), "fall_events": counters.get("falls", 0),
            "confirmed_falls": counters.get("confirmed", 0),
            "avg_ml_confidence": round(sum(ml) / len(ml) * 100, 2) if ml else None,
            "processing_time_sec": round(time.time() - t0, 1), "frames": n, "model": model_file,
            "total_detections": counters.get("rapid", 0), "no_falls": max(counters.get("rapid", 0) - counters.get("falls", 0), 0),
            "fps": round(n / max(time.time() - t0, 1e-3), 1),
            "ml_enabled": ml_available(pipe)})
    except Exception as exc:
        job.update(status="error", error=f"{type(exc).__name__}: {exc}")
    finally:
        if writer is not None:
            writer.release()
        if cap is not None:
            cap.release()


class LiveStream:
    """Frame-by-frame live source (webcam index or 'demo' synthetic video) for the WebSocket."""
    def __init__(self, source: str, model_file: str):
        self.pipe = build_pipeline(model_file)
        if source == "demo":
            demo = os.path.join(ROOT, "demo_fall_with_occlusion.mp4")
            if not os.path.exists(demo):
                fd.generate_fall_test_video(demo)
            source = demo
        self.is_cam = str(source).isdigit()

        if self.is_cam:
            if sys.platform.startswith("win"):
                self.cap = cv2.VideoCapture(int(source), cv2.CAP_DSHOW)
            else:
                self.cap = cv2.VideoCapture(int(source))
        else:
            self.cap = cv2.VideoCapture(source)
        if not self.cap.isOpened():
            raise ValueError(f"Cannot open video source '{source}' (check the camera permission / index)")
        fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.video_fps = 30.0 if fps <= 0 or fps > 120 else fps
        self.n, self.last, self.counters = 0, {}, {}
        if "demo" in str(source):
            self.pipe.add_furniture_zone("Coffee Table", [(300, 310), (620, 310), (620, 440), (300, 440)])

    def next(self) -> Optional[dict]:
        t0 = time.time()
        ok, frame = self.cap.read()
        if not ok or frame is None:
            return None
        ts = time.perf_counter() if self.is_cam else self.n / self.video_fps
        self.n += 1
        vis, _ = self.pipe.process_frame(frame, ts)
        persons = snapshot(self.pipe)
        track_events(persons, self.last, self.counters)
        fps = 1.0 / max(time.time() - t0, 1e-4)
        self.pipe.fps = fps
        h, w = vis.shape[:2]
        if w > 960:
            vis = cv2.resize(vis, (960, int(h * 960 / w)))
        ok, buf = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 70])
        ml = [p["ml"]["probability"] for p in persons if p["ml"]]
        STATS.update(fps=round(fps, 1), people=len(persons), persons=persons, ml_conf=round(max(ml) * 100, 2) if ml else None)
        return {"frame": base64.b64encode(buf).decode(), "persons": persons, "fps": round(fps, 1)}

    def close(self):
        self.cap.release()
