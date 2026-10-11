"""FastAPI server for the Fall Detection demo web. Run: python backend/main.py"""
import asyncio, os, sys, threading, uuid
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

import detector_service as ds
from data import DATASET, MODEL, PERFORMANCE

app = FastAPI(title="Fall Detection Demo API")
WORK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "work")
os.makedirs(WORK, exist_ok=True)
JOBS: dict = {}
ALLOWED = (".mp4", ".avi", ".mov", ".mkv")


@app.get("/api/status")
def status():
    s = ds.STATS
    persons = s["persons"]
    order = ["CONFIRMED_FALL", "FALL_DETECTED", "IMPACT", "INACTIVITY_CHECK", "RAPID_DESCENT", "MONITORING"]
    current = next((st for st in order if any(p["state"] == st for p in persons)), "MONITORING")
    return {"online": True, "engine_error": ds.ENGINE_ERROR, "ml_available": ds.ml_available(),
            "yolo_models": ds.available_models(), "current_state": current, "fps": s["fps"], "people": s["people"],
            "total_detections": s["rapid"], "falls_detected": s["falls"], "no_falls": max(s["rapid"] - s["falls"], 0),
            "confirmed_falls": s["confirmed"], "ml_confidence": s["ml_conf"], "persons": persons}


@app.get("/api/model")
def model():
    return {**MODEL, "available": ds.ml_available()}


@app.get("/api/dataset")
def dataset():
    return DATASET


@app.get("/api/performance")
def performance():
    return PERFORMANCE


@app.get("/api/logs")
def logs():
    return list(ds.LOGS)


@app.post("/api/upload")
async def upload(file: UploadFile = File(...), model: str = Form("yolov8n-pose.pt")):
    ext = os.path.splitext(file.filename or "")[1].lower()
    if ext not in ALLOWED:
        raise HTTPException(400, f"Unsupported format '{ext}'. Use: {', '.join(ALLOWED)}")
    if model not in ds.YOLO_MODELS.values() or not os.path.exists(os.path.join(ds.ROOT, model)):
        raise HTTPException(400, f"YOLO model file '{model}' was not found in the project folder")
    jid = uuid.uuid4().hex[:10]
    src, dst = os.path.join(WORK, f"{jid}_in{ext}"), os.path.join(WORK, f"{jid}_out.mp4")
    with open(src, "wb") as f:
        while chunk := await file.read(1 << 20):
            f.write(chunk)
    JOBS[jid] = {"id": jid, "status": "queued", "progress": 0, "filename": file.filename, "dst": dst}
    threading.Thread(target=ds.process_video, args=(JOBS[jid], src, dst, model), daemon=True).start()
    return {"id": jid}


@app.get("/api/result/{jid}")
def result(jid: str):
    job = JOBS.get(jid)
    if not job:
        raise HTTPException(404, "Unknown job id")
    return {k: v for k, v in job.items() if k != "dst"}


@app.get("/api/result/{jid}/video")
def result_video(jid: str, download: bool = False):
    job = JOBS.get(jid)
    if not job or job.get("status") != "done" or not os.path.exists(job["dst"]):
        raise HTTPException(404, "Result video is not ready")
    return FileResponse(job["dst"], media_type="video/mp4",
                        filename=f"fall_detection_result_{jid}.mp4" if download else None)


@app.websocket("/ws/detection")
async def ws_detection(ws: WebSocket, source: str = "demo", model: str = "yolov8n-pose.pt"):
    await ws.accept()
    stream = None
    try:
        stream = await asyncio.to_thread(ds.LiveStream, source, model)
        while True:
            msg = await asyncio.to_thread(stream.next)
            if msg is None:
                await ws.send_json({"ended": True})
                break
            await ws.send_json(msg)
    except WebSocketDisconnect:
        pass
    except Exception as exc:                       # readable error instead of a crash
        try:
            await ws.send_json({"error": f"{type(exc).__name__}: {exc}"})
        except Exception:
            pass
    finally:
        if stream:
            stream.close()


DIST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "frontend", "dist")
if os.path.isdir(DIST):                            # optional: `npm run build` -> everything on :8000
    app.mount("/", StaticFiles(directory=DIST, html=True), name="web")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
