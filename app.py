from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import StreamingResponse, JSONResponse
import cv2
import numpy as np
from io import BytesIO
from typing import List
import gc

app = FastAPI(title="AHMAD RDX Optimized Watermark Remover")

# ---- SETTINGS (LOW RAM SAFE) ----
MAX_WIDTH = 1280          # auto resize if larger
MAX_BATCH = 5             # batch limit (safe for 512MB)
INPAINT_RADIUS = 3

# ---------- AUTO WATERMARK DETECTION ----------
def detect_watermark_mask(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # detect bright watermark
    _, bright_mask = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)

    # detect dark watermark
    _, dark_mask = cv2.threshold(gray, 50, 255, cv2.THRESH_BINARY_INV)

    mask = cv2.bitwise_or(bright_mask, dark_mask)

    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)

    return mask

# ---------- MAIN PROCESS ----------
def process_image(image_bytes):
    np_arr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    if img is None:
        return None

    # Auto resize for RAM safety
    h, w = img.shape[:2]
    if w > MAX_WIDTH:
        scale = MAX_WIDTH / w
        img = cv2.resize(img, None, fx=scale, fy=scale)

    mask = detect_watermark_mask(img)

    result = cv2.inpaint(img, mask, INPAINT_RADIUS, cv2.INPAINT_TELEA)

    return result

# ---------- SINGLE REMOVE ----------
@app.post("/remove")
async def remove_single(file: UploadFile = File(...)):

    contents = await file.read()
    result = process_image(contents)

    if result is None:
        raise HTTPException(status_code=400, detail="Invalid image")

    _, buffer = cv2.imencode(".png", result)
    io_buf = BytesIO(buffer)

    # Free memory
    gc.collect()

    return StreamingResponse(io_buf, media_type="image/png")

# ---------- BATCH REMOVE ----------
@app.post("/batch_remove")
async def batch_remove(files: List[UploadFile] = File(...)):

    if len(files) > MAX_BATCH:
        raise HTTPException(
            status_code=400,
            detail=f"Max {MAX_BATCH} images allowed per batch (512MB safe mode)"
        )

    results = []

    for file in files:
        contents = await file.read()
        result = process_image(contents)

        if result is None:
            results.append({"file": file.filename, "status": "failed"})
            continue

        save_name = f"cleaned_{file.filename}"
        cv2.imwrite(save_name, result)

        results.append({
            "file": file.filename,
            "saved_as": save_name,
            "status": "success"
        })

        gc.collect()

    return {"results": results}
