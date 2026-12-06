import io
import os
import time

import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image
from transformers import DonutProcessor, VisionEncoderDecoderModel

from receipt_utils import TASK_TOKENS, is_parsed, norm4, run_donut, trained_max_length

MODEL_ID = os.getenv("MODEL_ID", "models/donut-cord-4label")
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 40_000_000  # ~8000x5000; the model resizes to 960x720 anyway
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

processor = DonutProcessor.from_pretrained(MODEL_ID)
model = VisionEncoderDecoderModel.from_pretrained(MODEL_ID).to(DEVICE).eval()
MAX_NEW_TOKENS = trained_max_length(model.generation_config)

app = FastAPI(title="DONUT Receipt Extractor")


def bad_image():
    return HTTPException(status_code=400, detail="file bukan gambar yang valid")


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_ID, "device": DEVICE}


@app.post("/extract")
def extract(file: UploadFile = File(...)):
    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="file lebih dari 10 MB")
    too_large = HTTPException(status_code=413, detail="resolusi gambar terlalu besar")
    try:
        image = Image.open(io.BytesIO(data))  # reads the header only
    except Image.DecompressionBombError:
        raise too_large
    except Exception:
        raise bad_image()
    if image.width * image.height > MAX_PIXELS:
        raise too_large
    try:
        image.load()
    except Exception:
        raise bad_image()

    t0 = time.perf_counter()
    seq, _ = run_donut(model, processor, image, TASK_TOKENS["4label"], MAX_NEW_TOKENS)
    tree = processor.token2json(seq)
    latency_ms = round((time.perf_counter() - t0) * 1000)

    parsed = is_parsed(tree)
    result = norm4(tree) if parsed else {}
    items = [
        {"item_name": item.get("nm"), "quantity": item.get("cnt"), "price": item.get("price")}
        for item in result.get("menu", [])
    ]
    return {
        "items": items,
        "total": result.get("total", {}).get("total_price"),
        "parsed": parsed,
        "raw_output": seq,
        "latency_ms": latency_ms,
    }
