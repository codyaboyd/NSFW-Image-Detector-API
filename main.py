import os
import io
import argparse
import asyncio
from typing import List, Optional, Dict, Any

import torch
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from PIL import Image
from pydantic import BaseModel
from transformers import pipeline

DEFAULT_MODEL = os.getenv("NSFW_MODEL_ID", "Falconsai/nsfw_image_detection")
DEFAULT_THRESHOLD = float(os.getenv("NSFW_THRESHOLD", "0.50"))

app = FastAPI(title="NSFW Image Scan API", version="1.0.0")

# Initialized at startup
clf = None
device = None
gpu_single_flight: Optional[asyncio.Semaphore] = None


class ScanResult(BaseModel):
    filename: str
    is_adult: bool
    threshold: float
    label_scores: Dict[str, float]
    top_label: str
    top_score: float


class ScanResponse(BaseModel):
    model_id: str
    device: str
    results: List[ScanResult]


def _normalize_label(label: str) -> str:
    # Some models use labels like "nsfw"/"sfw", others "porn"/"sexy"/"neutral" etc.
    return label.strip().lower()


def _decide_is_adult(label_scores: Dict[str, float], threshold: float) -> bool:
    # Heuristic: treat any of these labels as "adult" if score >= threshold.
    adultish = {"nsfw", "porn", "sexy", "hentai", "explicit", "adult"}
    for k, v in label_scores.items():
        if _normalize_label(k) in adultish and v >= threshold:
            return True

    # Fallback: if a model only outputs {sfw, nsfw}
    if "nsfw" in label_scores and label_scores["nsfw"] >= threshold:
        return True

    return False


def _scores_from_pipeline_output(out: List[Dict[str, Any]]) -> Dict[str, float]:
    # pipeline returns list of {label, score}
    scores = {}
    for item in out:
        label = str(item.get("label", "")).strip()
        score = float(item.get("score", 0.0))
        scores[label] = max(scores.get(label, 0.0), score)
    return scores


async def _infer_images(
    images: List[Image.Image],
    filenames: List[str],
    threshold: float,
) -> List[ScanResult]:
    # Optional single-flight lock for GPU
    if gpu_single_flight is not None and device.startswith("cuda"):
        async with gpu_single_flight:
            outputs = await asyncio.to_thread(clf, images)
    else:
        outputs = await asyncio.to_thread(clf, images)

    # When passing a list, HF pipeline returns a list (per image) of label-score lists
    results: List[ScanResult] = []
    if not isinstance(outputs, list) or (len(outputs) != len(images)):
        raise HTTPException(status_code=500, detail="Unexpected model output format.")

    for i, per_img_out in enumerate(outputs):
        if not isinstance(per_img_out, list):
            raise HTTPException(status_code=500, detail="Unexpected per-image output format.")

        label_scores = _scores_from_pipeline_output(per_img_out)

        # Top label
        top_label, top_score = ("", 0.0)
        if label_scores:
            top_label = max(label_scores.items(), key=lambda kv: kv[1])[0]
            top_score = float(label_scores[top_label])

        is_adult = _decide_is_adult(label_scores, threshold)

        results.append(
            ScanResult(
                filename=filenames[i],
                is_adult=is_adult,
                threshold=threshold,
                label_scores={k: float(v) for k, v in label_scores.items()},
                top_label=top_label,
                top_score=top_score,
            )
        )

    return results


def _load_image(upload: UploadFile) -> Image.Image:
    if upload.content_type is None or not upload.content_type.startswith("image/"):
        raise HTTPException(status_code=415, detail=f"Not an image: {upload.filename}")

    raw = upload.file.read()
    if not raw:
        raise HTTPException(status_code=400, detail=f"Empty file: {upload.filename}")

    try:
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        return img
    except Exception:
        raise HTTPException(status_code=400, detail=f"Could not decode image: {upload.filename}")


@app.on_event("startup")
async def startup_event():
    global clf, device, gpu_single_flight

    # Parse settings from env (these are set by the CLI entrypoint below)
    model_id = os.getenv("NSFW_MODEL_ID", DEFAULT_MODEL)
    device = os.getenv("NSFW_DEVICE", "cpu")
    single_flight = os.getenv("NSFW_GPU_SINGLE_FLIGHT", "0") == "1"

    # transformers pipeline "device" expects:
    # -1 for CPU, >=0 for GPU device index
    if device.startswith("cuda"):
        gpu_index = int(device.split(":")[1]) if ":" in device else 0
        pipe_device = gpu_index
    else:
        pipe_device = -1

    # Initialize pipeline
    clf = pipeline(
        task="image-classification",
        model=model_id,
        device=pipe_device,
    )

    # Optional: ensure only one GPU inference at a time
    if single_flight and device.startswith("cuda"):
        gpu_single_flight = asyncio.Semaphore(1)
    else:
        gpu_single_flight = None


@app.get("/health")
def health():
    return {"ok": True, "model_id": os.getenv("NSFW_MODEL_ID", DEFAULT_MODEL), "device": os.getenv("NSFW_DEVICE", "cpu")}


@app.post("/scan", response_model=ScanResponse)
async def scan_images(
    files: List[UploadFile] = File(..., description="One or more image files"),
    threshold: float = DEFAULT_THRESHOLD,
):
    if clf is None:
        raise HTTPException(status_code=503, detail="Model not ready.")

    if not files:
        raise HTTPException(status_code=400, detail="No files provided.")

    # Load images
    images: List[Image.Image] = []
    names: List[str] = []
    for f in files:
        img = _load_image(f)
        images.append(img)
        names.append(f.filename or "image")

    # Run inference (batched)
    results = await _infer_images(images, names, threshold)

    return ScanResponse(
        model_id=os.getenv("NSFW_MODEL_ID", DEFAULT_MODEL),
        device=os.getenv("NSFW_DEVICE", "cpu"),
        results=results,
    )


def main():
    parser = argparse.ArgumentParser(description="NSFW Image Scan API")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Hugging Face model id")
    parser.add_argument("--cuda", action="store_true", help="Use CUDA if available")
    parser.add_argument("--gpu", type=int, default=0, help="CUDA device index")
    parser.add_argument(
        "--gpu-single-flight",
        action="store_true",
        help="If using CUDA, only allow one GPU inference at a time (others wait).",
    )
    parser.add_argument("--workers", type=int, default=1, help="uvicorn workers (processes)")
    args = parser.parse_args()

    # Configure device
    use_cuda = args.cuda and torch.cuda.is_available()
    dev = f"cuda:{args.gpu}" if use_cuda else "cpu"

    os.environ["NSFW_MODEL_ID"] = args.model
    os.environ["NSFW_DEVICE"] = dev
    os.environ["NSFW_GPU_SINGLE_FLIGHT"] = "1" if args.gpu_single_flight else "0"

    import uvicorn
    uvicorn.run("main:app", host=args.host, port=args.port, workers=args.workers)


if __name__ == "__main__":
    main()
