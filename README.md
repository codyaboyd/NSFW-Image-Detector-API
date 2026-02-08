# NSFW-img-detector

Internal HTTP API for scanning images and detecting **adult / inappropriate (NSFW)** content using a Hugging Face image classification model.  
Supports **CPU**, **CUDA (GPU)**, image **batching**, and optional **single-flight GPU inference**.

---

## Features

- `POST /scan` – scan one or many images
- Returns:
  - `is_adult` boolean
  - raw `label_scores`
  - `top_label` + `top_score`
- CPU or GPU execution
- Optional GPU queueing (`--gpu-single-flight`)
- Simple FastAPI + Uvicorn stack

---

## Project Structure

```
.
├── main.py
├── requirements.txt
└── README.md
```

---

## Requirements

- Python **3.10+**
- Optional: NVIDIA GPU + CUDA-enabled PyTorch

---

## Installation

### Create a virtual environment (recommended)

```bash
python -m venv .venv
source .venv/bin/activate
```

Windows:
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Install dependencies

```bash
pip install -r requirements.txt
```

> For GPU usage, ensure you installed a CUDA-compatible PyTorch build.

---

## Running the Server

### CPU (default)

```bash
python main.py --host 0.0.0.0 --port 8000
```

Health check:
```bash
curl http://localhost:8000/health
```

---

### GPU (CUDA)

```bash
python main.py --cuda --gpu 0
```

---

### GPU single-flight mode

Ensures **only one GPU inference runs at a time** (requests queue).

```bash
python main.py --cuda --gpu 0 --gpu-single-flight
```

---

### Multiple workers

```bash
python main.py --workers 2
```

⚠️ On GPU, multiple workers each load their own model and can exhaust VRAM.  
Recommended on GPU: `--workers 1`

---

## Configuration

### CLI Flags

| Flag | Description |
|----|----|
| `--host` | Bind address (default `0.0.0.0`) |
| `--port` | Port (default `8000`) |
| `--model` | Hugging Face model ID |
| `--cuda` | Enable CUDA if available |
| `--gpu` | CUDA device index |
| `--gpu-single-flight` | One GPU inference at a time |
| `--workers` | Uvicorn worker processes |

Example:
```bash
python main.py --cuda --gpu 0 --model Falconsai/nsfw_image_detection
```

---

### Environment Variables

| Variable | Purpose |
|----|----|
| `NSFW_MODEL_ID` | Model ID |
| `NSFW_DEVICE` | `cpu` or `cuda:0` |
| `NSFW_GPU_SINGLE_FLIGHT` | `1` or `0` |
| `NSFW_THRESHOLD` | Default score threshold |

Example:
```bash
export NSFW_DEVICE=cuda:0
export NSFW_THRESHOLD=0.65
python main.py
```

---

## API Usage

### `GET /health`

```json
{
  "ok": true,
  "model_id": "Falconsai/nsfw_image_detection",
  "device": "cuda:0"
}
```

---

### `POST /scan`

- Content-Type: `multipart/form-data`
- Field name: `files`
- Optional query param: `threshold`

#### Single image

```bash
curl -X POST http://localhost:8000/scan \
  -F "files=@image.jpg"
```

#### Batch images

```bash
curl -X POST http://localhost:8000/scan \
  -F "files=@a.jpg" \
  -F "files=@b.png"
```

#### Override threshold

```bash
curl -X POST "http://localhost:8000/scan?threshold=0.7" \
  -F "files=@image.jpg"
```

---

## Response Format

```json
{
  "model_id": "Falconsai/nsfw_image_detection",
  "device": "cuda:0",
  "results": [
    {
      "filename": "image.jpg",
      "is_adult": false,
      "threshold": 0.5,
      "label_scores": {
        "sfw": 0.98,
        "nsfw": 0.02
      },
      "top_label": "sfw",
      "top_score": 0.98
    }
  ]
}
```

---

## Adult Decision Logic

- If any label in:
  ```
  nsfw, porn, sexy, hentai, explicit, adult
  ```
  has a score ≥ `threshold`, the image is flagged as `is_adult = true`.

This logic can be customized in:
```python
_decide_is_adult(...)
```

---

## Performance Notes

- Batch images in one request for best throughput
- GPU:
  - Prefer `--workers 1`
  - Use `--gpu-single-flight` if VRAM spikes occur
- Scale horizontally behind a load balancer if needed
