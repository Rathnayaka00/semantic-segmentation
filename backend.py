from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from segmentation_service import load_model, segment_image_bytes

app = FastAPI(title="Semantic Segmentation API", version="1.0.0")

# Allow local tools (Streamlit) to call the API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def _load_model_once():
    load_model()


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/segment")
async def segment(file: UploadFile = File(...), detection_threshold: float = 0.5):
    try:
        image_bytes = await file.read()
        result = segment_image_bytes(image_bytes, detection_threshold=detection_threshold)
        return result
    except FileNotFoundError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover - defensive
        raise HTTPException(status_code=500, detail="Unexpected error") from exc

