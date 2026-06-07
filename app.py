from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from PIL import Image
import io, time, torch

app = FastAPI(title="AI Avatar — BLIP")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

processor = None
model     = None


@app.on_event("startup")
async def startup():
    global processor, model
    from transformers import BlipProcessor, BlipForConditionalGeneration

    print("Loading BLIP model…")
    processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    model     = BlipForConditionalGeneration.from_pretrained(
        "Salesforce/blip-image-captioning-base",
        torch_dtype=torch.float32,
    )
    model.eval()
    print("BLIP ready.")


@app.get("/")
async def root():
    return FileResponse("index.html")


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")

    data  = await file.read()
    image = Image.open(io.BytesIO(data)).convert("RGB")

    inputs = processor(image, return_tensors="pt")

    t0 = time.perf_counter()
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=50,
            num_beams=4,
            return_dict_in_generate=True,
            output_scores=True,
        )
    inference_ms = round((time.perf_counter() - t0) * 1000, 1)

    description = processor.decode(output.sequences[0], skip_special_tokens=True)

    # Length-normalised log-prob of best beam → confidence in [0.05, 0.99]
    if hasattr(output, "sequences_scores") and output.sequences_scores is not None:
        log_prob   = float(output.sequences_scores[0])
        confidence = round(float(torch.exp(torch.tensor(log_prob)).clamp(0.05, 0.99)), 2)
    else:
        confidence = 0.80

    return {
        "description":  description,
        "confidence":   confidence,
        "model":        "BLIP",
        "inference_ms": inference_ms,
    }
