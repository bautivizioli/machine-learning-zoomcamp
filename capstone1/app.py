from fastapi import FastAPI, File, HTTPException, UploadFile

from predict import predict

app = FastAPI(
    title="Waste Classifier API",
    description="Classifies a photo of waste into cardboard, glass, metal, paper, plastic or trash.",
    version="1.0.0",
)


@app.get("/")
def home():
    return {"message": "Waste Classifier API. Send an image to POST /predict"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict_image(file: UploadFile = File(...)):
    # not async, so a prediction does not block /health
    image_bytes = file.file.read()
    try:
        return predict(image_bytes)
    except OSError:
        # PIL raises OSError for files that are not images and for damaged images
        raise HTTPException(status_code=400, detail="The file is not a valid image")
