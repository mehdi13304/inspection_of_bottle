
from fastapi import FastAPI, File, HTTPException, Query, UploadFile

from api.image_utils import ImageValidationError
from api.predictor import get_available_models, predict
from api.schemas import ModelType, PredictionResponse

app = FastAPI(
    title="Bottle Inspection API",
    description="API de detection des defauts sur les bouteilles (PatchCore / YOLO)",
    version="1.1.0"
)

@app.get("/health")
def health():
    return {
        "status": "ok",
        "message": "Bottle Inspection API is running",
        "models": get_available_models(),
    }

@app.post("/predict", response_model=PredictionResponse)
async def predict_endpoint(
    image: UploadFile = File(...),
    model: ModelType | None = Query(
        default=None,
        description="Backend de détection : 'patchcore' (défaut) ou 'yolo'.",
    ),
):
    try:
        # Lire le contenu de l'image
        image_bytes = await image.read()

        # Envoyer les bytes au modèle sélectionné (PatchCore ou YOLO)
        result = predict(image_bytes, model=model) if model is not None else predict(image_bytes)

        return PredictionResponse(**result)

    except ImageValidationError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except (FileNotFoundError, ImportError) as error:
        raise HTTPException(
            status_code=503,
            detail=str(error)
        )

    except Exception as error:
        import traceback
        traceback.print_exc()

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )
