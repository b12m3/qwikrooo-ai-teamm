
import cv2
import json
import numpy as np

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from recognition import extract_embedding, verify_driver


MAX_IMAGE_SIZE = 5 * 1024 * 1024  # 5 MB

app = FastAPI(
    title="Qwikrooo AI Service",
    description="Face Enrollment and Driver Verification API",
    version="1.0.0"
)


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "Qwikrooo AI Service"
    }


async def decode_image(file: UploadFile):

    if file.content_type not in ["image/jpeg", "image/png"]:
        raise HTTPException(
            status_code=400,
            detail="Only JPEG and PNG images are supported."
        )

    image_bytes = await file.read(MAX_IMAGE_SIZE + 1)

    if not image_bytes:
        raise HTTPException(
            status_code=400,
            detail="Uploaded image is empty."
        )

    if len(image_bytes) > MAX_IMAGE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="Image size must not exceed 5 MB."
        )

    image_array = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

    if image is None:
        raise HTTPException(
            status_code=400,
            detail="Invalid image file."
        )

    return image


def parse_reference_embedding(reference_embedding: str):

    raw_embedding = reference_embedding.strip()

    try:
        if raw_embedding.startswith("["):
            reference_values = json.loads(raw_embedding)
        else:
            reference_values = [
                float(value.strip())
                for value in raw_embedding.split(",")
            ]

        reference_array = np.asarray(
            reference_values,
            dtype=np.float32
        )

    except (ValueError, TypeError):
        raise ValueError(
            "Reference embedding must be a valid list of numbers."
        )

    if reference_array.shape != (512,):
        raise ValueError(
            "Reference embedding must contain exactly 512 values."
        )

    if not np.isfinite(reference_array).all():
        raise ValueError(
            "Reference embedding contains invalid values."
        )

    return reference_array


@app.post("/face/enroll")
async def enroll_face(file: UploadFile = File(...)):

    image = await decode_image(file)

    try:
        embedding = extract_embedding(image)

        return {
            "success": True,
            "embedding": embedding.tolist(),
            "embedding_size": int(embedding.size)
        }

    except (ValueError, TypeError) as error:
        raise HTTPException(
            status_code=422,
            detail=str(error)
        )

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="An internal error occurred during face enrollment."
        )


@app.post("/face/verify")
async def verify_face(
    file: UploadFile = File(...),
    reference_embedding: str = Form(...),
    threshold: float = Form(0.70)
):

    image = await decode_image(file)

    try:
        reference_array = parse_reference_embedding(
            reference_embedding
        )

        result = verify_driver(
            image,
            reference_array,
            threshold
        )

        return {
            "success": True,
            "verified": result["verified"],
            "similarity": result["similarity"],
            "threshold": result["threshold"]
        }

    except (ValueError, TypeError) as error:
        raise HTTPException(
            status_code=422,
            detail=str(error)
        )

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="An internal error occurred during face verification."
        )
