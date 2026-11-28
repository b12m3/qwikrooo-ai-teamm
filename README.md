# Qwikrooo AI Service

## 1. Project Overview

Qwikrooo AI Service is a Python-based REST API built with FastAPI. It provides face enrollment and driver identity verification for the Qwikrooo Smart Last-Mile Delivery Platform.

### Main Features

- **Face Enrollment:** Extracts a 512-dimensional face embedding from a driver's image.
- **Face Verification:** Compares a new face image against a previously stored reference embedding.
- **Image Validation:** Validates uploaded image formats and file sizes.
- **REST API:** Provides HTTP endpoints for integration with the Node.js Backend.

### System Architecture

1. The Mobile App captures the driver's face.
2. The Node.js Backend receives the image and manages the Driver ID.
3. The Backend sends the image to the Python AI Service.
4. The AI Service processes the image and returns an embedding or verification result.
5. The Backend stores enrollment embeddings securely and associates them with Driver IDs.

**Responsibility Separation:**

- Mobile App: Camera access and image capture.
- Node.js Backend: Driver management, database operations, and API integration.
- Python AI Service: Face embedding extraction and identity verification.

The AI Service does not manage the database or store driver records.

---

## 2. Technologies Used

- Python 3.12
- FastAPI
- Uvicorn
- OpenCV
- NumPy
- InsightFace
- ONNX Runtime
- Pytest

---

## 3. Installation

Clone the repository:

```bash
git clone https://github.com/b12m3/qwikrooo-ai-teamm.git
cd qwikrooo-ai-teamm
```

Create and activate a virtual environment:

```powershell
python -m venv venv
venv\Scripts\activate
```

Install the project dependencies:

```bash
pip install -r requirements.txt
```

Make sure all required AI dependencies are included in `requirements.txt`.

---

## 4. Running the API

Start the FastAPI service from the project root directory:

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

The service listens on port `8000`.

### Local Development

When both Node.js and FastAPI run on the same machine, use:

```text
http://127.0.0.1:8000
```

### Backend Integration on Different Machines

If Node.js runs on another machine or inside a separate Docker container, `127.0.0.1` will refer to the Node.js environment itself, not the AI Service.

In that case, use the reachable IP address or internal hostname of the AI Service:

```text
http://AI-SERVICE-HOST:8000
```

For Docker deployments, both services should be connected to an appropriate shared network.

**Important:** Binding to `0.0.0.0` makes the service listen on available network interfaces. It does not by itself provide authentication, HTTPS, or firewall protection. Do not expose the development server publicly.

### Interactive API Documentation

Swagger UI:

```text
http://127.0.0.1:8000/docs
```

---

## 5. API Endpoints

### 5.1 Health Check

**Method:** `GET`

**Endpoint:**

```http
/health
```

Checks whether the AI service is running.

**Successful Response (200):**

```json
{
  "status": "healthy",
  "service": "Qwikrooo AI Service"
}
```

---

### 5.2 Face Enrollment

**Method:** `POST`

**Endpoint:**

```http
/face/enroll
```

Extracts a face embedding from the uploaded image.

**Request Content-Type:**

```text
multipart/form-data
```

**Request Parameters:**

| Parameter | Type | Required |
|---|---|---|
| file | Image File | Yes |

**Supported Formats:**

- JPEG
- PNG

**Maximum Image Size:** 5 MB.

**Successful Response (200):**

```json
{
  "success": true,
  "embedding": [512 numerical values],
  "embedding_size": 512
}
```

The Backend must securely store the returned embedding and associate it with the driver's ID.

---

### 5.3 Face Verification

**Method:** `POST`

**Endpoint:**

```http
/face/verify
```

Compares a newly uploaded face image with a previously stored reference embedding.

**Request Content-Type:**

```text
multipart/form-data
```

**Request Parameters:**

| Parameter | Type | Required | Description |
|---|---|---|---|
| file | Image File | Yes | New face image |
| reference_embedding | String | Yes | Previously stored 512-dimensional embedding |
| threshold | Float | No | Similarity threshold (default: 0.70) |

The reference embedding can be provided as a JSON array string or comma-separated numerical values.

**Example Request:**

```text
file: driver.jpg
reference_embedding: [0.12, 0.25, ...]
threshold: 0.70
```

**Successful Response (200):**

```json
{
  "success": true,
  "verified": true,
  "similarity": 0.85,
  "threshold": 0.70
}
```

**Response Fields:**

| Field | Description |
|---|---|
| success | Indicates successful API processing |
| verified | Whether the similarity meets the threshold |
| similarity | Calculated cosine similarity |
| threshold | Threshold used for verification |

The verification decision follows this rule:

```text
similarity >= threshold
```

The current threshold of `0.70` is a temporary development value. It must be evaluated and calibrated using a representative dataset before production deployment.

---

## 6. Error Handling

The API may return the following HTTP status codes:

| Status Code | Description |
|---|---|
| 400 | Invalid image or unsupported image format |
| 413 | Uploaded image exceeds 5 MB |
| 422 | Invalid input, missing face, multiple faces, or invalid embedding |
| 500 | Internal server error |

**Example Error Response:**

```json
{
  "detail": "No face detected"
}
```

The Node.js Backend should handle unsuccessful HTTP responses and avoid treating failed requests as successful verifications.

---

## 7. Node.js Backend Integration

The Node.js Backend is responsible for:

- Receiving images from the Mobile App.
- Managing Driver IDs.
- Sending images to the AI Service.
- Storing enrollment embeddings securely.
- Retrieving stored embeddings during verification.
- Handling the AI Service responses.

### 7.1 Enrollment Flow

1. Receive the driver's image from the Mobile App.
2. Send the image to `/face/enroll`.
3. Receive the 512-dimensional embedding.
4. Store the embedding securely in the database.
5. Associate the embedding with the corresponding Driver ID.

### 7.2 Verification Flow

1. Receive a new face image.
2. Retrieve the driver's reference embedding from the database.
3. Send the image and reference embedding to `/face/verify`.
4. Receive the verification result.
5. Handle the result according to the application's business logic.

### 7.3 Node.js Example – Enrollment

Using Node.js 18+:

```javascript
const fs = require("fs");

async function enrollDriver(imagePath) {
    const imageBuffer = fs.readFileSync(imagePath);

    const formData = new FormData();

    formData.append(
        "file",
        new Blob([imageBuffer], { type: "image/jpeg" }),
        "driver.jpg"
    );

    const response = await fetch(
        "http://127.0.0.1:8000/face/enroll",
        {
            method: "POST",
            body: formData
        }
    );

    if (!response.ok) {
        throw new Error(await response.text());
    }

    return await response.json();
}
```

Replace `127.0.0.1` with the reachable AI Service address when the services run in separate environments.

### 7.4 Node.js Example – Verification

```javascript
const fs = require("fs");

async function verifyDriver(imagePath, referenceEmbedding) {
    const imageBuffer = fs.readFileSync(imagePath);

    const formData = new FormData();

    formData.append(
        "file",
        new Blob([imageBuffer], { type: "image/jpeg" }),
        "driver.jpg"
    );

    formData.append(
        "reference_embedding",
        JSON.stringify(referenceEmbedding)
    );

    formData.append("threshold", "0.70");

    const response = await fetch(
        "http://127.0.0.1:8000/face/verify",
        {
            method: "POST",
            body: formData
        }
    );

    if (!response.ok) {
        throw new Error(await response.text());
    }

    return await response.json();
}
```

**Important:** Do not manually set the `Content-Type` header when using native Node.js FormData. Fetch generates the required multipart boundary automatically.

These examples demonstrate communication with the AI Service. Database operations and Driver ID handling must be implemented by the Node.js Backend.

---

## 8. Security Considerations

- Face embeddings are sensitive biometric data.
- Store embeddings securely in the Backend database.
- Do not expose embeddings in application logs or public responses.
- Use HTTPS in deployed environments.
- Protect API endpoints with authentication and access controls before production deployment.
- Apply appropriate request size limits and rate limiting at the deployment layer.
- The current implementation does not include liveness detection.
- The current development configuration is not a complete production security setup.

---

## 9. Automated Testing

Run the API tests from the project root:

```bash
python -m pytest tests/test_api.py -v
```

The current test suite covers:

- Health check.
- Face enrollment.
- Face verification.
- Invalid image handling.
- Large image handling.
- Invalid reference embedding.

The tests use mocked recognition functions for enrollment and verification endpoint tests. They verify API behavior and request handling, not the biometric accuracy of the recognition model.

---

## 10. Project Status

The current AI Service provides:

- Face embedding extraction.
- Driver face verification.
- FastAPI REST endpoints.
- Image upload validation.
- Automated API tests.

Further work is required for production deployment, including security hardening, threshold calibration, liveness detection, and end-to-end integration testing with the Node.js Backend.