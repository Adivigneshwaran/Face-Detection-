from flask import Flask, request, jsonify, render_template
from PIL import Image
import io
import torch
from facenet_pytorch import MTCNN, InceptionResnetV1

app = Flask(__name__)
app.config["TEMPLATES_AUTO_RELOAD"] = True

# ---------------------------
# Device (CPU / GPU)
# ---------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------------------
# Face Detector (MTCNN)
# post_process=True ensures proper pre-whitening
# ---------------------------
mtcnn = MTCNN(
    image_size=160,
    margin=20,
    post_process=True,
    device=device
)

# ---------------------------
# Face Embedding Model
# ---------------------------
model = InceptionResnetV1(
    pretrained="vggface2"
).eval().to(device)

# ---------------------------
# Embedding Extraction
# ---------------------------
def extract_face_embedding(image_bytes):
    try:
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        face = mtcnn(img)

        if face is None:
            return None

        face = face.unsqueeze(0).to(device)

        with torch.no_grad():
            embedding = model(face)

        return embedding

    except Exception:
        return None

# ---------------------------
# Face Comparison Logic
# ---------------------------
def compare_faces(img1, img2):
    emb1 = extract_face_embedding(img1)
    emb2 = extract_face_embedding(img2)

    if emb1 is None or emb2 is None:
        return {
            "error": "Face not detected in one or both images"
        }, 422

    distance = torch.dist(emb1, emb2).item()

    # PROFESSIONAL THRESHOLDS
    if distance < 0.6:
        result = "Same Person"
    elif distance < 0.85:
        result = "Possibly Same"
    else:
        result = "Different Person"

    return {
        "distance": round(distance, 4),
        "result": result
    }, 200

# ---------------------------
# Routes
# ---------------------------
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/compare", methods=["POST"])
def compare():
    if "reference" not in request.files or "candidate" not in request.files:
        return jsonify({"error": "Missing image files"}), 400

    img1 = request.files["reference"].read()
    img2 = request.files["candidate"].read()

    result, status = compare_faces(img1, img2)
    return jsonify(result), status

# ---------------------------
# Run Server
# ---------------------------
if __name__ == "__main__":
    app.run(debug=True, port=5000)
