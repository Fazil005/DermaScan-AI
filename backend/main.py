from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
import numpy as np
import tensorflow as tf
import io
import uvicorn
import cv2
import base64

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load TFLite model for prediction
TFLITE_PATH = "../models/dermascan_model.tflite"
interpreter = tf.lite.Interpreter(model_path=TFLITE_PATH)
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# Load Keras model for Grad-CAM
KERAS_PATH = "../models/dermascan_model.keras"
keras_model = tf.keras.models.load_model(KERAS_PATH)

# Build Grad-CAM model using efficientnetb0's own inputs
efficientnet_submodel = keras_model.layers[1]
last_conv_layer = efficientnet_submodel.get_layer('top_conv')
gradcam_model = tf.keras.Model(
    inputs=efficientnet_submodel.inputs,
    outputs=[last_conv_layer.output, efficientnet_submodel.output]
)

# Remaining top-level layers for manual forward pass
pooling_layer = keras_model.get_layer('global_average_pooling2d')
dropout_layer = keras_model.get_layer('dropout')
dense_layer = keras_model.get_layer('dense')

CLASSES = ['AK', 'BCC', 'BKL', 'DF', 'MEL', 'NV', 'SCC', 'VASC']

CLASS_INFO = {
    'AK': {
        'name': 'Actinic Keratosis',
        'risk': 'High',
        'description': 'A rough, scaly patch caused by years of sun exposure. Can develop into skin cancer if untreated.',
        'action': 'Seek specialist dermatological consultation urgently.'
    },
    'BCC': {
        'name': 'Basal Cell Carcinoma',
        'risk': 'High',
        'description': 'The most common form of skin cancer. Rarely spreads but needs prompt treatment.',
        'action': 'Seek specialist dermatological consultation urgently.'
    },
    'BKL': {
        'name': 'Benign Keratosis',
        'risk': 'Low',
        'description': 'A non-cancerous skin growth. Common in older adults and generally harmless.',
        'action': 'Monitor at home. Consult a doctor if it changes in size or color.'
    },
    'DF': {
        'name': 'Dermatofibroma',
        'risk': 'Low',
        'description': 'A common benign skin growth that is usually harmless.',
        'action': 'Monitor at home. No immediate action required.'
    },
    'MEL': {
        'name': 'Melanoma',
        'risk': 'High',
        'description': 'The most serious type of skin cancer. Early detection is critical.',
        'action': 'Seek specialist dermatological consultation urgently.'
    },
    'NV': {
        'name': 'Melanocytic Nevus (Mole)',
        'risk': 'Low',
        'description': 'A common mole. Usually harmless but monitor for changes.',
        'action': 'Monitor at home. Consult a doctor if it changes shape, size, or color.'
    },
    'SCC': {
        'name': 'Squamous Cell Carcinoma',
        'risk': 'High',
        'description': 'A common skin cancer that can spread if not treated early.',
        'action': 'Seek specialist dermatological consultation urgently.'
    },
    'VASC': {
        'name': 'Vascular Lesion',
        'risk': 'Moderate',
        'description': 'An abnormality of blood vessels in the skin. Usually benign but needs assessment.',
        'action': 'Consult a general physician within the week.'
    },
}

RISK_COLORS = {
    'Low': '#22c55e',
    'Moderate': '#f59e0b',
    'High': '#ef4444'
}


# ─── Image quality check ──────────────────────────────────────────────────────

def check_image_quality(image_bytes):
    nparr = np.frombuffer(image_bytes, np.uint8)
    img_cv = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if img_cv is None:
        return False, "Could not read the image. Please upload a valid JPG or PNG file."

    gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)

    blur_score = cv2.Laplacian(gray, cv2.CV_64F).var()
    if blur_score < 50:
        return False, f"Image is too blurry for reliable screening (sharpness score: {blur_score:.1f}). Please retake in better lighting with a steady hand."

    brightness = np.mean(gray)
    if brightness < 40:
        return False, "Image is too dark for reliable screening. Please retake in better lighting."
    if brightness > 220:
        return False, "Image is too bright or overexposed. Please retake away from direct light."

    return True, "OK"


# ─── Lesion detection gate ────────────────────────────────────────────────────
#
# Checks whether the image contains a localized skin anomaly worth sending
# to the classifier. Works by:
#   1. Masking out non-skin pixels using HSV skin-tone ranges
#      (tuned to cover Fitzpatrick Type III–VI, including wheat/brown tones)
#   2. Within the skin region, detecting concentrated areas of abnormal
#      pigmentation using adaptive thresholding on the L channel (LAB)
#   3. Checking if any such anomaly region is large enough and has sufficient
#      contrast against the surrounding skin baseline to be a real lesion
#
# Returns (True, score) if a lesion candidate is found.
# Returns (False, score) if the image looks like normal clean skin.
#
# Thresholds are intentionally conservative — it is safer to send a
# borderline image to the classifier than to miss a real lesion.

def detect_lesion(image_bytes):
    nparr = np.frombuffer(image_bytes, np.uint8)
    img_cv = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if img_cv is None:
        return True, 0.0  # if we can't read it, let the classifier handle it

    img_resized = cv2.resize(img_cv, (224, 224))
    H, W = 224, 224
    total_pixels = H * W
    BORDER = 5  # pixels from edge — contours touching this are background, not lesions

    # ── Step 1: Skin segmentation in HSV ──
    # Covers Fitzpatrick III–VI (wheat, brown, dark brown).
    # Saturation >= 30 and value >= 80 cuts out dark backgrounds and grey surfaces.
    hsv = cv2.cvtColor(img_resized, cv2.COLOR_BGR2HSV)
    lower_skin  = np.array([0,   30, 80],  dtype=np.uint8)
    upper_skin  = np.array([25, 220, 255], dtype=np.uint8)
    skin_mask   = cv2.inRange(hsv, lower_skin, upper_skin)
    lower_skin2 = np.array([170, 30, 80],  dtype=np.uint8)
    upper_skin2 = np.array([180, 220, 255], dtype=np.uint8)
    skin_mask   = cv2.bitwise_or(skin_mask, cv2.inRange(hsv, lower_skin2, upper_skin2))

    # Morphological cleanup to remove isolated noise pixels
    kernel_clean = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_OPEN,  kernel_clean)
    skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_CLOSE, kernel_clean)

    skin_pixel_count = np.sum(skin_mask > 0)
    if skin_pixel_count < total_pixels * 0.20:
        return True, 0.0  # defer to classifier — unusual image

    # ── Step 2: Anomaly detection in LAB L-channel ──
    lab       = cv2.cvtColor(img_resized, cv2.COLOR_BGR2LAB)
    l_channel = lab[:, :, 0]
    skin_pixels_l = l_channel[skin_mask > 0]
    if len(skin_pixels_l) == 0:
        return True, 0.0

    skin_median = np.median(skin_pixels_l)
    skin_std    = np.std(skin_pixels_l)

    # 2.0 std devs threshold — conservative to avoid flagging normal skin variation
    anomaly_threshold = max(skin_std * 2.0, 12)

    anomaly_mask = np.zeros_like(l_channel, dtype=np.uint8)
    anomaly_mask[(skin_mask > 0) &
                 (np.abs(l_channel.astype(np.float32) - skin_median) > anomaly_threshold)] = 255

    # ── Step 3: Contour analysis ──
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    anomaly_mask = cv2.morphologyEx(anomaly_mask, cv2.MORPH_CLOSE, kernel)
    anomaly_mask = cv2.morphologyEx(anomaly_mask, cv2.MORPH_OPEN,  kernel)

    contours, _ = cv2.findContours(anomaly_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return False, 0.0

    # ── Step 4: Reject border-touching contours ──
    # A contour that touches the image edge is background bleed (clothing, surface,
    # hand edge), not a lesion. Real lesions sit interior to the skin region.
    interior_contours = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        touches_border = (x <= BORDER or y <= BORDER or
                          (x + w) >= (W - BORDER) or (y + h) >= (H - BORDER))
        if not touches_border:
            interior_contours.append(c)

    if not interior_contours:
        return False, 0.0

    largest      = max(interior_contours, key=cv2.contourArea)
    largest_area = cv2.contourArea(largest)

    # Lesion must occupy at least 0.8% and no more than 50% of the image
    min_area = total_pixels * 0.008
    max_area = total_pixels * 0.50
    if not (min_area <= largest_area <= max_area):
        return False, float(largest_area / total_pixels)

    # ── Step 5: Contrast check ──
    lesion_mask     = np.zeros_like(l_channel, dtype=np.uint8)
    cv2.drawContours(lesion_mask, [largest], -1, 255, -1)
    lesion_pixels   = l_channel[lesion_mask > 0].astype(np.float32)
    non_lesion_skin = l_channel[(skin_mask > 0) & (lesion_mask == 0)].astype(np.float32)

    if len(lesion_pixels) == 0 or len(non_lesion_skin) == 0:
        return False, 0.0

    contrast = abs(np.mean(lesion_pixels) - np.mean(non_lesion_skin))
    if contrast < 12:
        return False, float(contrast)

    return True, float(largest_area / total_pixels)


# ─── Preprocessing ────────────────────────────────────────────────────────────

def preprocess_image(image_bytes):
    img = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    img = img.resize((224, 224))
    arr = np.array(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)


# ─── Grad-CAM ─────────────────────────────────────────────────────────────────

def generate_gradcam(image_bytes, predicted_class_index):
    img_array = preprocess_image(image_bytes)

    with tf.GradientTape() as tape:
        conv_outputs, effnet_out = gradcam_model(img_array, training=False)
        x = pooling_layer(effnet_out)
        x = dropout_layer(x, training=False)
        predictions = dense_layer(x)
        loss = predictions[:, predicted_class_index]

    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
    heatmap = heatmap.numpy()

    heatmap_resized = cv2.resize(heatmap, (224, 224))
    heatmap_uint8   = np.uint8(255 * heatmap_resized)
    heatmap_colored = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)

    original_img = np.array(Image.open(io.BytesIO(image_bytes)).convert('RGB').resize((224, 224)))
    original_bgr = cv2.cvtColor(original_img, cv2.COLOR_RGB2BGR)
    superimposed  = cv2.addWeighted(original_bgr, 0.6, heatmap_colored, 0.4, 0)

    _, buffer = cv2.imencode('.jpg', superimposed)
    encoded = base64.b64encode(buffer).decode('utf-8')
    return encoded


# ─── Routes ───────────────────────────────────────────────────────────────────

@app.get("/")
def root():
    return {"status": "DermaScan AI backend running"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    contents = await file.read()

    # ── Stage 1: Image quality check ──
    quality_passed, quality_reason = check_image_quality(contents)
    if not quality_passed:
        return {
            "status": "quality_fail",
            "message": quality_reason
        }

    # ── Stage 2: Lesion detection gate ──
    lesion_found, lesion_score = detect_lesion(contents)
    if not lesion_found:
        return {
            "status": "normal",
            "message": "No significant skin anomaly detected in this image.",
            "detail": "The screening tool did not find a localized lesion or area of abnormal pigmentation. If you are concerned about a specific area, try uploading a closer, more focused photo of that region.",
            "disclaimer": "This is not a medical diagnosis. Always consult a qualified dermatologist if you have any concerns."
        }

    # ── Stage 3: TFLite classification ──
    img_array = preprocess_image(contents)
    interpreter.set_tensor(input_details[0]['index'], img_array)
    interpreter.invoke()
    predictions = interpreter.get_tensor(output_details[0]['index'])
    confidence  = float(np.max(predictions))
    predicted_class = CLASSES[np.argmax(predictions)]

    if confidence < 0.55:
        top2_indices = np.argsort(predictions[0])[-2:][::-1]
        top2 = [
            {
                "condition": CLASS_INFO[CLASSES[i]]['name'],
                "confidence": round(float(predictions[0][i]) * 100, 1)
            }
            for i in top2_indices
        ]
        return {
            "status": "inconclusive",
            "message": "We could not assess this image with sufficient confidence. Please consult a doctor.",
            "confidence": round(confidence * 100, 1),
            "top2": top2
        }

    info = CLASS_INFO[predicted_class]

    return {
        "status": "success",
        "condition": info['name'],
        "condition_code": predicted_class,
        "risk": info['risk'],
        "risk_color": RISK_COLORS[info['risk']],
        "description": info['description'],
        "action": info['action'],
        "confidence": round(confidence * 100, 1),
        "disclaimer": "This is not a medical diagnosis. Always consult a qualified dermatologist."
    }


@app.post("/gradcam")
async def gradcam(file: UploadFile = File(...)):
    contents = await file.read()

    quality_passed, quality_reason = check_image_quality(contents)
    if not quality_passed:
        return {
            "status": "quality_fail",
            "message": quality_reason
        }

    img_array = preprocess_image(contents)
    interpreter.set_tensor(input_details[0]['index'], img_array)
    interpreter.invoke()
    predictions = interpreter.get_tensor(output_details[0]['index'])
    predicted_class_index = int(np.argmax(predictions))

    heatmap_base64 = generate_gradcam(contents, predicted_class_index)

    return {
        "status": "success",
        "heatmap": heatmap_base64
    }


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
