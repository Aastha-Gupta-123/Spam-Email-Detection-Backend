"""
Spam Email Detection API
========================
Flask REST API with MongoDB, JWT authentication, and ML-based spam detection.

Routes:
  POST /register         - Create new user account
  POST /login            - Login and receive JWT token
  GET  /health           - Health check
  GET  /                 - API info
  POST /predict          - Predict spam (requires JWT)
  GET  /history          - Get user's prediction history (requires JWT)
  GET  /dashboard/stats  - Get user's stats (requires JWT)
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle
import logging
import bcrypt
import jwt
import os
from datetime import datetime, timedelta
from functools import wraps
from pymongo import MongoClient
from pymongo.errors import ConnectionFailure
from bson import ObjectId

# ==================== APP SETUP ====================
app = Flask(__name__)

# Full CORS config — allows preflight OPTIONS from any origin
CORS(app,
     origins="*",
     methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
     allow_headers=["Content-Type", "Authorization"],
     supports_credentials=False)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# Secret key for JWT
JWT_SECRET = os.environ.get("JWT_SECRET", "spamdetector_super_secret_key_2024")
JWT_EXPIRY_HOURS = 24

# ==================== MONGODB CONNECTION ====================
mongo_client = None
db = None
users_col = None
predictions_col = None

try:
    mongo_client = MongoClient("mongodb://localhost:27017/", serverSelectionTimeoutMS=3000)
    mongo_client.admin.command("ping")
    db = mongo_client["spam_detection_db"]
    users_col = db["users"]
    predictions_col = db["predictions"]
    # Create unique index on email
    users_col.create_index("email", unique=True)
    logger.info("✓ Connected to MongoDB successfully")
except ConnectionFailure as e:
    logger.error(f"✗ MongoDB connection failed: {e}")
except Exception as e:
    logger.error(f"✗ MongoDB error: {e}")

# ==================== ML MODEL LOADING ====================
model = None
vectorizer = None
MODEL_READY = False

try:
    with open("model.pkl", "rb") as f:
        bundle = pickle.load(f)
    if isinstance(bundle, dict) and "model" in bundle and "vectorizer" in bundle:
        model = bundle["model"]
        vectorizer = bundle["vectorizer"]
        MODEL_READY = True
        logger.info("✓ ML Model loaded successfully")
    else:
        # Try loading model and vectorizer separately
        model = bundle
        with open("vectorizer.pkl", "rb") as f:
            vectorizer = pickle.load(f)
        MODEL_READY = True
        logger.info("✓ ML Model + Vectorizer loaded separately")
except Exception as e:
    logger.error(f"✗ Error loading model: {e}")
    MODEL_READY = False

# ==================== JWT HELPER ====================
def generate_token(user_id, email, name):
    payload = {
        "user_id": str(user_id),
        "email": email,
        "name": name,
        "exp": datetime.utcnow() + timedelta(hours=JWT_EXPIRY_HOURS),
        "iat": datetime.utcnow(),
    }
    return jwt.encode(payload, JWT_SECRET, algorithm="HS256")

def require_auth(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        # Always allow CORS preflight through — no auth needed
        if request.method == "OPTIONS":
            return jsonify({"status": "ok"}), 200
        auth_header = request.headers.get("Authorization", "")
        if not auth_header.startswith("Bearer "):
            return jsonify({"status": "error", "error": "Missing or invalid token. Please login first."}), 401
        token = auth_header.split(" ")[1]
        try:
            payload = jwt.decode(token, JWT_SECRET, algorithms=["HS256"])
            request.user = payload
        except jwt.ExpiredSignatureError:
            return jsonify({"status": "error", "error": "Token has expired. Please login again."}), 401
        except jwt.InvalidTokenError:
            return jsonify({"status": "error", "error": "Invalid token"}), 401
        return f(*args, **kwargs)
    return decorated

# ==================== AUTH ROUTES ====================

@app.route("/register", methods=["POST"])
def register():
    """Register a new user."""
    if users_col is None:
        return jsonify({"status": "error", "error": "Database not connected"}), 503

    if not request.is_json:
        return jsonify({"status": "error", "error": "Request must be JSON"}), 400

    data = request.json
    name = (data.get("name") or "").strip()
    email = (data.get("email") or "").strip().lower()
    password = (data.get("password") or "").strip()

    if not name or not email or not password:
        return jsonify({"status": "error", "error": "Name, email, and password are required"}), 400

    if len(password) < 6:
        return jsonify({"status": "error", "error": "Password must be at least 6 characters"}), 400

    if "@" not in email or "." not in email:
        return jsonify({"status": "error", "error": "Invalid email address"}), 400

    try:
        hashed_pw = bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt())
        user_doc = {
            "name": name,
            "email": email,
            "password": hashed_pw,
            "created_at": datetime.utcnow(),
        }
        result = users_col.insert_one(user_doc)
        token = generate_token(result.inserted_id, email, name)
        logger.info(f"New user registered: {email}")
        return jsonify({
            "status": "success",
            "message": "Account created successfully",
            "token": token,
            "user": {"id": str(result.inserted_id), "name": name, "email": email},
        }), 201
    except Exception as e:
        if "duplicate key" in str(e).lower() or "E11000" in str(e):
            return jsonify({"status": "error", "error": "Email already registered"}), 409
        logger.error(f"Register error: {e}")
        return jsonify({"status": "error", "error": "Registration failed. Please try again."}), 500


@app.route("/login", methods=["POST"])
def login():
    """Login and receive JWT token."""
    if users_col is None:
        return jsonify({"status": "error", "error": "Database not connected"}), 503

    if not request.is_json:
        return jsonify({"status": "error", "error": "Request must be JSON"}), 400

    data = request.json
    email = (data.get("email") or "").strip().lower()
    password = (data.get("password") or "").strip()

    if not email or not password:
        return jsonify({"status": "error", "error": "Email and password are required"}), 400

    try:
        user = users_col.find_one({"email": email})
        if not user:
            return jsonify({"status": "error", "error": "Invalid email or password"}), 401

        if not bcrypt.checkpw(password.encode("utf-8"), user["password"]):
            return jsonify({"status": "error", "error": "Invalid email or password"}), 401

        token = generate_token(user["_id"], email, user["name"])
        logger.info(f"User logged in: {email}")
        return jsonify({
            "status": "success",
            "message": "Login successful",
            "token": token,
            "user": {"id": str(user["_id"]), "name": user["name"], "email": email},
        }), 200
    except Exception as e:
        logger.error(f"Login error: {e}")
        return jsonify({"status": "error", "error": "Login failed. Please try again."}), 500


# ==================== HEALTH & HOME ====================

@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "service": "Spam Detection API",
        "status": "running",
        "version": "2.0.0",
        "model_status": "ready" if MODEL_READY else "not loaded",
        "database": "connected" if db is not None else "disconnected",
        "timestamp": datetime.utcnow().isoformat(),
    }), 200


@app.route("/health", methods=["GET"])
def health():
    db_ok = False
    if mongo_client:
        try:
            mongo_client.admin.command("ping")
            db_ok = True
        except Exception:
            db_ok = False
    return jsonify({
        "status": "healthy",
        "api_running": True,
        "model_loaded": MODEL_READY,
        "database_connected": db_ok,
        "service": "Spam Detection API v2",
        "timestamp": datetime.utcnow().isoformat(),
    }), 200


# ==================== PREDICTION ROUTE ====================

@app.route("/predict", methods=["POST", "OPTIONS"])
@require_auth
def predict():
    """Predict spam and save result to MongoDB."""
    if request.method == "OPTIONS":
        return jsonify({"status": "ok"}), 200

    if not MODEL_READY:
        return jsonify({"status": "error", "error": "ML Model not loaded"}), 503

    if not request.is_json:
        return jsonify({"status": "error", "error": "Request must be JSON"}), 400

    data = request.json
    # Accept both 'message' and 'email_text' keys
    message = (data.get("message") or data.get("email_text") or "").strip()

    if not message:
        return jsonify({"status": "error", "error": "Message cannot be empty"}), 400

    if len(message) > 5000:
        return jsonify({"status": "error", "error": "Message too long (max 5000 chars)"}), 400

    try:
        vec = vectorizer.transform([message])
        prediction_raw = model.predict(vec)[0]
        result = "Spam" if str(prediction_raw).lower() == "spam" else "Not Spam"

        try:
            probs = model.predict_proba(vec)[0]
            confidence = round(float(max(probs)) * 100, 2)
        except AttributeError:
            confidence = 100.0

        # Save to MongoDB
        pred_doc = {
            "user_id": request.user["user_id"],
            "user_email": request.user["email"],
            "message": message,
            "result": result,
            "confidence": confidence,
            "is_spam": result == "Spam",
            "created_at": datetime.utcnow(),
        }
        if predictions_col is not None:
            predictions_col.insert_one(pred_doc)

        logger.info(f"Prediction: {result} ({confidence}%) for user {request.user['email']}")
        return jsonify({
            "status": "success",
            "result": result,
            "confidence": confidence,
            "message_length": len(message),
            "timestamp": datetime.utcnow().isoformat(),
        }), 200

    except Exception as e:
        logger.error(f"Prediction error: {e}")
        return jsonify({"status": "error", "error": "Prediction failed. Please try again."}), 500


# ==================== HISTORY ROUTE ====================

@app.route("/history", methods=["GET"])
@require_auth
def history():
    """Get the current user's prediction history from MongoDB."""
    if predictions_col is None:
        return jsonify({"status": "error", "error": "Database not connected"}), 503

    try:
        user_id = request.user["user_id"]
        cursor = predictions_col.find(
            {"user_id": user_id},
            sort=[("created_at", -1)],
            limit=100,
        )
        predictions = []
        for doc in cursor:
            predictions.append({
                "id": str(doc["_id"]),
                "message": doc.get("message", ""),
                "result": doc.get("result", ""),
                "confidence": doc.get("confidence", 0),
                "is_spam": doc.get("is_spam", False),
                "created_at": doc.get("created_at", datetime.utcnow()).isoformat(),
            })
        return jsonify({"status": "success", "predictions": predictions}), 200
    except Exception as e:
        logger.error(f"History error: {e}")
        return jsonify({"status": "error", "error": "Failed to load history"}), 500


# ==================== DASHBOARD STATS ROUTE ====================

@app.route("/dashboard/stats", methods=["GET"])
@require_auth
def dashboard_stats():
    """Return spam/safe/total counts for the current user."""
    if predictions_col is None:
        return jsonify({"status": "error", "error": "Database not connected"}), 503

    try:
        user_id = request.user["user_id"]
        total = predictions_col.count_documents({"user_id": user_id})
        spam_count = predictions_col.count_documents({"user_id": user_id, "is_spam": True})
        safe_count = total - spam_count
        # Recent 5
        recent_cursor = predictions_col.find(
            {"user_id": user_id},
            sort=[("created_at", -1)],
            limit=5,
        )
        recent = []
        for doc in recent_cursor:
            recent.append({
                "message": doc.get("message", "")[:60],
                "result": doc.get("result", ""),
                "is_spam": doc.get("is_spam", False),
                "created_at": doc.get("created_at", datetime.utcnow()).isoformat(),
            })
        return jsonify({
            "status": "success",
            "stats": {
                "total": total,
                "spam": spam_count,
                "safe": safe_count,
                "spam_rate": round((spam_count / total * 100) if total > 0 else 0, 1),
            },
            "recent": recent,
        }), 200
    except Exception as e:
        logger.error(f"Stats error: {e}")
        return jsonify({"status": "error", "error": "Failed to load stats"}), 500


# ==================== ERROR HANDLERS ====================

@app.errorhandler(404)
def not_found(error):
    return jsonify({"status": "error", "error": "Endpoint not found"}), 404

@app.errorhandler(405)
def method_not_allowed(error):
    return jsonify({"status": "error", "error": "Method not allowed"}), 405

@app.errorhandler(500)
def internal_error(error):
    return jsonify({"status": "error", "error": "Internal server error"}), 500


# ==================== MAIN ====================

if __name__ == "__main__":
    logger.info("=" * 60)
    logger.info("🚀 Spam Detection API v2.0 starting...")
    logger.info("📍 Server:    http://127.0.0.1:5001  (port 5000 is macOS AirPlay)")
    logger.info("🗄️  Database:  MongoDB (spam_detection_db)")
    logger.info("🔐 Auth:      JWT")
    logger.info(f"🤖 Model:     {'Ready' if MODEL_READY else 'NOT LOADED'}")
    logger.info("=" * 60)
    app.run(debug=True, host="127.0.0.1", port=5001, use_reloader=False)
