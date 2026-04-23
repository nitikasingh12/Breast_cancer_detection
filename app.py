import pickle
import numpy as np
from flask import Flask, request, jsonify, render_template, redirect, url_for, flash
from sklearn.datasets import load_breast_cancer

from database import (
    init_db, log_prediction,
    get_all_predictions, get_prediction_by_id,
    get_stats, delete_prediction,
)

app = Flask(__name__)
app.secret_key = "change-me-in-production"

# ── Load model & scaler ─────────────────────────────────────────────────────
with open("model.pkl", "rb") as f:
    model = pickle.load(f)
with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

cancer_data   = load_breast_cancer()
FEATURE_NAMES = list(cancer_data.feature_names)
TARGET_NAMES  = list(cancer_data.target_names)          # ['malignant', 'benign']
EXAMPLE_ROW   = cancer_data.data[0].tolist()            # default placeholder values

init_db()

# ────────────────────────────────────────────────────────────────────────────
# Helper: run prediction from a list of 30 floats
# ────────────────────────────────────────────────────────────────────────────
def _run_prediction(values: list) -> dict:
    arr        = np.array(values, dtype=float).reshape(1, -1)
    arr_scaled = scaler.transform(arr)
    pred_index = int(model.predict(arr_scaled)[0])
    probs      = model.predict_proba(arr_scaled)[0].tolist()
    prediction = TARGET_NAMES[pred_index]
    prob_m     = round(probs[0], 4)
    prob_b     = round(probs[1], 4)
    record_id  = log_prediction(values, prediction, prob_m, prob_b)
    return {
        "id": record_id,
        "prediction": prediction,
        "prediction_index": pred_index,
        "probabilities": {"malignant": prob_m, "benign": prob_b},
    }


# ════════════════════════════════════════════════════════════════════════════
# HTML VIEWS  (Jinja2)
# ════════════════════════════════════════════════════════════════════════════

@app.route("/", methods=["GET"])
def home():
    stats       = get_stats()
    predictions = get_all_predictions(limit=10)
    return render_template("index.html", stats=stats, predictions=predictions)


@app.route("/predict", methods=["GET", "POST"])
def predict_form():
    result    = None
    submitted = {}

    if request.method == "POST":
        submitted = request.form.to_dict()
        try:
            values = [float(submitted[name]) for name in FEATURE_NAMES]
            result = _run_prediction(values)
        except (KeyError, ValueError) as e:
            flash(f"Invalid input: {e}", "error")

    return render_template(
        "predict.html",
        feature_names=FEATURE_NAMES,
        defaults=[round(v, 4) for v in EXAMPLE_ROW],
        submitted=submitted,
        result=result,
    )


@app.route("/predictions", methods=["GET"])
def list_predictions():
    limit  = int(request.args.get("limit",  20))
    offset = int(request.args.get("offset",  0))
    rows   = get_all_predictions(limit=limit, offset=offset)
    return render_template("predictions.html",
                           predictions=rows, limit=limit, offset=offset)


@app.route("/predictions/stats", methods=["GET"])
def prediction_stats():
    return render_template("stats.html", stats=get_stats())


@app.route("/predictions/<int:prediction_id>", methods=["GET"])
def prediction_detail(prediction_id):
    record = get_prediction_by_id(prediction_id)
    if record is None:
        flash(f"Prediction #{prediction_id} not found.", "error")
        return redirect(url_for("list_predictions"))
    features = list(zip(FEATURE_NAMES, record["features"]))
    return render_template("prediction_detail.html", record=record, features=features)


@app.route("/predictions/<int:prediction_id>/delete", methods=["POST"])
def delete_one_html(prediction_id):
    if delete_prediction(prediction_id):
        flash(f"Prediction #{prediction_id} deleted.", "success")
    else:
        flash(f"Prediction #{prediction_id} not found.", "error")
    return redirect(url_for("list_predictions"))


@app.route("/features", methods=["GET"])
def features():
    return render_template("features.html",
                           features=list(zip(FEATURE_NAMES, EXAMPLE_ROW)))


# ════════════════════════════════════════════════════════════════════════════
# JSON API  (for programmatic access / Postman)
# ════════════════════════════════════════════════════════════════════════════

@app.route("/api/predict", methods=["POST"])
def api_predict():
    try:
        body = request.get_json(force=True)
        if "features" not in body:
            return jsonify({"error": "'features' key required"}), 400
        raw = body["features"]
        if isinstance(raw, dict):
            values = [raw.get(n) for n in FEATURE_NAMES]
            if any(v is None for v in values):
                missing = [FEATURE_NAMES[i] for i, v in enumerate(values) if v is None]
                return jsonify({"error": f"Missing features: {missing}"}), 400
        elif isinstance(raw, list):
            if len(raw) != 30:
                return jsonify({"error": f"Expected 30 features, got {len(raw)}"}), 400
            values = raw
        else:
            return jsonify({"error": "'features' must be a list or object"}), 400
        return jsonify(_run_prediction(values)), 201
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/predictions", methods=["GET"])
def api_list():
    limit  = int(request.args.get("limit",  100))
    offset = int(request.args.get("offset",   0))
    rows   = get_all_predictions(limit=limit, offset=offset)
    return jsonify({"count": len(rows), "predictions": rows})


@app.route("/api/predictions/stats", methods=["GET"])
def api_stats():
    return jsonify(get_stats())


@app.route("/api/predictions/<int:pid>", methods=["GET"])
def api_get_one(pid):
    row = get_prediction_by_id(pid)
    if row is None:
        return jsonify({"error": f"Prediction {pid} not found"}), 404
    return jsonify(row)


@app.route("/api/predictions/<int:pid>", methods=["DELETE"])
def api_delete_one(pid):
    if not delete_prediction(pid):
        return jsonify({"error": f"Prediction {pid} not found"}), 404
    return jsonify({"message": f"Prediction {pid} deleted."})


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
