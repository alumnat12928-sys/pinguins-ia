import os
import pickle
import numpy as np
import pandas as pd
from flask import Flask, jsonify, request

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")

MODEL_NAMES = ["logreg", "svm", "dt", "knn"]
ARTEFACTES = {}

for name in MODEL_NAMES:
    ruta = os.path.join(MODELS_DIR, f"model_{name}.pck")
    with open(ruta, "rb") as f:
        ARTEFACTES[name] = pickle.load(f)


def predir_amb_model(model_name, dades_pingui):
    art = ARTEFACTES[model_name]
    model = art["model"]
    dv = art["dv"]
    scaler = art["scaler"]
    cat_cols = art["cat_cols"]
    num_cols = art["num_cols"]
    num_a_clase = art["num_a_clase"]

    df_entrada = pd.DataFrame([dades_pingui])

    X_cat = dv.transform(df_entrada[cat_cols].to_dict(orient="records"))
    X_num = scaler.transform(df_entrada[num_cols])
    X = np.hstack([X_cat, X_num])

    pred_num = int(model.predict(X)[0])
    especie = num_a_clase[pred_num]

    resposta = {
        "model": model_name,
        "especie_predita": especie,
        "classe_numerica": pred_num,
    }

    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X)[0]
        resposta["probabilitats"] = {
            num_a_clase[i]: round(float(p), 4) for i, p in enumerate(probs)
        }

    return resposta


@app.route("/predict/<model_name>", methods=["POST"])
def predict(model_name):
    if model_name not in ARTEFACTES:
        return jsonify({"error": f"Model '{model_name}' no disponible"}), 404

    dades = request.get_json()
    if not dades:
        return jsonify({"error": "Cal enviar un JSON amb les dades del pingüí"}), 400

    try:
        resultat = predir_amb_model(model_name, dades)
        return jsonify(resultat), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 400


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)