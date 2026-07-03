from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import numpy as np
import os

app = Flask(__name__)
CORS(app)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

modelo = joblib.load(os.path.join(BASE_DIR, "modelo_random_forest.joblib"))
label_encoder = joblib.load(os.path.join(BASE_DIR, "label_encoder.joblib"))
features = joblib.load(os.path.join(BASE_DIR, "features.joblib"))

@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "servicio": "AutoInsight API",
        "autor": "Cristian Jorquera",
        "estado": "activo",
        "modelo": "Random Forest",
        "target": "riesgo / clasificación",
        "endpoints": {
            "GET /": "Información general de la API",
            "GET /health": "Estado de la API",
            "GET /features": "Variables requeridas por el modelo",
            "GET /classes": "Clases que puede predecir el modelo",
            "POST /predict": "Predicción desde JSON"
        }
    })

@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "modelo_cargado": modelo is not None,
        "features_cargadas": len(features)
    })

@app.route("/features", methods=["GET"])
def get_features():
    return jsonify({
        "features": features,
        "total_features": len(features)
    })

@app.route("/classes", methods=["GET"])
def get_classes():
    return jsonify({
        "classes": list(label_encoder.classes_)
    })

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()

        if data is None:
            return jsonify({
                "error": "No se recibieron datos JSON"
            }), 400

        valores = []

        for feature in features:
            if feature not in data:
                return jsonify({
                    "error": f"Falta la variable requerida: {feature}",
                    "features_requeridas": features
                }), 400

            valores.append(float(data[feature]))

        X_nuevo = np.array([valores])

        prediccion_num = modelo.predict(X_nuevo)[0]
        prediccion_texto = label_encoder.inverse_transform([prediccion_num])[0]

        probabilidades = modelo.predict_proba(X_nuevo)[0]
        clases = label_encoder.classes_

        resultado_probabilidades = {
            str(clases[i]): round(float(probabilidades[i]), 4)
            for i in range(len(clases))
        }

        return jsonify({
            "prediccion": str(prediccion_texto),
            "probabilidades": resultado_probabilidades,
            "entrada_recibida": data
        })

    except ValueError as e:
        return jsonify({
            "error": "Los valores enviados deben ser numéricos.",
            "detalle": str(e)
        }), 400

    except Exception as e:
        return jsonify({
            "error": "Error interno al realizar la predicción.",
            "detalle": str(e)
        }), 500

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port)
