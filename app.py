from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import joblib
import numpy as np
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import accuracy_score, f1_score

app = Flask(__name__)
CORS(app)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "modelo_random_forest.joblib")
ENCODER_PATH = os.path.join(BASE_DIR, "label_encoder.joblib")
FEATURES_PATH = os.path.join(BASE_DIR, "features.joblib")

modelo = joblib.load(MODEL_PATH)
label_encoder = joblib.load(ENCODER_PATH)
features = joblib.load(FEATURES_PATH)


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
            "POST /predict": "Predicción desde JSON",
            "POST /retrain": "Reentrenamiento del modelo desde datos nuevos"
        }
    })


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "modelo_cargado": modelo is not None,
        "features_cargadas": len(features),
        "endpoint_retrain": True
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


@app.route("/retrain", methods=["POST"])
def retrain():
    """
    Endpoint de reentrenamiento.

    Formato esperado:
    {
      "data": [
        {
          "length": 120,
          "bearing": 80,
          "speed_kph": 45,
          "travel_time": 6,
          "segmento_corto": 1,
          "segmento_largo": 0,
          "vel_alta": 0,
          "vel_baja": 0,
          "orient_ns": 0,
          "orient_eo": 1,
          "orient_diag": 0,
          "riesgo": "Medio"
        }
      ]
    }

    También acepta el nombre de target como:
    - riesgo
    - target
    - clase
    - clasificacion
    - label
    """
    global modelo, label_encoder, features

    try:
        payload = request.get_json()

        if payload is None:
            return jsonify({
                "error": "No se recibieron datos JSON"
            }), 400

        registros = payload.get("data") or payload.get("registros") or payload.get("rows")

        if not isinstance(registros, list) or len(registros) == 0:
            return jsonify({
                "error": "Debe enviar una lista de registros en la clave 'data'.",
                "ejemplo": {
                    "data": [
                        {
                            "length": 120,
                            "bearing": 80,
                            "speed_kph": 45,
                            "travel_time": 6,
                            "segmento_corto": 1,
                            "segmento_largo": 0,
                            "vel_alta": 0,
                            "vel_baja": 0,
                            "orient_ns": 0,
                            "orient_eo": 1,
                            "orient_diag": 0,
                            "riesgo": "Medio"
                        }
                    ]
                }
            }), 400

        posibles_targets = ["riesgo", "target", "clase", "clasificacion", "clasificación", "label"]
        target_col = None

        for col in posibles_targets:
            if col in registros[0]:
                target_col = col
                break

        if target_col is None:
            return jsonify({
                "error": "No se encontró la variable objetivo.",
                "targets_aceptados": posibles_targets
            }), 400

        X = []
        y_texto = []

        for idx, fila in enumerate(registros, start=1):
            valores = []

            for feature in features:
                if feature not in fila:
                    return jsonify({
                        "error": f"Falta la variable requerida '{feature}' en el registro {idx}.",
                        "features_requeridas": features
                    }), 400

                valores.append(float(fila[feature]))

            if target_col not in fila:
                return jsonify({
                    "error": f"Falta la variable objetivo '{target_col}' en el registro {idx}."
                }), 400

            X.append(valores)
            y_texto.append(str(fila[target_col]))

        if len(set(y_texto)) < 2:
            return jsonify({
                "error": "Para reentrenar se necesitan al menos 2 clases distintas en los datos enviados.",
                "clases_recibidas": sorted(list(set(y_texto)))
            }), 400

        X = np.array(X)
        y_texto = np.array(y_texto)

        nuevo_encoder = LabelEncoder()
        y = nuevo_encoder.fit_transform(y_texto)

        nuevo_modelo = RandomForestClassifier(
            n_estimators=200,
            max_depth=None,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        )

        # Validación cruzada si hay suficientes datos por clase.
        metricas_cv = None
        conteos_clase = np.bincount(y)
        min_clase = int(conteos_clase.min())

        if len(y) >= 5 and min_clase >= 2:
            n_splits = min(5, min_clase)
            cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
            scores_f1 = cross_val_score(nuevo_modelo, X, y, cv=cv, scoring="f1_weighted")
            scores_acc = cross_val_score(nuevo_modelo, X, y, cv=cv, scoring="accuracy")

            metricas_cv = {
                "cv_folds": n_splits,
                "f1_weighted_promedio": round(float(scores_f1.mean()), 4),
                "f1_weighted_std": round(float(scores_f1.std()), 4),
                "accuracy_promedio": round(float(scores_acc.mean()), 4),
                "accuracy_std": round(float(scores_acc.std()), 4)
            }

        nuevo_modelo.fit(X, y)

        pred_train = nuevo_modelo.predict(X)
        metricas_train = {
            "accuracy_train": round(float(accuracy_score(y, pred_train)), 4),
            "f1_weighted_train": round(float(f1_score(y, pred_train, average="weighted")), 4)
        }

        # Actualiza archivos exportados dentro del entorno de ejecución.
        joblib.dump(nuevo_modelo, MODEL_PATH)
        joblib.dump(nuevo_encoder, ENCODER_PATH)
        joblib.dump(features, FEATURES_PATH)

        modelo = nuevo_modelo
        label_encoder = nuevo_encoder

        return jsonify({
            "status": "ok",
            "mensaje": "Modelo reentrenado y archivos joblib actualizados correctamente.",
            "modelo": "RandomForestClassifier",
            "mejor_configuracion_reutilizada": {
                "n_estimators": 200,
                "max_depth": None,
                "class_weight": "balanced",
                "random_state": 42,
                "n_jobs": -1
            },
            "total_registros": len(registros),
            "features_usadas": features,
            "target_detectado": target_col,
            "classes": list(nuevo_encoder.classes_),
            "metricas_train": metricas_train,
            "metricas_validacion_cruzada": metricas_cv
        })

    except ValueError as e:
        return jsonify({
            "error": "Los valores de entrada deben ser numéricos en las variables predictoras.",
            "detalle": str(e)
        }), 400

    except Exception as e:
        return jsonify({
            "error": "Error interno al reentrenar el modelo.",
            "detalle": str(e)
        }), 500


@app.route("/visualizacion/")
def visualizacion():
    return send_from_directory(
        os.path.join(BASE_DIR, "visualizacion"),
        "index.html"
    )

@app.route("/visualizacion/<path:filename>")
def visualizacion_static(filename):
    return send_from_directory(
        os.path.join(BASE_DIR, "visualizacion"),
        filename
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port)
