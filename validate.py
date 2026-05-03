import joblib
import pandas as pd
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_diabetes
import sys
import os
import mlflow

THRESHOLD = 5000.0

print("--- Debug: Cargando dataset load_diabetes ---")
X, y = load_diabetes(return_X_y=True, as_frame=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"--- Debug: Dimensiones de X_test: {X_test.shape} ---")

model_filename = "model.pkl"
model_path = os.path.abspath(os.path.join(os.getcwd(), model_filename))
print(f"--- Debug: Intentando cargar modelo desde: {model_path} ---")

try:
    model = joblib.load(model_path)
except FileNotFoundError:
    print(f"--- ERROR: No se encontró el archivo del modelo en '{model_path}'. ---")
    sys.exit(1)

print("--- Debug: Realizando predicciones ---")
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
print(f"🔍 MSE del modelo: {mse:.4f} (umbral: {THRESHOLD})")

if mse <= THRESHOLD:
    print("✅ El modelo cumple los criterios de calidad.")
    
    try:
        with open("run_id.txt", "r") as f:
            run_id = f.read().strip()
        
        mlflow.set_tracking_uri("file://" + os.path.abspath("mlruns"))
        
        model_uri = f"runs:/{run_id}/model"
        reg = mlflow.register_model(model_uri, "diabetes-regressor")
        print(f"📦 Modelo registrado en MLflow Registry como versión: {reg.version}")
        
        client = mlflow.tracking.MlflowClient()
        client.transition_model_version_stage(
            name="diabetes-regressor",
            version=reg.version,
            stage="Production"
        )
        print(f"🚀 Modelo versión {reg.version} promovido a 'Production'")
        
    except Exception as e:
        print(f"--- WARNING: Error registrando modelo en MLflow: {e} ---")
    
    sys.exit(0)
else:
    print("❌ El modelo no cumple el umbral. Deteniendo pipeline.")
    sys.exit(1)