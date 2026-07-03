# AutoInsight API - Deploy en Render

## Comandos para Render

Build Command:

```bash
pip install -r requirements.txt
```

Start Command:

```bash
gunicorn app:app
```

## Endpoints

- GET `/`
- GET `/health`
- GET `/features`
- GET `/classes`
- POST `/predict`

## JSON de prueba para `/predict`

```json
{
  "length": 120.5,
  "bearing": 45,
  "speed_kph": 35,
  "travel_time": 12,
  "segmento_corto": 0,
  "segmento_largo": 1,
  "vel_alta": 0,
  "vel_baja": 0,
  "orient_ns": 0,
  "orient_eo": 1,
  "orient_diag": 0
}
```
