# INTERFAZ_2 PadelAnalytics

Interfaz independiente para ejecutar el pipeline completo sin modificar `main.py`,
`config.py` ni los scripts existentes.

## Ejecutar

Desde la raiz del repositorio:

```powershell
pip install -r INTERFAZ_2/requirements_interfaz_2.txt
python INTERFAZ_2/app.py
```

Despues abre la URL que muestre Dash, normalmente `http://127.0.0.1:8050`.

## Modos de uso

- `Procesar video completo`: ejecuta trackers, preparacion de datos e inferencia.
- `Usar video ya procesado y JSONs`: pide `processed.mp4`, `players_keypoints.json`
  y `ball.json`; se salta los trackers y solo ejecuta preparacion e inferencia.
- `Ver resultados ya inferidos`: pide `processed.mp4` y `predicciones_golpes.csv`;
  no procesa ni infiere, solo abre la visualizacion interactiva.

Los botones `Buscar...` abren el explorador de archivos local para rellenar rutas.

## Salidas

Cada procesamiento crea una carpeta en `INTERFAZ_2/outputs/<job_id>/` con:

- `processed.mp4`
- `players_keypoints.json`
- `ball.json`
- `windows_prepared.csv`
- `predicciones_ventanas.csv`
- `predicciones_golpes.csv`

El CSV principal de golpes es `predicciones_golpes.csv`.
