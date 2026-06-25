"""
Interfaz minima para PadelAnalytics.

Ejecuta el flujo completo:
1. Procesamiento del video con los trackers existentes del repositorio.
2. Preparacion de datos con ProcesameintoDatosScript.preparar_datos_inferencia.
3. Inferencia jerarquica: detector de golpe -> maximos locales -> clasificador de tipo.
4. Visualizacion interactiva del video procesado con buscador, tabla y flechas.

Este archivo esta pensado para ser leido de arriba a abajo. No modifica main.py,
config.py ni ningun archivo existente: todo lo generado se guarda en INTERFAZ_2/outputs.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from urllib.parse import quote

import cv2
import joblib
import numpy as np
import pandas as pd
import supervision as sv
from dash import Dash, Input, Output, State, callback_context, dash_table, dcc, html, no_update
from flask import request, send_file, send_from_directory


INTERFACE_DIR = Path(__file__).resolve().parent
REPO_ROOT = INTERFACE_DIR.parent

sys.path.append(str(REPO_ROOT)) # para facilitar ejecución en terminal y de distintos comandos

OUTPUTS_ROOT = INTERFACE_DIR / "outputs"
OUTPUTS_ROOT.mkdir(parents=True, exist_ok=True)

import config as default_config 
from Procesameinto_Datos_Script import preparar_datos_inferencia  
from trackers import (
    BallTracker,
    Keypoint,
    Keypoints,
    KeypointsTracker,
    PlayerKeypointsTracker,
    PlayerTracker,
    TrackingRunner,
)

# Parametros de inferencia
WINDOW_FRAMES = 20
STEP_FRAMES = 4
DETECTION_THRESHOLD = 0.80
RANGO_BUSQUEDA_MAXIMO_LOCAL = 8
WHO_PRIORITY = ("TR", "TL", "BR", "BL")  # TR gana a TL Y top gana a bottom en caso de que empate la confianza
                                         # lo hacemos de esta manera ya que al estar los jugadores de bottom más cerca
                                         # de la cámara, están más grandes en pantalla y tenemos más detalles de ellos
                                         # entonces si top y bottom tienen la misma confianza y top cuesta más de detectar,
                                         # me quedo con top.

MODEL_PATHS = {
    "detector": [
        REPO_ROOT / "modelo_detector_fase1_FINAL.joblib",
    ],
    "classifier": [
        REPO_ROOT / "modelo_clasificador_fase2_FINAL.joblib",
    ],
    "label_encoder": [
        REPO_ROOT / "label_encoder_FINAL.joblib",
    ],
    "detector_columns": [
        REPO_ROOT / "columnas_detector_FINAL.joblib",
    ],
    "classifier_columns": [
        REPO_ROOT / "columnas_clasificador_FINAL.joblib",
    ],
}

DEFAULT_KEYPOINTS_CANDIDATES = [
    REPO_ROOT / default_config.FIXED_COURT_KEYPOINTS_SAVE_PATH, # lo sacamos de default_config, si no hacemos lo otro
    REPO_ROOT / "cache" / "fixed_keypoints_detection.json",
    REPO_ROOT / "cache_femenina" / "fixed_keypoints_detection.json",
    REPO_ROOT / "cache_femenina" / "fixed_keypoints_detection_2videocorto.json",
]

METADATA_COLUMNS = {
    "window_id",
    "frame_idx_in_window",
    "frame",
    "Frame_golpe",
    "Type",
    "Es_Golpe",
    "origen",
    "Who",
    "window_start",
    "window_end",
    "window_fixed_frames",
}


def default_keypoints_path() -> str:
    """Busca un JSON valido con los 12 puntos fijos de pista, si no excepción"""
    for path in DEFAULT_KEYPOINTS_CANDIDATES:
        try:
            with path.open("r", encoding="utf-8") as fh:
                points = json.load(fh)
            if len(points) == 12:
                return str(path)
        except Exception:
            pass
    return ""


def first_existing(paths: list[Path], label: str, required: bool = True):
    """Carga el primero que exista, si falta, da error"""
    for path in paths:
        if path.exists():
            return joblib.load(path)
    if required:
        readable_paths = "\n".join(f"- {path}" for path in paths)
        raise FileNotFoundError(f"No se encontro {label}. Rutas probadas:\n{readable_paths}")
    return None


def choose_local_file(title: str, filetypes: list[tuple[str, str]]) -> str:
    """Abre el explorador de archivos local y devuelve la ruta elegida"""
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    path = filedialog.askopenfilename(title=title, filetypes=filetypes)
    root.destroy()
    return path or ""


# A continuación hacemos un poco la lógica de main.py del repo de partida

def safe_job_id(video_path: Path) -> str:
    """Crea un nombre de carpeta unico y legible para cada procesamiento a partir del tiempo y fecha"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    clean_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", video_path.stem).strip("_")
    return f"{timestamp}_{clean_name or 'video'}"


def load_fixed_keypoints(path: str) -> list[list[float]]:
    """Lee los 12 puntos de pista si los tengo almacenados"""
    keypoints_path = Path(path).expanduser().resolve()
    if not keypoints_path.exists():
        raise FileNotFoundError(f"No existe el JSON de keypoints fijos: {keypoints_path}")

    with keypoints_path.open("r", encoding="utf-8") as fh:
        points = json.load(fh)

    if (
        not isinstance(points, list)
        or len(points) != 12
        or not all(isinstance(point, (list, tuple)) and len(point) == 2 for point in points)
    ):
        raise ValueError("El JSON de keypoints fijos debe contener exactamente 12 puntos [x, y].")

    return [[float(x), float(y)] for x, y in points]

def select_keypoints_manually(video_path: Path) -> list[list[float]]:
    """Abre el primer frame para seleccionar manualmente los 12 keypoints de pista, si no los tengo almacenados (mismo código que repo de joao)"""
    selected_keypoints = []
    first_frame_generator = sv.get_video_frames_generator(
        str(video_path),
        start=0,
        stride=1,
        end=1,
    )
    img = next(first_frame_generator)
    def click_event(event, x, y, flags, params):
        if event == cv2.EVENT_LBUTTONDOWN:
            selected_keypoints.append([float(x), float(y)])
            
            font = cv2.FONT_HERSHEY_SIMPLEX
            cv2.putText(
                img, f"{x},{y}",
                (x, y), font,
                1, (255, 0, 0),2,)
            cv2.imshow("frame", img)
        scale = 0.5
        resized = cv2.resize(img, None, fx=scale, fy=scale)
        cv2.imshow("frame", img)
    cv2.imshow("frame", img)
    cv2.setMouseCallback("frame", click_event)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    if len(selected_keypoints) != 12:
        raise ValueError(f"Se esperaban 12 keypoints de pista y seleccionaste {len(selected_keypoints)}.")
    return selected_keypoints

def build_polygon_zone(keypoints_array: np.ndarray, video_info: sv.VideoInfo) -> sv.PolygonZone:
    """Construye la zona de pista que usa el tracker de jugadores"""
    polygon = np.concatenate(
        (
            np.expand_dims(keypoints_array[0], axis=0),
            np.expand_dims(keypoints_array[1], axis=0),
            np.expand_dims(keypoints_array[-1], axis=0),
            np.expand_dims(keypoints_array[-2], axis=0),
        ),
        axis=0,
    )

    # algunas versiones de supervision piden frame_resolution_wh y otras no
    try:
        return sv.PolygonZone(polygon)
    except TypeError:
        return sv.PolygonZone(polygon, frame_resolution_wh=video_info.resolution_wh)


def run_video_processing(video_path: str, keypoints_path: str, max_frames: int | None = None) -> dict:
    """
    Ejecuta los trackers ya existentes y guarda los tres resultados importantes:
    video procesado, JSON de pelota y el JSON de keypoints de jugadores
    """
    input_video = Path(video_path).expanduser().resolve()
    if not input_video.exists():
        raise FileNotFoundError(f"No existe el video de entrada: {input_video}")

    output_dir = OUTPUTS_ROOT / safe_job_id(input_video)
    output_dir.mkdir(parents=True, exist_ok=True)

    processed_video = output_dir / "processed.mp4"
    players_keypoints_json = output_dir / "players_keypoints.json"
    players_json = output_dir / "players.json"
    ball_json = output_dir / "ball.json"
    court_keypoints_json = output_dir / "court_keypoints.json"
    analytics_csv = output_dir / "analytics.csv"

    if keypoints_path and Path(keypoints_path).expanduser().exists():
        selected_keypoints = load_fixed_keypoints(keypoints_path)
    else:
        selected_keypoints = select_keypoints_manually(input_video)
    
    with (output_dir / "fixed_court_keypoints.json").open("w", encoding="utf-8") as fh:
        json.dump(selected_keypoints, fh)

    video_info = sv.VideoInfo.from_video_path(video_path=str(input_video))
    fixed_keypoints_detection = Keypoints(
        [Keypoint(id=i, xy=tuple(point)) for i, point in enumerate(selected_keypoints)]
    )
    polygon_zone = build_polygon_zone(np.array(selected_keypoints), video_info)

    # mismos trackers que main.py
    players_tracker = PlayerTracker(
        default_config.PLAYERS_TRACKER_MODEL,
        polygon_zone,
        batch_size=default_config.PLAYERS_TRACKER_BATCH_SIZE,
        annotator=default_config.PLAYERS_TRACKER_ANNOTATOR,
        show_confidence=True,
        load_path=None,
        save_path=str(players_json),
    )

    player_keypoints_tracker = PlayerKeypointsTracker(
        default_config.PLAYERS_KEYPOINTS_TRACKER_MODEL,
        train_image_size=default_config.PLAYERS_KEYPOINTS_TRACKER_TRAIN_IMAGE_SIZE,
        batch_size=default_config.PLAYERS_KEYPOINTS_TRACKER_BATCH_SIZE,
        load_path=None,
        save_path=str(players_keypoints_json),
    )

    ball_tracker = BallTracker(
        default_config.BALL_TRACKER_MODEL,
        default_config.BALL_TRACKER_INPAINT_MODEL,
        batch_size=default_config.BALL_TRACKER_BATCH_SIZE,
        median_max_sample_num=default_config.BALL_TRACKER_MEDIAN_MAX_SAMPLE_NUM,
        median=None,
        load_path=None,
        save_path=str(ball_json),
    )

    keypoints_tracker = KeypointsTracker(
        model_path=default_config.KEYPOINTS_TRACKER_MODEL,
        batch_size=default_config.KEYPOINTS_TRACKER_BATCH_SIZE,
        model_type=default_config.KEYPOINTS_TRACKER_MODEL_TYPE,
        fixed_keypoints_detection=fixed_keypoints_detection,
        load_path=None,
        save_path=str(court_keypoints_json),
    )

    runner = TrackingRunner(
        trackers=[player_keypoints_tracker, players_tracker, ball_tracker, keypoints_tracker],
        video_path=str(input_video),
        inference_path=str(processed_video),
        start=0,
        end=max_frames,
        collect_data=True,
    )
    runner.run()

    if runner.data_analytics is not None:
        runner.data_analytics.into_dataframe(runner.video_info.fps).to_csv(analytics_csv, index=False)

    return {
        "output_dir": output_dir,
        "input_video": input_video,
        "processed_video": processed_video,
        "players_keypoints_json": players_keypoints_json,
        "players_json": players_json,
        "ball_json": ball_json,
        "court_keypoints_json": court_keypoints_json,
        "analytics_csv": analytics_csv,
        "fps": float(runner.video_info.fps),
        "total_frames": int(runner.total_frames),
    }


def use_already_processed_data(processed_video_path: str, players_keypoints_path: str, ball_path: str) -> dict:
    """
    Crea los mismos metadatos que run_video_processing, pero sin ejecutar trackers,
    para inferir rapidamente sobre JSONs y videos procesados que ya tenemos
    """
    processed_video = Path(processed_video_path).expanduser().resolve()
    players_keypoints_json = Path(players_keypoints_path).expanduser().resolve()
    ball_json = Path(ball_path).expanduser().resolve()

    for label, path in [
        ("video procesado", processed_video),
        ("JSON de keypoints de jugadores", players_keypoints_json),
        ("JSON de pelota", ball_json),
    ]:
        if not path.exists():
            raise FileNotFoundError(f"No existe {label}: {path}")

    output_dir = OUTPUTS_ROOT / safe_job_id(processed_video)
    output_dir.mkdir(parents=True, exist_ok=True)

    video_info = sv.VideoInfo.from_video_path(video_path=str(processed_video))
    return {
        "output_dir": output_dir,
        "input_video": processed_video,
        "processed_video": processed_video,
        "players_keypoints_json": players_keypoints_json,
        "players_json": None,
        "ball_json": ball_json,
        "court_keypoints_json": None,
        "analytics_csv": None,
        "fps": float(video_info.fps),
        "total_frames": int(video_info.total_frames),
    }


# Ahora haremos la parte de inferencia


def model_flat_feature_names(model) -> list[str] | None:
    """Extrae los nombres esperados por XGBoost/sklearn"""
    if hasattr(model, "get_booster"):
        names = model.get_booster().feature_names
        if names:
            return [str(name) for name in names]

    names = getattr(model, "feature_names_in_", None)
    if names is not None:
        return [str(name) for name in names]

    return None


def base_columns_from_flat(flat_names: list[str] | None) -> list[str]:
    """reconvierte columnas tipo var_f0...var_f19 a tener filas a nivel frame """
    base_columns: list[str] = []
    for name in flat_names or []:
        if "_f" not in name:
            continue
        base, frame_suffix = name.rsplit("_f", 1)
        if frame_suffix.isdigit() and base not in base_columns:
            base_columns.append(base)
    return base_columns


def resolve_feature_contract(df_base: pd.DataFrame, model, columns_key: str) -> tuple[list[str], list[str]]:
    """Decide que columnas de un dataset a nivel de frame usar y en que orden aplanado espera el modelo"""
    flat_names = model_flat_feature_names(model)
    configured_base_columns = first_existing(MODEL_PATHS[columns_key], columns_key, required=False)

    if configured_base_columns is not None:
        base_columns = [str(col) for col in configured_base_columns]
    else:
        base_columns = base_columns_from_flat(flat_names)

    if not base_columns:
        base_columns = [col for col in df_base.columns if col not in METADATA_COLUMNS]

    expected_flat_columns = flat_names or [
        f"{feature}_f{frame_idx}" for feature in base_columns for frame_idx in range(WINDOW_FRAMES)
    ]
    return base_columns, expected_flat_columns


def flatten_and_align_windows(
    df_base: pd.DataFrame,
    base_columns: list[str],
    expected_flat_columns: list[str],
) -> pd.DataFrame:
    """Aplana cada ventana de 20 filas en una fila con columnas feature_f0...feature_f19."""
    if df_base.empty:
        return pd.DataFrame(columns=expected_flat_columns)

    df_features = df_base[["window_id", "frame_idx_in_window"]].copy()
    for col in base_columns:
        df_features[col] = df_base[col] if col in df_base.columns else 0.0

    df_features = df_features.sort_values(["window_id", "frame_idx_in_window"])
    df_flat = df_features.pivot(index="window_id", columns="frame_idx_in_window", values=base_columns)
    df_flat.columns = [f"{feature}_f{int(frame)}" for feature, frame in df_flat.columns]
    df_flat = df_flat.sort_index()
    df_flat = df_flat.reindex(columns=expected_flat_columns, fill_value=0.0)
    return df_flat.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def detector_predictions_by_window(windows_df: pd.DataFrame, detector_model) -> pd.DataFrame:
    """Predice probabilidad de golpe para cada ventana/actor alternativo"""
    base_columns, flat_columns = resolve_feature_contract(windows_df, detector_model, "detector_columns")
    x_detector = flatten_and_align_windows(windows_df, base_columns, flat_columns)
    probabilities = detector_model.predict_proba(x_detector)[:, 1]

    meta = (
        windows_df[["window_id", "Who", "window_start", "window_end"]]
        .drop_duplicates("window_id")
        .set_index("window_id")
        .reindex(x_detector.index)
        .reset_index()
    )
    meta["confianza_es_golpe"] = probabilities
    meta["es_golpe?"] = meta["confianza_es_golpe"] >= DETECTION_THRESHOLD
    meta["frame_medio_ventana"] = meta["window_start"].astype(int) + (WINDOW_FRAMES // 2)
    return meta


def priority_rank(who: str) -> int:
    """Orden de desempate: TR, TL, BR, BL."""
    try:
        return WHO_PRIORITY.index(str(who))
    except ValueError:
        return len(WHO_PRIORITY)


def choose_best_candidate(rows: pd.DataFrame) -> pd.Series:
    """Escoge el candidato de mayor confianza dentro de un intervalo activo"""
    ranked = rows.copy()
    ranked["_priority"] = ranked["Who"].map(priority_rank)
    ranked = ranked.sort_values(["confianza_es_golpe", "_priority"], ascending=[False, True])
    return ranked.iloc[0].drop(labels=["_priority"])


def detect_local_hits(all_window_predictions: pd.DataFrame) -> pd.DataFrame:
    """
    Recorre temporalmente las cuatro timelines.

    Cuando alguna ventana supera 0.80, empezamos a buscar golpes, mientras
    alguna de las cuatro timelines siga superando el umbral en frames consecutivos,
    se acumulan candidatos. 
    Al terminar este "intervalo de búsqueda", se guarda un unico maximo de entre los 4 jugadores,
    con esto también decidimos al actor principal

    Despues en +/- 12 frames no tenemos en cuenta golpes para evitar duplicados
    """
    empty_cols = [
        "frame_medio_ventana",
        "confianza_es_golpe",
        "es_golpe?",
        "actor_principal",
        "window_id",
        "window_start",
        "window_end",
        "prediccion_tipo_golpe",
        "confianza_tipo_golpe",
    ]
    if all_window_predictions.empty:
        return pd.DataFrame(columns=empty_cols)

    segments: list[pd.DataFrame] = []
    active_rows: list[pd.DataFrame] = []
    last_frame: int | None = None

    for frame, group in all_window_predictions.sort_values("frame_medio_ventana").groupby("frame_medio_ventana"):
        frame = int(frame)
        high_rows = group[group["confianza_es_golpe"] >= DETECTION_THRESHOLD]

        if high_rows.empty:
            if active_rows:
                segments.append(pd.concat(active_rows, ignore_index=True))
                active_rows = []
            last_frame = frame
            continue

        # Si hay un salto temporal entre ventanas altas, empieza otro posible golpe
        if active_rows and last_frame is not None and frame - last_frame > STEP_FRAMES + 1:
            segments.append(pd.concat(active_rows, ignore_index=True))
            active_rows = []

        active_rows.append(high_rows)
        last_frame = frame

    if active_rows:
        segments.append(pd.concat(active_rows, ignore_index=True))

    local_candidates = [choose_best_candidate(segment) for segment in segments if not segment.empty]
    selected: list[pd.Series] = []

    for candidate in sorted(local_candidates, key=lambda row: int(row["frame_medio_ventana"])):
        if not selected:
            selected.append(candidate)
            continue

        previous = selected[-1]
        distance = abs(int(candidate["frame_medio_ventana"]) - int(previous["frame_medio_ventana"]))
        candidate_better = (
            float(candidate["confianza_es_golpe"]) > float(previous["confianza_es_golpe"])
            or (
                float(candidate["confianza_es_golpe"]) == float(previous["confianza_es_golpe"])
                and priority_rank(candidate["Who"]) < priority_rank(previous["Who"])
            )
        )

        if distance > RANGO_BUSQUEDA_MAXIMO_LOCAL:
            selected.append(candidate)
        elif candidate_better:
            selected[-1] = candidate

    if not selected:
        return pd.DataFrame(columns=empty_cols)

    hits = pd.DataFrame(selected).reset_index(drop=True)
    hits["es_golpe?"] = True
    hits = hits.rename(columns={"Who": "actor_principal"})
    return hits[
        [
            "frame_medio_ventana",
            "confianza_es_golpe",
            "es_golpe?",
            "actor_principal",
            "window_id",
            "window_start",
            "window_end",
        ]
    ]


def classify_hit_types(windows_df: pd.DataFrame, hits_df: pd.DataFrame, classifier_model, label_encoder) -> pd.DataFrame:
    """Clasifica el tipo solo en las ventanas que el detector local marco como golpe"""
    if hits_df.empty:
        hits_df["prediccion_tipo_golpe"] = []
        hits_df["confianza_tipo_golpe"] = []
        return hits_df

    base_columns, flat_columns = resolve_feature_contract(windows_df, classifier_model, "classifier_columns")
    hit_window_ids = hits_df["window_id"].astype(int).tolist()
    hit_windows = windows_df[windows_df["window_id"].isin(hit_window_ids)].copy()
    x_classifier = flatten_and_align_windows(hit_windows, base_columns, flat_columns)
    x_classifier = x_classifier.reindex(hit_window_ids).fillna(0.0)

    encoded_predictions = classifier_model.predict(x_classifier).astype(int)
    type_predictions = label_encoder.inverse_transform(encoded_predictions)

    hits_df = hits_df.copy()
    hits_df["prediccion_tipo_golpe"] = type_predictions

    if hasattr(classifier_model, "predict_proba"):
        hits_df["confianza_tipo_golpe"] = classifier_model.predict_proba(x_classifier).max(axis=1)
    else:
        hits_df["confianza_tipo_golpe"] = np.nan

    return hits_df


def run_data_processing_and_inference(video_artifacts: dict) -> dict:
    """Prepara ventanas, ejecuta modelos y guarda todos los CSV de salida.¡"""
    output_dir = video_artifacts["output_dir"]
    windows_csv = output_dir / "windows_prepared.csv"
    all_predictions_csv = output_dir / "predicciones_ventanas.csv"
    hits_csv = output_dir / "predicciones_golpes.csv"

    # Esta es la funcion principal del script de preparacion de datos
    windows_df = preparar_datos_inferencia(
        str(video_artifacts["players_keypoints_json"]),
        str(video_artifacts["ball_json"]),
        step_frames=STEP_FRAMES,
    )
    windows_df.to_csv(windows_csv, index=False)

    if windows_df.empty:
        all_predictions = pd.DataFrame()
        hits_df = pd.DataFrame()
    else:
        detector_model = first_existing(MODEL_PATHS["detector"], "modelo detector")
        classifier_model = first_existing(MODEL_PATHS["classifier"], "modelo clasificador")
        label_encoder = first_existing(MODEL_PATHS["label_encoder"], "label encoder")

        all_predictions = detector_predictions_by_window(windows_df, detector_model)
        hits_df = detect_local_hits(all_predictions)
        hits_df = classify_hit_types(windows_df, hits_df, classifier_model, label_encoder)

    all_predictions.to_csv(all_predictions_csv, index=False)
    hits_df.to_csv(hits_csv, index=False)

    return {
        "windows_csv": windows_csv,
        "all_predictions_csv": all_predictions_csv,
        "hits_csv": hits_csv,
        "hits_df": hits_df,
    }


def local_video_url(video_path: Path) -> str:
    """Genera una URL para reproducir el video desde Dash"""
    video_path = browser_compatible_video(video_path).resolve()
    try:
        relative_path = video_path.relative_to(OUTPUTS_ROOT.resolve())
        return f"/interfaz_2_outputs/{quote(relative_path.as_posix(), safe='/')}"
    except ValueError:
        return f"/interfaz_2_local_file?path={quote(str(video_path), safe='')}"


def browser_compatible_video(video_path: Path) -> Path:
    """Crea una copia H.264 reproducible en Chrome si el MP4 original no lo es, porque a veces daba errores si no"""
    video_path = video_path.resolve()
    web_video_path = video_path.with_name(f"{video_path.stem}_web.mp4")

    if (
        web_video_path.exists()
        and web_video_path.stat().st_size > 0
        and web_video_path.stat().st_mtime >= video_path.stat().st_mtime
    ):
        return web_video_path

    try:
        import imageio_ffmpeg

        subprocess.run(
            [
                imageio_ffmpeg.get_ffmpeg_exe(),
                "-y",
                "-i",
                str(video_path),
                "-an",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(web_video_path),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if web_video_path.exists() and web_video_path.stat().st_size > 0:
            return web_video_path
    except Exception as exc:
        print(f"No se pudo crear video compatible para navegador: {exc}")

    return video_path


def load_previous_inference_results(processed_video_path: str, hits_csv_path: str) -> dict:
    """Carga un video procesado y un CSV de golpes ya inferido para visualizarlo directamente"""
    processed_video = Path(processed_video_path).expanduser().resolve()
    hits_csv = Path(hits_csv_path).expanduser().resolve()

    if not processed_video.exists():
        raise FileNotFoundError(f"No existe el video procesado: {processed_video}")
    if not hits_csv.exists():
        raise FileNotFoundError(f"No existe el CSV de inferencia: {hits_csv}")

    video_info = sv.VideoInfo.from_video_path(video_path=str(processed_video))
    hits_df = pd.read_csv(hits_csv)

    if "frame_medio_ventana" not in hits_df.columns:
        raise ValueError("El CSV de inferencia debe tener la columna frame_medio_ventana.")
    if "prediccion_tipo_golpe" not in hits_df.columns:
        hits_df["prediccion_tipo_golpe"] = "sin_tipo"
    if "actor_principal" not in hits_df.columns:
        hits_df["actor_principal"] = "-"
    if "confianza_es_golpe" not in hits_df.columns:
        hits_df["confianza_es_golpe"] = np.nan

    hits_df = hits_df.sort_values("frame_medio_ventana").reset_index(drop=True)
    return {
        "job_id": hits_csv.stem,
        "fps": float(video_info.fps),
        "video_url": local_video_url(processed_video),
        "processed_video_path": str(processed_video),
        "hits_csv": str(hits_csv),
        "windows_csv": "",
        "all_predictions_csv": "",
        "hits": hits_df.to_dict("records"),
    }


def run_full_pipeline(
    mode: str,
    video_path: str = "",
    keypoints_path: str = "",
    processed_video_path: str = "",
    players_keypoints_path: str = "",
    ball_path: str = "",
    hits_csv_path: str = "",
) -> dict:
    """Funcion principal del backend: video/datos -> inferencia -> resumen para la UI"""
    if mode == "view":
        return load_previous_inference_results(processed_video_path, hits_csv_path)
    if mode == "reuse":
        video_artifacts = use_already_processed_data(processed_video_path, players_keypoints_path, ball_path)
    else:
        video_artifacts = run_video_processing(video_path, keypoints_path)

    inference_artifacts = run_data_processing_and_inference(video_artifacts)

    hits_df = inference_artifacts["hits_df"].copy()
    if not hits_df.empty:
        hits_df = hits_df.sort_values("frame_medio_ventana").reset_index(drop=True)
        hits_df["confianza_es_golpe"] = hits_df["confianza_es_golpe"].astype(float).round(4)
        hits_df["confianza_tipo_golpe"] = hits_df["confianza_tipo_golpe"].astype(float).round(4)

    return {
        "job_id": video_artifacts["output_dir"].name,
        "fps": video_artifacts["fps"],
        "video_url": local_video_url(video_artifacts["processed_video"]),
        "processed_video_path": str(video_artifacts["processed_video"]),
        "hits_csv": str(inference_artifacts["hits_csv"]),
        "windows_csv": str(inference_artifacts["windows_csv"]),
        "all_predictions_csv": str(inference_artifacts["all_predictions_csv"]),
        "hits": hits_df.to_dict("records"),
    }


# La interfaz DASH:


app = Dash(__name__, suppress_callback_exceptions=True)
server = app.server


@server.route("/interfaz_2_outputs/<path:filename>")
def serve_output_file(filename: str):
    """Permite que el navegador reproduzca los videos generados en outputs"""
    return send_from_directory(OUTPUTS_ROOT, filename)


@server.route("/interfaz_2_local_file")
def serve_local_file():
    """Sirve un video local elegido por ruta absoluta"""
    path = Path(request.args.get("path", "")).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"No existe el archivo local: {path}")
    return send_file(path)


def card(children, extra_style: dict | None = None):
    """Caja visual simple, parecida a los bloques del boceto."""
    style = {
        "border": "3px solid #111",
        "background": "white",
        "padding": "28px",
        "margin": "18px auto",
        "maxWidth": "1100px",
        "boxSizing": "border-box",
    }
    if extra_style:
        style.update(extra_style)
    return html.Div(children, style=style)


def selector_screen():
    """Rutas de entrada y boton de procesamiento"""
    def path_row(input_id: str, button_id: str, placeholder: str, value: str = ""):
        return html.Div(
            [
                dcc.Input(
                    id=input_id,
                    type="text",
                    value=value,
                    placeholder=placeholder,
                    style={"flex": "1", "padding": "10px"},
                ),
                html.Button("Buscar...", id=button_id, n_clicks=0, style={"padding": "10px 14px"}),
            ],
            style={"display": "flex", "gap": "8px", "marginBottom": "12px"},
        )

    return card(
        [
            html.H1("PadelAnalytics", style={"textAlign": "center", "marginBottom": "8px"}),
            html.H3("selecciona tu video", style={"textAlign": "center", "marginTop": "0"}),
            html.Label("Modo de entrada", style={"fontWeight": "bold"}),
            dcc.RadioItems(
                id="input-mode",
                options=[
                    {"label": "Procesar video completo", "value": "full"},
                    {"label": "Usar video ya procesado y JSONs", "value": "reuse"},
                    {"label": "Ver resultados ya inferidos", "value": "view"},
                ],
                value="full",
                inline=True,
                style={"margin": "8px 0 16px"},
            ),
            html.Div(
                id="full-mode-fields",
                children=[
                    html.Label("Ruta del video original (.mp4)", style={"fontWeight": "bold"}),
                    path_row("video-path", "browse-video", r"c:\ruta\a\partido.mp4"),
                    html.Label("Ruta del JSON con 12 keypoints fijos de pista (opcional)", style={"fontWeight": "bold"}),
                    path_row(
                        "keypoints-path",
                        "browse-keypoints",
                        "Dejar vacio para seleccionarlos manualmente",
                    ),
                ],
            ),
            html.Div(
                id="reuse-mode-fields",
                children=[
                    html.Label("Ruta del video procesado (.mp4)", style={"fontWeight": "bold"}),
                    path_row("processed-video-path", "browse-processed-video", r"c:\ruta\a\processed.mp4"),
                    html.Label("Ruta del JSON de keypoints de jugadores", style={"fontWeight": "bold"}),
                    path_row("players-json-path", "browse-players-json", r"c:\ruta\a\players_keypoints.json"),
                    html.Label("Ruta del JSON de pelota", style={"fontWeight": "bold"}),
                    path_row("ball-json-path", "browse-ball-json", r"c:\ruta\a\ball.json"),
                    html.P(
                        "Este modo no ejecuta los trackers: solo prepara datos e infiere sobre los JSONs existentes.",
                        style={"fontSize": "13px", "marginTop": "0"},
                    ),
                ],
                style={"display": "none"},
            ),
            html.Div(
                id="view-mode-fields",
                children=[
                    html.Label("Ruta del video procesado (.mp4)", style={"fontWeight": "bold"}),
                    path_row("view-video-path", "browse-view-video", r"c:\ruta\a\processed.mp4"),
                    html.Label("Ruta del CSV de golpes inferidos", style={"fontWeight": "bold"}),
                    path_row("hits-csv-path", "browse-hits-csv", r"c:\ruta\a\predicciones_golpes.csv"),
                    html.P(
                        "Este modo no procesa ni infiere: solo abre el video y el CSV para navegar los golpes.",
                        style={"fontSize": "13px", "marginTop": "0"},
                    ),
                ],
                style={"display": "none"},
            ),
            html.Button("Procesar video", id="process-button", n_clicks=0, style={"padding": "10px 18px"}),
            html.Div(id="error-box", style={"color": "#b00020", "fontWeight": "bold", "marginTop": "14px"}),
        ]
    )


def loading_screen():
    """Pantalla de carga"""
    return card(
        [
            html.H2("Procesando tu video...", style={"textAlign": "center"}),
            html.H3("esto puede tardar varios minutos", style={"textAlign": "center"}),
        ],
        {"minHeight": "230px", "display": "flex", "alignItems": "center", "justifyContent": "center"},
    )


def format_active_hit(hit: dict | None) -> str:
    """Texto corto del golpe seleccionado actualmente"""
    if not hit:
        return "Golpe activo: ninguno"
    return (
        f"Golpe activo: frame {int(hit['frame_medio_ventana'])} | "
        f"{hit.get('prediccion_tipo_golpe', 'sin tipo')} | "
        f"actor {hit.get('actor_principal', '-')}"
    )


def table_columns() -> list[dict]:
    """Columnas visibles de la lista clicable de golpes"""
    return [
        {"name": "frame_medio_ventana", "id": "frame_medio_ventana"},
        {"name": "prediccion_tipo_golpe", "id": "prediccion_tipo_golpe"},
        {"name": "actor_principal", "id": "actor_principal"},
        {"name": "confianza_es_golpe", "id": "confianza_es_golpe"},
    ]


def results_screen(result: dict):
    """Video, flechas, buscador y tabla clicable."""
    hits = result.get("hits", [])
    hit_types = sorted({str(hit.get("prediccion_tipo_golpe")) for hit in hits if hit.get("prediccion_tipo_golpe")})

    return card(
        [
            html.Div(
                [
                    html.Div(
                        [
                            html.Video(
                                id="video-player",
                                src=result["video_url"],
                                controls=True,
                                preload="metadata",
                                style={"width": "100%", "background": "black", "border": "3px solid #111"},
                            ),
                            html.Div(
                                [
                                    html.Button("< golpe anterior", id="prev-button", n_clicks=0),
                                    html.Button("golpe posterior >", id="next-button", n_clicks=0),
                                ],
                                style={"display": "flex", "gap": "12px", "justifyContent": "center", "marginTop": "12px"},
                            ),
                            html.Div(id="active-hit-label", children=format_active_hit(hits[0] if hits else None)),
                        ],
                        style={"flex": "2", "minWidth": "420px"},
                    ),
                    html.Div(
                        [
                            html.Label("Buscador de tipo de golpe", style={"fontWeight": "bold"}),
                            dcc.Dropdown(
                                id="hit-type-dropdown",
                                options=[{"label": "Todos", "value": "Todos"}]
                                + [{"label": value, "value": value} for value in hit_types],
                                value="Todos",
                                clearable=False,
                            ),
                            html.H3("Golpes detectados"),
                            dash_table.DataTable(
                                id="hits-table",
                                columns=table_columns(),
                                data=hits,
                                row_selectable="single",
                                selected_rows=[0] if hits else [],
                                page_size=12,
                                style_cell={"textAlign": "left", "fontFamily": "Arial", "fontSize": "13px"},
                                style_header={"fontWeight": "bold"},
                                style_table={"height": "430px", "overflowY": "auto"},
                            ),
                            html.P(f"CSV: {result['hits_csv']}", style={"fontSize": "12px", "wordBreak": "break-all"}),
                        ],
                        style={"flex": "1", "minWidth": "320px"},
                    ),
                ],
                style={"display": "flex", "gap": "18px", "flexWrap": "wrap"},
            ),
            html.Div(id="seek-dummy", style={"display": "none"}),
        ]
    )


app.layout = html.Div(
    [
        dcc.Store(id="result-store"),
        dcc.Store(id="filtered-hits-store"),
        dcc.Store(id="current-index-store", data=0),
        dcc.Store(id="current-frame-store", data=0),
        html.Div(id="loading-overlay", children=loading_screen(), style={"display": "none"}),
        html.Div(id="screen-container", children=selector_screen()),
    ],
    style={"fontFamily": "Arial, sans-serif", "background": "#f4f4f4", "minHeight": "100vh", "padding": "14px"},
)


@app.callback(
    Output("full-mode-fields", "style"),
    Output("reuse-mode-fields", "style"),
    Output("view-mode-fields", "style"),
    Output("process-button", "children"),
    Input("input-mode", "value"),
)
def toggle_input_mode(mode):
    """Muestra solo los widgets necesarios para el modo elegido."""
    if mode == "view":
        return {"display": "none"}, {"display": "none"}, {"display": "block"}, "Ver resultados"
    if mode == "reuse":
        return {"display": "none"}, {"display": "block"}, {"display": "none"}, "Inferir con datos existentes"
    return {"display": "block"}, {"display": "none"}, {"display": "none"}, "Procesar video"


@app.callback(
    Output("video-path", "value"),
    Output("keypoints-path", "value"),
    Output("processed-video-path", "value"),
    Output("players-json-path", "value"),
    Output("ball-json-path", "value"),
    Output("view-video-path", "value"),
    Output("hits-csv-path", "value"),
    Input("browse-video", "n_clicks"),
    Input("browse-keypoints", "n_clicks"),
    Input("browse-processed-video", "n_clicks"),
    Input("browse-players-json", "n_clicks"),
    Input("browse-ball-json", "n_clicks"),
    Input("browse-view-video", "n_clicks"),
    Input("browse-hits-csv", "n_clicks"),
    State("video-path", "value"),
    State("keypoints-path", "value"),
    State("processed-video-path", "value"),
    State("players-json-path", "value"),
    State("ball-json-path", "value"),
    State("view-video-path", "value"),
    State("hits-csv-path", "value"),
    prevent_initial_call=True,
)
def browse_files(
    browse_video,
    browse_keypoints,
    browse_processed_video,
    browse_players_json,
    browse_ball_json,
    browse_view_video,
    browse_hits_csv,
    video_path,
    keypoints_path,
    processed_video_path,
    players_json_path,
    ball_json_path,
    view_video_path,
    hits_csv_path,
):
    """Rellena los inputs con rutas elegidas desde el explorador local"""
    trigger = callback_context.triggered[0]["prop_id"].split(".")[0]
    values = [
        video_path,
        keypoints_path,
        processed_video_path,
        players_json_path,
        ball_json_path,
        view_video_path,
        hits_csv_path,
    ]

    if trigger == "browse-video":
        chosen = choose_local_file("Selecciona el video original", [("Videos", "*.mp4 *.avi *.mov"), ("Todos", "*.*")])
        values[0] = chosen or values[0]
    elif trigger == "browse-keypoints":
        chosen = choose_local_file("Selecciona keypoints fijos de pista", [("JSON", "*.json"), ("Todos", "*.*")])
        values[1] = chosen or values[1]
    elif trigger == "browse-processed-video":
        chosen = choose_local_file("Selecciona el video procesado", [("Videos", "*.mp4 *.avi *.mov"), ("Todos", "*.*")])
        values[2] = chosen or values[2]
    elif trigger == "browse-players-json":
        chosen = choose_local_file("Selecciona players_keypoints.json", [("JSON", "*.json"), ("Todos", "*.*")])
        values[3] = chosen or values[3]
    elif trigger == "browse-ball-json":
        chosen = choose_local_file("Selecciona ball.json", [("JSON", "*.json"), ("Todos", "*.*")])
        values[4] = chosen or values[4]
    elif trigger == "browse-view-video":
        chosen = choose_local_file("Selecciona el video procesado", [("Videos", "*.mp4 *.avi *.mov"), ("Todos", "*.*")])
        values[5] = chosen or values[5]
    elif trigger == "browse-hits-csv":
        chosen = choose_local_file("Selecciona predicciones_golpes.csv", [("CSV", "*.csv"), ("Todos", "*.*")])
        values[6] = chosen or values[6]

    return values


@app.callback(
    Output("screen-container", "children"),
    Output("result-store", "data"),
    Output("error-box", "children"),
    Input("process-button", "n_clicks"),
    State("input-mode", "value"),
    State("video-path", "value"),
    State("keypoints-path", "value"),
    State("processed-video-path", "value"),
    State("players-json-path", "value"),
    State("ball-json-path", "value"),
    State("view-video-path", "value"),
    State("hits-csv-path", "value"),
    prevent_initial_call=True,
    running=[
        (Output("loading-overlay", "style"), {"display": "block"}, {"display": "none"}),
    ],
)
def process_video(
    n_clicks,
    mode,
    video_path,
    keypoints_path,
    processed_video_path,
    players_json_path,
    ball_json_path,
    view_video_path,
    hits_csv_path,
):
    """Eejecuta todo el pipeline y cambia a la pantalla de resultados"""
    if not n_clicks:
        return no_update, no_update, ""

    if mode == "view":
        missing = []
        if not view_video_path:
            missing.append("video procesado")
        if not hits_csv_path:
            missing.append("CSV de inferencia")
        if missing:
            return no_update, no_update, "Falta seleccionar: " + ", ".join(missing) + "."
    elif mode == "reuse":
        missing = []
        if not processed_video_path:
            missing.append("video procesado")
        if not players_json_path:
            missing.append("JSON de keypoints de jugadores")
        if not ball_json_path:
            missing.append("JSON de pelota")
        if missing:
            return no_update, no_update, "Falta seleccionar: " + ", ".join(missing) + "."
    elif not video_path:
        return no_update, no_update, "Introduce una ruta de video."

    try:
        result = run_full_pipeline(
            mode=mode,
            video_path=video_path or "",
            keypoints_path=keypoints_path or "",
            processed_video_path=(view_video_path if mode == "view" else processed_video_path) or "",
            players_keypoints_path=players_json_path or "",
            ball_path=ball_json_path or "",
            hits_csv_path=hits_csv_path or "",
        )
    except Exception as exc:  # Se muestra en la UI para que el usuario sepa que falta.
        return no_update, no_update, f"Error durante el procesamiento: {exc}"

    return results_screen(result), result, ""


@app.callback(
    Output("hits-table", "data"),
    Output("hits-table", "selected_rows"),
    Output("filtered-hits-store", "data"),
    Output("current-index-store", "data"),
    Output("current-frame-store", "data"),
    Output("active-hit-label", "children"),
    Input("hit-type-dropdown", "value"),
    Input("prev-button", "n_clicks"),
    Input("next-button", "n_clicks"),
    Input("hits-table", "selected_rows"),
    State("result-store", "data"),
    State("filtered-hits-store", "data"),
    State("current-index-store", "data"),
    prevent_initial_call=True,
)
def navigate_hits(selected_type, prev_clicks, next_clicks, selected_rows, result, filtered_hits, current_index):
    """Sincroniza dropdown, tabla, flechas y frame objetivo del video"""
    if not result:
        return [], [], [], 0, 0, "Golpe activo: ninguno"

    trigger = callback_context.triggered[0]["prop_id"].split(".")[0]
    all_hits = result.get("hits", [])

    # Si cambia el tipo, la tabla pasa a mostrar solo golpes de ese tipo
    if trigger == "hit-type-dropdown" or filtered_hits is None:
        if selected_type == "Todos":
            visible_hits = all_hits
        else:
            visible_hits = [hit for hit in all_hits if str(hit.get("prediccion_tipo_golpe")) == str(selected_type)]
        new_index = 0
    else:
        visible_hits = filtered_hits
        new_index = int(current_index or 0)

    if not visible_hits:
        return [], [], [], 0, 0, f"Golpe activo: no hay golpes de tipo {selected_type}"

    # Las flechas avanzan sobre la lista visible; la tabla salta a la fila clicada
    if trigger == "prev-button":
        new_index = max(new_index - 1, 0)
    elif trigger == "next-button":
        new_index = min(new_index + 1, len(visible_hits) - 1)
    elif trigger == "hits-table" and selected_rows:
        new_index = min(int(selected_rows[0]), len(visible_hits) - 1)

    active_hit = visible_hits[new_index]
    target_frame = int(active_hit["frame_medio_ventana"]) - 10 # al final decidí cambiarlo a inicio para que se vea mejor
    
    if target_frame < 0:
        target_frame = 0
    
    return (
        visible_hits,
        [new_index],
        visible_hits,
        new_index,
        target_frame,
        format_active_hit(active_hit),
    )


app.clientside_callback(
    """
    function(frame, result) {
        const video = document.getElementById("video-player");
        if (!video || !result || !result.fps || frame === null || frame === undefined) {
            return "";
        }
        const targetTime = Number(frame) / Number(result.fps);
        if (Number.isFinite(targetTime)) {
            video.currentTime = targetTime;
        }
        return String(frame);
    }
    """,
    Output("seek-dummy", "children"),
    Input("current-frame-store", "data"),
    State("result-store", "data"),
)


if __name__ == "__main__":
    app.run(debug=False)
