import pandas as pd
import numpy as np
import cv2

import warnings

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning) # Avisos pesaos

# Configuración homografia
puntos_origen_camara = np.array([
    [1732.0, 925.0], [189.0, 923.0], [1616.0, 753.0], [960.0, 747.0], 
    [301.0, 752.0], [1458.0, 500.0], [457.0, 496.0], [1356.0, 330.0], 
    [957.0, 331.0], [556.0, 330.0], [1327.0, 277.0], [587.0, 278.0]
], dtype=np.float32)

puntos_destino_minimapa = np.array([  # uso la misma técnica de homografia que usaba joao en su código
    [400, 866], [0, 866], [400, 666], [200, 666], [0, 666], [400, 433], 
    [0, 433], [400, 200], [200, 200], [0, 200], [400, 0], [0, 0]
], dtype=np.float32)

# Calculamos la homografía estática
MATRIZ_HOMOGRAFIA, _ = cv2.findHomography(puntos_origen_camara, puntos_destino_minimapa, cv2.RANSAC, 5.0)

def proyectar_serie_coordenadas(s_x, s_y, H):
    """Proyecta columnas de coordenadas absolutas en el plano homografiado del minimapa 2D."""
    coords = np.column_stack((s_x, s_y))
    salida_proy = np.full_like(coords, np.nan)
    validas = ~np.isnan(coords).any(axis=1)
    if validas.any():
        pts = coords[validas].reshape(-1, 1, 2).astype(np.float32)
        pts_proy = cv2.perspectiveTransform(pts, H)
        salida_proy[validas] = pts_proy.reshape(-1, 2)
    return salida_proy[:, 0], salida_proy[:, 1]


# Constantes de geometría 
NET_Y = 498      
CENTER_X = 958   
MAX_DISTANCE = 100 # para caso 2, porque los jugadores no se pueden teletransportar/cambio de escena 

def get_spatial_fallback_id(cx, cy):
    vertical = "top" if cy < NET_Y else "bottom"
    horizontal = "left" if cx < CENTER_X else "right"
    return f"{vertical}_{horizontal}"

def calculate_distance(p1, p2):
    return np.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)

def process_players_hierarchical(dataPlayers):
    """Ordena y asigna las posiciones espaciales estables a cada jugador detectado."""
    rows = []
    last_known_positions = {} 
    
    # dataPlayers agrupa todas las detecciones de un mismo frame
    for frame, group in dataPlayers.groupby('frame'):
        frame_data = {'frame': frame}
        current_players = []
        
        for _, row in group.iterrows():
            if 'player_keypoints' in row:
                keypoints = row['player_keypoints']
            else:
                keypoints = row
            
            x_coords = [kp['xy'][0] for kp in keypoints]
            y_coords = [kp['xy'][1] for kp in keypoints]
            
            x1, x2 = min(x_coords), max(x_coords) # Bounding box a partir de los keypoints
            y1, y2 = min(y_coords), max(y_coords)
            
            cx = (x1 + x2) / 2
            cy = (y1 + y2) / 2 # Centro
            area = (x2 - x1) * (y2 - y1)
            
            current_players.append({
                'cx': cx, 'cy': cy,
                'area': area,
                'bbox': [x1, y1, x2, y2],
                'keypoints': keypoints,
                'assigned_id': None
            })
            
        final_assignment = {}

    # CASO 1: EXACTAMENTE 4 JUGADORES --> Clasificamos por posiciones relativas
        if len(current_players) == 4:
            # Ordenar arriba-abajo
            current_players.sort(key=lambda p: p['cy'])
            top_players = current_players[:2]
            bottom_players = current_players[2:]
            
            top_players.sort(key=lambda p: p['cx'])
            bottom_players.sort(key=lambda p: p['cx'])
            
            # Ordenar izquierda-derecha
            final_assignment['top_left'] = top_players[0]
            final_assignment['top_right'] = top_players[1]
            final_assignment['bottom_left'] = bottom_players[0]
            final_assignment['bottom_right'] = bottom_players[1]

        # CASO 2 y 3: MENOS DE 4 JUGADORES 
        else:
            # CASO 2 --> Distancia con el histórico, asignamos la misma posición que tenia el jugador antes
            if last_known_positions:
                matches = []
                for p_idx, p in enumerate(current_players):
                    for sid, last_pos in last_known_positions.items():  # Nota: sid es el spatial id, el id espacial de cada jugador
                        dist = calculate_distance((p['cx'], p['cy']), last_pos)
                        matches.append((dist, p_idx, sid))
                
                matches.sort(key=lambda x: x[0]) # Ordenamos por distancia (el primer elemento de la lista)
                assigned_p = set()
                assigned_sids = set()
                
                for dist, p_idx, sid in matches:
                    # Si estaba muy lejos no lo consideramos, de frame a frame no deberían de teletransportarse los jugadores
                    if dist < MAX_DISTANCE and p_idx not in assigned_p and sid not in assigned_sids: 
                        current_players[p_idx]['assigned_id'] = sid
                        assigned_p.add(p_idx)
                        assigned_sids.add(sid)
            
            # CASO 3 --> Geometria, dividimos la pista en 4 áreas y con ello asignamos la posicion
            for p in current_players:
                sid = p['assigned_id']
                if sid is None:
                    sid = get_spatial_fallback_id(p['cx'], p['cy'])
                
                if sid not in final_assignment:
                    final_assignment[sid] = p
                else:
                    # Si dos jugadores quieren el mismo puesto, lo resolveremos así:

                    # Si pelean por el lado izquierdo, gana el que esté más a la izquierda
                    if sid in ["top_left", "bottom_left"]:
                        if p['cx'] < final_assignment[sid]['cx']:
                            final_assignment[sid] = p

                    # Si pelean por el lado derecho, gana el que esté más a la derecha
                    elif sid in ["top_right", "bottom_right"]:
                        if p['cx'] > final_assignment[sid]['cx']:
                            final_assignment[sid] = p

                    # Caso final (caso muy poco probable en la escena de un partido), gana el de mayor área
                    else:
                        if p['area'] > final_assignment[sid]['area']:
                            final_assignment[sid] = p

        # Guardamos
        for sid, p in final_assignment.items():
            last_known_positions[sid] = (p['cx'], p['cy'])
            
            x1, y1, x2, y2 = p['bbox']
            frame_data[f"{sid}_x1"] = x1
            frame_data[f"{sid}_y1"] = y1
            frame_data[f"{sid}_x2"] = x2
            frame_data[f"{sid}_y2"] = y2
            
            for kp in p['keypoints']:
                kp_name = kp['name']
                frame_data[f"{sid}_{kp_name}_x"] = kp['xy'][0]
                frame_data[f"{sid}_{kp_name}_y"] = kp['xy'][1]
                
        rows.append(frame_data)
        
    return pd.DataFrame(rows)


def preparar_datos_inferencia(players_input, ball_input, step_frames=4):
    """
    Función global que integra toda la lógica de preparación de características para inferencia.
    Recibe la información de entrada de jugadores y bola, genera las ventanas de 20 frames deslizándose de X en X, 
    duplica el dataset alternando Who como Actor Principal, proyecta la homografía 2D, recentra los keypoints al 
    torso propio de cada jugador y calcula ángulos, velocidades y aceleraciones.
    
    Parámetros:
        players_input (str o pd.DataFrame): Ruta del JSON o DataFrame de keypoints de jugadores.
        ball_input (str o pd.DataFrame): Ruta del JSON o DataFrame de la pelota.
        step_frames (int): Stride o salto del sliding window.
        
    Retorna:
        pd.DataFrame: Conjunto de datos final estructurado en secuencias temporales listo para predecir.
    """
    # 1. Carga dinámica de datos de entrada
    if isinstance(players_input, str):
        df_players_raw = pd.read_json(players_input) #, encoding='utf-16')
    else:
        df_players_raw = players_input

    if isinstance(ball_input, str):
        df_ball_raw = pd.read_json(ball_input)# , encoding='utf-16') El enconding sólo es si el json está formateado
    else:
        df_ball_raw = ball_input

    # 2. Preprocesamiento de jugadores y pelota
    df_keypoints_originales = process_players_hierarchical(df_players_raw)
    
    df_ball = df_ball_raw.copy()
    if 'xy' in df_ball.columns:
        df_ball[['x', 'y']] = pd.DataFrame(df_ball['xy'].tolist(), index=df_ball.index)
    
    df_ball.rename(
        columns={
            col: f"ball_{col}" if col != "frame" else col for col in df_ball.columns
        },
        inplace=True
    )
    
    for col in df_keypoints_originales.columns:
        df_keypoints_originales[col] = pd.to_numeric(df_keypoints_originales[col], errors="coerce")
        
    # Unimos en un único DataFrame frame-level
    dataMascFrame = pd.merge(df_keypoints_originales, df_ball, on="frame", how="left")

    # 3. Preparación de sliding windows deslizantes
    FINAL_WINDOW_FRAMES = 20
    mapa_roles_final = {
        "TL": {"Actor_Principal": "top_left", "Compañero_Al_Lado": "top_right", "Rival_Enfrente": "bottom_left", "Rival_Diagonal": "bottom_right"},
        "TR": {"Actor_Principal": "top_right", "Compañero_Al_Lado": "top_left", "Rival_Enfrente": "bottom_right", "Rival_Diagonal": "bottom_left"},
        "BL": {"Actor_Principal": "bottom_left", "Compañero_Al_Lado": "bottom_right", "Rival_Enfrente": "top_left", "Rival_Diagonal": "top_right"},
        "BR": {"Actor_Principal": "bottom_right", "Compañero_Al_Lado": "bottom_left", "Rival_Enfrente": "top_right", "Rival_Diagonal": "top_left"},
    }
    roles_torso_propio = ["Actor_Principal", "Compañero_Al_Lado", "Rival_Enfrente", "Rival_Diagonal"]
    keypoints_final = ["head", "left_elbow", "left_foot", "left_hand", "left_knee", "left_shoulder", "neck", "right_elbow", "right_foot", "right_hand", "right_knee", "right_shoulder", "torso"]

    todos_frames = sorted(dataMascFrame["frame"].unique())
    filas_dataset_final = []
    window_id_counter = 0

    # Deslizamos la ventana sobre la secuencia ordenada de frames
    for i in range(0, len(todos_frames) - FINAL_WINDOW_FRAMES + 1, step_frames):
        inicio = int(todos_frames[i])
        fin = int(todos_frames[i + FINAL_WINDOW_FRAMES - 1])
        
        # Descartamos si hay un salto temporal inusual
        if fin - inicio > 40:
            continue
            
        # Duplicamos la ventana para cada uno de los 4 actores posibles (Who: TL, TR, BL, BR)
        for who in ["TL", "TR", "BL", "BR"]:
            ventana_frames = dataMascFrame[(dataMascFrame["frame"] >= inicio) & (dataMascFrame["frame"] <= fin)].copy()
            ventana_frames = ventana_frames.sort_values("frame").reset_index(drop=True)

            if len(ventana_frames) != FINAL_WINDOW_FRAMES:
                continue

            roles_actuales = mapa_roles_final[who]
            actor_zona = roles_actuales["Actor_Principal"]
            actor_bbox_ok = f"{actor_zona}_x1" in ventana_frames.columns

            if not actor_bbox_ok:
                continue
                
            pct_pelota = ventana_frames[["ball_x", "ball_y"]].notna().all(axis=1).mean()
            pct_actor = ventana_frames[f"{actor_zona}_x1"].notna().mean()

            # Centro del Bounding Box del actor de referencia
            actor_bbox_cx = (ventana_frames[f"{actor_zona}_x1"] + ventana_frames[f"{actor_zona}_x2"]) / 2
            actor_bbox_cy = (ventana_frames[f"{actor_zona}_y1"] + ventana_frames[f"{actor_zona}_y2"]) / 2

            if f"{actor_zona}_torso_x" in ventana_frames.columns and f"{actor_zona}_torso_y" in ventana_frames.columns:
                actor_ref_x = ventana_frames[f"{actor_zona}_torso_x"].combine_first(actor_bbox_cx)
                actor_ref_y = ventana_frames[f"{actor_zona}_torso_y"].combine_first(actor_bbox_cy)
            else:
                actor_ref_x = actor_bbox_cx
                actor_ref_y = actor_bbox_cy

            # Escala corporal del actor principal para normalizar distancias contextuales
            actor_y_cols_final = [f"{actor_zona}_{kp}_y" for kp in keypoints_final if f"{actor_zona}_{kp}_y" in ventana_frames.columns]
            actor_body_scale = ventana_frames[actor_y_cols_final].max(axis=1) - ventana_frames[actor_y_cols_final].min(axis=1)
            actor_body_scale = actor_body_scale.replace(0, np.nan)
            actor_body_scale = actor_body_scale.fillna(actor_body_scale.median())
            actor_body_scale = actor_body_scale.fillna(1.0) # Fallback

            # Creamos la ventana de salida
            salida = pd.DataFrame(index=np.arange(FINAL_WINDOW_FRAMES))
            salida["window_id"] = window_id_counter
            salida["frame_idx_in_window"] = np.arange(FINAL_WINDOW_FRAMES)
            salida["frame"] = ventana_frames["frame"].values
            salida["Who"] = who
            salida["window_start"] = inicio
            salida["window_end"] = fin
            salida["pct_frames_con_pelota"] = pct_pelota
            salida["pct_frames_con_actor"] = pct_actor

            # 4. Recentrado respecto a torso propio y proyección homográfica para cada rol
            for rol in roles_torso_propio:
                zona_rol = roles_actuales[rol]
                bbox_cx_rol = (ventana_frames[f"{zona_rol}_x1"] + ventana_frames[f"{zona_rol}_x2"]) / 2
                bbox_cy_rol = (ventana_frames[f"{zona_rol}_y1"] + ventana_frames[f"{zona_rol}_y2"]) / 2
                torso_abs_x = ventana_frames[f"{zona_rol}_torso_x"].combine_first(bbox_cx_rol)
                torso_abs_y = ventana_frames[f"{zona_rol}_torso_y"].combine_first(bbox_cy_rol)

                # Homografía de la posición de los pies
                pie_izq_abs_x = ventana_frames[f"{zona_rol}_left_foot_x"]
                pie_izq_abs_y = ventana_frames[f"{zona_rol}_left_foot_y"]
                pos_hom_x, pos_hom_y = proyectar_serie_coordenadas(pie_izq_abs_x, pie_izq_abs_y, MATRIZ_HOMOGRAFIA)

                salida[f"{rol}_pos_x"] = pd.Series(pos_hom_x).reset_index(drop=True)
                salida[f"{rol}_pos_y"] = pd.Series(pos_hom_y).reset_index(drop=True)

                # Escala corporal del rol para normalizar sus articulaciones relativas
                y_cols_rol = [f"{zona_rol}_{kp}_y" for kp in keypoints_final if f"{zona_rol}_{kp}_y" in ventana_frames.columns]
                body_scale_rol = ventana_frames[y_cols_rol].max(axis=1) - ventana_frames[y_cols_rol].min(axis=1)
                body_scale_rol = body_scale_rol.replace(0, np.nan)
                body_scale_rol = body_scale_rol.fillna(body_scale_rol.median())
                body_scale_rol = body_scale_rol.fillna(1.0)
                
                # Relativización de keypoints
                for kp in keypoints_final:
                    x_abs_col = f"{zona_rol}_{kp}_x"
                    y_abs_col = f"{zona_rol}_{kp}_y"
                    if x_abs_col in ventana_frames.columns and y_abs_col in ventana_frames.columns:
                        salida[f"{rol}_{kp}_x_rel"] = (ventana_frames[x_abs_col] - torso_abs_x) / body_scale_rol
                        salida[f"{rol}_{kp}_y_rel"] = (ventana_frames[y_abs_col] - torso_abs_y) / body_scale_rol

            # 5. Distancias contextuales al Actor Principal normalizadas por actor_body_scale
            for rol in ["Compañero_Al_Lado", "Rival_Enfrente", "Rival_Diagonal"]:
                zona_rol = roles_actuales[rol]
                cols_x_rol = [f"{zona_rol}_{kp}_x" for kp in keypoints_final if f"{zona_rol}_{kp}_x" in ventana_frames.columns]
                cols_y_rol = [f"{zona_rol}_{kp}_y" for kp in keypoints_final if f"{zona_rol}_{kp}_y" in ventana_frames.columns]
                centro_x_rol = ventana_frames[cols_x_rol].mean(axis=1)
                centro_y_rol = ventana_frames[cols_y_rol].mean(axis=1)
                
                salida[f"{rol}_abs_dx"] = ((centro_x_rol - actor_ref_x).abs()) / actor_body_scale
                salida[f"{rol}_abs_dy"] = ((centro_y_rol - actor_ref_y).abs()) / actor_body_scale
                salida[f"{rol}_dist"] = np.sqrt((centro_x_rol - actor_ref_x)**2 + (centro_y_rol - actor_ref_y)**2) / actor_body_scale

            # Pelota relativa normalizada
            salida["Pelota_abs_dx"] = ((ventana_frames["ball_x"] - actor_ref_x).abs()) / actor_body_scale
            salida["Pelota_abs_dy"] = ((ventana_frames["ball_y"] - actor_ref_y).abs()) / actor_body_scale
            salida["Pelota_dist"] = np.sqrt((ventana_frames["ball_x"] - actor_ref_x)**2 + (ventana_frames["ball_y"] - actor_ref_y)**2) / actor_body_scale

            # Flip horizontal si el actor está arriba (TL o TR)
            actor_x_cols_final = [col for col in salida.columns if col.startswith("Actor_Principal_") and col.endswith("_x_rel")]
            if who in ["TL", "TR"]:
                salida[actor_x_cols_final] = -salida[actor_x_cols_final]

            filas_dataset_final.append(salida)
            window_id_counter += 1

    if len(filas_dataset_final) == 0:
        return pd.DataFrame()
        
    df_combined = pd.concat(filas_dataset_final, ignore_index=True)

    # 6. Cálculo de ángulos biomecánicos
    tripletas_angulos_torso_propio = [
        {"nombre": "right_elbow_flex_angle", "a": "right_shoulder", "b": "right_elbow", "c": "right_hand"},
        {"nombre": "left_elbow_flex_angle", "a": "left_shoulder", "b": "left_elbow", "c": "left_hand"},
        {"nombre": "right_shoulder_open_angle", "a": "torso", "b": "right_shoulder", "c": "right_elbow"},
        {"nombre": "left_shoulder_open_angle", "a": "torso", "b": "left_shoulder", "c": "left_elbow"},
        {"nombre": "right_knee_flex_angle", "a": "torso", "b": "right_knee", "c": "right_foot"},
        {"nombre": "left_knee_flex_angle", "a": "torso", "b": "left_knee", "c": "left_foot"},
        {"nombre": "neck_posture_angle", "a": "head", "b": "neck", "c": "torso"},
    ]
    keypoints_cinematica_torso_propio = ["right_hand", "left_hand", "right_elbow", "left_elbow", "right_shoulder", "left_shoulder"]

    for rol in roles_torso_propio:
        for tripleta in tripletas_angulos_torso_propio:
            ax = f"{rol}_{tripleta['a']}_x_rel"
            ay = f"{rol}_{tripleta['a']}_y_rel"
            bx = f"{rol}_{tripleta['b']}_x_rel"
            by = f"{rol}_{tripleta['b']}_y_rel"
            cx = f"{rol}_{tripleta['c']}_x_rel"
            cy = f"{rol}_{tripleta['c']}_y_rel"
            if ax in df_combined.columns and ay in df_combined.columns and bx in df_combined.columns and by in df_combined.columns and cx in df_combined.columns and cy in df_combined.columns:
                v1x = df_combined[ax] - df_combined[bx]
                v1y = df_combined[ay] - df_combined[by]
                v2x = df_combined[cx] - df_combined[bx]
                v2y = df_combined[cy] - df_combined[by]
                cross = (v1x * v2y) - (v1y * v2x)
                dot = (v1x * v2x) + (v1y * v2y)
                df_combined[f"{rol}_{tripleta['nombre']}"] = np.abs(np.arctan2(cross, dot))

        # 7. Cálculo de velocidades y aceleraciones (cinemática)
        for kp in keypoints_cinematica_torso_propio:
            x_col = f"{rol}_{kp}_x_rel"
            y_col = f"{rol}_{kp}_y_rel"
            if x_col in df_combined.columns and y_col in df_combined.columns:
                dx = df_combined.groupby("window_id")[x_col].diff()
                dy = df_combined.groupby("window_id")[y_col].diff()
                speed = np.sqrt((dx ** 2) + (dy ** 2))
                ddx = dx.groupby(df_combined["window_id"]).diff()
                ddy = dy.groupby(df_combined["window_id"]).diff()
                accel = np.sqrt((ddx ** 2) + (ddy ** 2))
                df_combined[f"{rol}_{kp}_speed"] = speed
                df_combined[f"{rol}_{kp}_accel"] = accel

    return df_combined

# ¡
# Tests en locals
if __name__ == "__main__":
    print("Ejecutando preparación de datos de prueba local...")
    
    # Carga de datos locales de prueba
    dataBall_df = pd.read_json('./cacheMascReformated/ball_detectionsCarlosMasc.json')#, encoding='utf-16')
    dataPlayersKeypoints_df = pd.read_json('./cacheMascReformated/players_keypoints_detectionsCarlosMasc.json')#, encoding='utf-16')

    # Ejecutamos la función integradora principal
    df_final = preparar_datos_inferencia(dataPlayersKeypoints_df, dataBall_df, step_frames=4)
    
    # Guardamos el archivo X final listo para predecir
    df_final.to_csv('./TestScript.csv', index=False)
    
    print("Dataset final de inferencia generado con shape:", df_final.shape)
    display(df_final.head())
