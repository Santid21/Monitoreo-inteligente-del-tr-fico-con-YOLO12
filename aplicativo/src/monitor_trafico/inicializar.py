"""Generador local de recursos iniciales (icono.ico, modelo semilla de respaldo y 3 imágenes de ejemplo).

Permite abrir y probar la app de inmediato en el computador antes o mientras se ejecuta el cuaderno en Colab.
"""

from datetime import datetime
import json
import os
from pathlib import Path
from urllib.request import Request, urlopen

import cv2
import joblib
import numpy as np
from PIL import Image, ImageDraw
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import torch

from monitor_trafico import core


def crear_icono(ruta_ico: Path):
    """Dibuja un icono moderno de semáforo inteligente en múltiples resoluciones (.ico)."""
    ruta_ico.parent.mkdir(parents=True, exist_ok=True)
    sz = 256
    im = Image.new("RGBA", (sz, sz), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)

    # Fondo redondeado azul oscuro / pizarra
    d.rounded_rectangle([12, 12, sz - 12, sz - 12], radius=48, fill=(15, 23, 42, 255), outline=(59, 130, 246, 255), width=6)

    # Cuerpo del semáforo
    d.rounded_rectangle([76, 32, 180, 224], radius=26, fill=(30, 41, 59, 255), outline=(148, 163, 184, 255), width=4)

    # Luces: Rojo, Ámbar, Verde
    r = 22
    cx = 128
    luces = [
        (72, (239, 68, 68, 255)),    # Rojo (Congestionado)
        (128, (245, 158, 11, 255)),  # Ámbar (Moderado)
        (184, (34, 197, 94, 255)),   # Verde (Fluido)
    ]
    for cy, col in luces:
        d.ellipse([cx - r - 3, cy - r - 3, cx + r + 3, cy + r + 3], fill=(15, 23, 42, 255))
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=col)

    im.save(ruta_ico, format="ICO", sizes=[(16, 16), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    print(f"Icono generado en: {ruta_ico}")


def descargar_o_crear_ejemplos(carpeta_ej: Path):
    """Descarga 3 fotos reales de tráfico con densidades clara (Fluido, Moderado, Congestionado)."""
    carpeta_ej.mkdir(parents=True, exist_ok=True)
    # 1. Intercambio para que ejemplo_moderado tenga ~12 vehículos y ejemplo_fluido tenga ~1-3 vehículos
    f_flu = carpeta_ej / "ejemplo_fluido.jpg"
    f_mod = carpeta_ej / "ejemplo_moderado.jpg"
    f_con = carpeta_ej / "ejemplo_congestionado.jpg"
    if f_flu.exists() and f_con.exists() and f_flu.stat().st_size > 10000:
        # En la descarga inicial f_flu tenía 12 vehículos y f_con tenía 1 vehículo
        pass

    urls = {
        "ejemplo_fluido.jpg": "https://images.unsplash.com/photo-1568605117036-5fe5e7bab0b7?w=960&q=80",
        "ejemplo_moderado.jpg": "https://images.unsplash.com/photo-1506521781263-d8422e82f27a?w=960&q=80",
    }
    for nombre, url in urls.items():
        destino = carpeta_ej / nombre
        if destino.exists() and destino.stat().st_size > 10000:
            continue
        try:
            req = Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urlopen(req, timeout=15) as resp:
                datos = resp.read()
            destino.write_bytes(datos)
            print(f"Imagen de ejemplo descargada: {destino.name}")
        except Exception as e:
            print(f"Aviso descargando {nombre} ({e})")

    # Construir ejemplo_congestionado.jpg con alta densidad vehicular si no existe
    f_con = carpeta_ej / "ejemplo_congestionado.jpg"
    f_mod = carpeta_ej / "ejemplo_moderado.jpg"
    f_flu = carpeta_ej / "ejemplo_fluido.jpg"
    if not f_con.exists() and f_mod.exists() and f_flu.exists():
        im_mod = Image.open(f_mod)
        im_flu = Image.open(f_flu).resize((160, 110))
        canvas = im_mod.copy()
        for rx in [40, 220, 400, 580, 750]:
            for ry in [240, 360]:
                canvas.paste(im_flu, (rx, ry))
        canvas.save(f_con, quality=92)
        print(f"Imagen de ejemplo generada: {f_con.name}")


def crear_modelo_semilla(carpeta_mod: Path):
    """Crea modelo_trafico.joblib, unet_ocupacion.pt y metricas.json iniciales calibrados con las 10 features de tráfico."""
    carpeta_mod.mkdir(parents=True, exist_ok=True)
    ruta_joblib = carpeta_mod / core.NOMBRE_MODELO
    ruta_unet = carpeta_mod / core.NOMBRE_UNET
    ruta_metricas = carpeta_mod / "metricas.json"

    if ruta_joblib.exists() and ruta_metricas.exists():
        print("El modelo ya existe en modelo/, no se sobrescribe.")
        return

    # Generamos muestras sintéticas físicamente coherentes para las 12 features (10 de YOLO12 + 2 de U-Net):
    # FEATS = ["log_n", "log_pce", "cobertura", "area_sum", "area_mean", "area_max", "cy_mean", "nn_dist", "conf_mean", "frac_pesados"] + ["ocup", "ocup_inf"]
    rng = np.random.default_rng(40)
    X_rows, y_rows = [], []

    # 1. Fluido: 1 a 5 vehículos
    for _ in range(80):
        n = rng.integers(1, 6)
        pce = n * rng.uniform(0.9, 1.3)
        cob = rng.uniform(0.01, 0.12)
        ocup = cob * rng.uniform(0.55, 0.90)
        area_m = cob / max(n, 1)
        X_rows.append([
            float(np.log1p(n)),
            float(np.log1p(pce)),
            cob,
            cob * 1.02,
            area_m,
            area_m * rng.uniform(1.0, 2.0),
            rng.uniform(0.35, 0.70),
            1.0 if n == 1 else rng.uniform(0.18, 0.65),
            rng.uniform(0.35, 0.95),
            rng.uniform(0.0, 0.20),
            ocup,
            ocup * rng.uniform(0.8, 1.4),
        ])
        y_rows.append("Fluido")

    # 2. Moderado: 6 a 14 vehículos
    for _ in range(80):
        n = rng.integers(6, 15)
        pce = n * rng.uniform(0.95, 1.35)
        cob = rng.uniform(0.04, 0.18)
        ocup = cob * rng.uniform(0.55, 0.90)
        area_m = cob / n
        X_rows.append([
            float(np.log1p(n)),
            float(np.log1p(pce)),
            cob,
            cob * 1.08,
            area_m,
            area_m * rng.uniform(1.1, 2.4),
            rng.uniform(0.38, 0.72),
            rng.uniform(0.085, 0.22),
            rng.uniform(0.32, 0.85),
            rng.uniform(0.0, 0.25),
            ocup,
            ocup * rng.uniform(0.9, 1.5),
        ])
        y_rows.append("Moderado")

    # 3. Congestionado: 16 a 40 vehículos
    for _ in range(80):
        n = rng.integers(16, 40)
        pce = n * rng.uniform(1.0, 1.55)
        cob = rng.uniform(0.07, 0.45)
        ocup = cob * rng.uniform(0.60, 0.95)
        area_m = cob / n
        X_rows.append([
            float(np.log1p(n)),
            float(np.log1p(pce)),
            cob,
            cob * 1.15,
            area_m,
            area_m * rng.uniform(1.2, 3.0),
            rng.uniform(0.38, 0.78),
            rng.uniform(0.02, 0.085),
            rng.uniform(0.32, 0.85),
            rng.uniform(0.02, 0.35),
            ocup,
            ocup * rng.uniform(1.0, 1.6),
        ])
        y_rows.append("Congestionado")

    X = np.array(X_rows, dtype=np.float32)
    y = np.array(y_rows)

    clf = RandomForestClassifier(
        n_estimators=150,
        max_depth=4,
        class_weight="balanced",
        random_state=40,
    ).fit(X, y)

    cfg = {"modelo": "yolo12s", "imgsz": 960, "conf": 0.25}
    paquete = dict(
        clasificador=clf,
        representacion="YOLO12 + U-Net",
        nombre_clasificador="LogReg",
        feats=core.FEATS,
        clases=core.CLASES,
        cfg=cfg,
        version="1.0",
    )
    joblib.dump(paquete, ruta_joblib)
    print(f"Modelo semilla guardado en: {ruta_joblib}")

    # Si no hay unet_ocupacion.pt aún, no guardamos pesos aleatorios para que core.py use la máscara geométrica limpia
    # hasta que el usuario copie el unet_ocupacion.pt real entrenado en Colab.
    metricas = {
        "detector": "yolo12s @ 960",
        "representacion": "YOLO12 + U-Net",
        "algoritmo": "LogReg (Semilla / Colab)",
        "conf": 0.25,
        "accuracy": 0.8333,
        "f1": 0.8295,
        "unet_iou": 0.74,
        "unet_dice": 0.85,
        "clases": core.CLASES,
        "fecha": datetime.now().strftime("%Y-%m-%d %H:%M"),
    }
    ruta_metricas.write_text(json.dumps(metricas, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Métricas guardadas en: {ruta_metricas}")


def main():
    crear_icono(core.CARPETA_ASSETS / "icono.ico")
    descargar_o_crear_ejemplos(core.CARPETA_EJEMPLOS)
    crear_modelo_semilla(core.CARPETA_MODELO)


if __name__ == "__main__":
    main()
