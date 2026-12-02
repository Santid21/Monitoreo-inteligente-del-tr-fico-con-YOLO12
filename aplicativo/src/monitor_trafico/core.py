"""Motor de Visión Computacional (YOLO12 + U-Net + Clasificador + Decisiones Semafóricas).

No sabe nada de la interfaz gráfica (CustomTkinter).
Funciona igual en desarrollo (uv run app) y dentro del ejecutable de PyInstaller.
"""

from collections import deque
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import warnings

import cv2
import joblib
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import torch
import torch.nn as nn

warnings.filterwarnings("ignore")

# Soporte opcional HEIC (fotos de iPhone)
try:
    import pillow_heif

    pillow_heif.register_heif_opener()
except Exception:
    pass


def carpeta_base() -> Path:
    """Carpeta donde están los recursos (modelo/, assets/).

    - En el ejecutable, PyInstaller los descomprime en sys._MEIPASS.
    - En desarrollo, es la raíz del proyecto (dos carpetas arriba de este archivo).
    """
    if getattr(sys, "frozen", False):
        return Path(sys._MEIPASS)
    return Path(__file__).resolve().parents[2]


CARPETA_MODELO = carpeta_base() / "modelo"
CARPETA_ASSETS = carpeta_base() / "assets"
CARPETA_EJEMPLOS = CARPETA_ASSETS / "ejemplos"

# En el ejecutable instalado en C:\Program Files no hay permiso de escritura,
# así que redirigimos la configuración de Ultralytics y salidas por defecto a %LOCALAPPDATA%\MonitorTrafico
CARPETA_USUARIO = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "MonitorTrafico"
if getattr(sys, "frozen", False):
    CARPETA_USUARIO.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(CARPETA_USUARIO))

# ============================ CONSTANTES DEL PROYECTO ============================
VERSION_SISTEMA = "1.0"
NOMBRE_MODELO = "modelo_trafico.joblib"
NOMBRE_UNET = "unet_ocupacion.pt"

CLASES = ["Fluido", "Moderado", "Congestionado"]
ORDEN = {c: i for i, c in enumerate(CLASES)}
MAX_SIDE = 1280
LADO_MINIMO_PX = 64
UMBRAL_DUDOSA = 0.50
ALERTA_N = 4
EXT = (".jpg", ".jpeg", ".png", ".heic", ".webp", ".bmp")
EXT_VIDEO = (".mp4", ".avi", ".mov", ".mkv", ".webm")

VEH = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
TIPOS_ES = {2: "Auto", 3: "Moto", 5: "Bus", 7: "Camión"}
PCE = {2: 1.0, 3: 0.5, 5: 2.5, 7: 2.0}
COL = {2: (0, 200, 0), 3: (255, 165, 0), 5: (0, 120, 255), 7: (220, 0, 0)}  # RGB por clase COCO
COLOR_ESTADO = {
    "Fluido": (34, 197, 94),
    "Moderado": (245, 158, 11),
    "Congestionado": (239, 68, 68),
}
COLORES = ["blanco", "negro", "gris/plata", "rojo", "naranja", "amarillo", "verde", "azul", "morado"]

PESO_ESTADO = {"Fluido": 1.0, "Moderado": 2.0, "Congestionado": 4.0}
VERDE_UNICO = {"Fluido": 25, "Moderado": 40, "Congestionado": 60}
ACCESOS = ["Norte", "Sur", "Este", "Oeste"]

FEATS = [
    "log_n",
    "log_pce",
    "cobertura",
    "area_sum",
    "area_mean",
    "area_max",
    "cy_mean",
    "nn_dist",
    "conf_mean",
    "frac_pesados",
]
FEATS_SEG = ["ocup", "ocup_inf"]
TAM_SEG = 256
MEDIA_IN, STD_IN = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

MENSAJES = {
    "archivo_inexistente": "No se encontró el archivo. Verifique la ruta.",
    "formato_no_soportado": "Formato no soportado. Use JPG, PNG, HEIC, WEBP o BMP.",
    "imagen_ilegible": "No se pudo leer la imagen: el archivo puede estar dañado.",
    "imagen_muy_pequena": f"La imagen es demasiado pequeña (lado menor < {LADO_MINIMO_PX} px).",
    "imagen_sin_contenido": "La imagen no tiene contenido (es uniforme o está en negro).",
    "sin_vehiculos_detectados": "No se detectó ningún vehículo: no se emite estado. Confirme que sea una vía y revise la imagen.",
    "confianza_baja": "Confianza baja: se sugiere revisión humana antes de actuar.",
}

DEVICE = 0 if torch.cuda.is_available() else "cpu"
DEV_TORCH = "cuda" if torch.cuda.is_available() else "cpu"


# ============================ ARQUITECTURA U-NET (SECCIÓN 4.4) ============================
class DobleConv(nn.Module):
    def __init__(self, c_in, c_out):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.ReLU(inplace=True),
            nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class Bajar(nn.Module):
    def __init__(self, c_in, c_out):
        super().__init__()
        self.net = nn.Sequential(nn.MaxPool2d(2), DobleConv(c_in, c_out))

    def forward(self, x):
        return self.net(x)


class Subir(nn.Module):
    def __init__(self, c_in, c_out, usar_skip=True):
        super().__init__()
        self.usar_skip = usar_skip
        self.up = nn.ConvTranspose2d(c_in, c_in // 2, kernel_size=2, stride=2)
        self.conv = DobleConv(c_in if usar_skip else c_in // 2, c_out)

    def forward(self, x, skip):
        x = self.up(x)
        if self.usar_skip:
            x = torch.cat([skip, x], dim=1)
        return self.conv(x)


class UNet(nn.Module):
    def __init__(self, in_ch=3, n_clases=2, base=32, usar_skips=True):
        super().__init__()
        c = [base, base * 2, base * 4, base * 8, base * 16]
        self.inc = DobleConv(in_ch, c[0])
        self.down1 = Bajar(c[0], c[1])
        self.down2 = Bajar(c[1], c[2])
        self.down3 = Bajar(c[2], c[3])
        self.down4 = Bajar(c[3], c[4])
        self.up1 = Subir(c[4], c[3], usar_skips)
        self.up2 = Subir(c[3], c[2], usar_skips)
        self.up3 = Subir(c[2], c[1], usar_skips)
        self.up4 = Subir(c[1], c[0], usar_skips)
        self.outc = nn.Conv2d(c[0], n_clases, kernel_size=1)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        return self.outc(x)


# ============================ UTILIDADES DE IMAGEN Y FEATURES ============================
def cargar_imagen(path, max_side=MAX_SIDE):
    """Lee con PIL (corrige orientación EXIF), convierte a RGB y reescala si supera max_side."""
    try:
        im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    except Exception:
        return None
    w, h = im.size
    s = max_side / max(w, h)
    if s < 1:
        im = im.resize((int(w * s), int(h * s)), Image.Resampling.LANCZOS)
    return np.array(im)


def validar_entrada(entrada):
    """Acepta una ruta o un arreglo RGB. Devuelve (imagen RGB uint8, None) o (None, código_de_error)."""
    if isinstance(entrada, np.ndarray):
        im = entrada
    else:
        entrada_str = str(entrada)
        if not os.path.exists(entrada_str):
            return None, "archivo_inexistente"
        if not entrada_str.lower().endswith(EXT):
            return None, "formato_no_soportado"
        im = cargar_imagen(entrada_str)
        if im is None:
            return None, "imagen_ilegible"
    if im.ndim != 3 or im.shape[2] != 3:
        return None, "imagen_ilegible"
    if min(im.shape[:2]) < LADO_MINIMO_PX:
        return None, "imagen_muy_pequena"
    if float(im.std()) < 3:
        return None, "imagen_sin_contenido"
    return im, None


def extraer_features(det, shape, conf=0.25, G=(90, 160)):
    """Resume las detecciones de UNA imagen en features normalizados por el tamaño de la imagen."""
    Hh, Ww = shape[:2]
    d = det[det[:, 4] >= conf] if len(det) else np.zeros((0, 6), np.float32)
    n = len(d)
    if n == 0:
        return dict(
            n_veh=0,
            pce=0.0,
            log_n=0.0,
            log_pce=0.0,
            cobertura=0.0,
            area_sum=0.0,
            area_mean=0.0,
            area_max=0.0,
            cy_mean=0.0,
            nn_dist=1.0,
            conf_mean=0.0,
            frac_pesados=0.0,
        )
    x1, y1, x2, y2 = d[:, 0], d[:, 1], d[:, 2], d[:, 3]
    cls = d[:, 5].astype(int)
    areas = np.clip((x2 - x1) * (y2 - y1) / (Ww * Hh), 0, 1)
    pce = float(sum(PCE.get(k, 1.0) for k in cls))
    mask = np.zeros(G, bool)
    for a, b, c, e in zip(x1, y1, x2, y2):
        mask[
            int(max(0, b) / Hh * G[0]) : int(np.ceil(min(Hh, e) / Hh * G[0])),
            int(max(0, a) / Ww * G[1]) : int(np.ceil(min(Ww, c) / Ww * G[1])),
        ] = True
    cx, cy = (x1 + x2) / 2 / Ww, (y1 + y2) / 2 / Hh
    if n > 1:
        P = np.stack([cx * Ww, cy * Hh], 1)
        D = np.linalg.norm(P[:, None] - P[None], axis=-1)
        np.fill_diagonal(D, np.inf)
        nn_d = float(np.mean(D.min(1)) / np.hypot(Ww, Hh))
    else:
        nn_d = 1.0
    return dict(
        n_veh=n,
        pce=pce,
        log_n=float(np.log1p(n)),
        log_pce=float(np.log1p(pce)),
        cobertura=float(mask.mean()),
        area_sum=float(areas.sum()),
        area_mean=float(areas.mean()),
        area_max=float(areas.max()),
        cy_mean=float(cy.mean()),
        nn_dist=nn_d,
        conf_mean=float(d[:, 4].mean()),
        frac_pesados=float(np.isin(cls, [5, 7]).mean()),
    )


def preparar_x(imgs_rgb):
    return np.stack([cv2.resize(im, (TAM_SEG, TAM_SEG), interpolation=cv2.INTER_AREA) for im in imgs_rgb])


def a_tensor(xu8):
    x = torch.from_numpy(np.ascontiguousarray(xu8)).permute(0, 3, 1, 2).float() / 255
    return (x - torch.tensor(MEDIA_IN).view(1, 3, 1, 1)) / torch.tensor(STD_IN).view(1, 3, 1, 1)


@torch.no_grad()
def predecir_unet(modelo, xu8, lote=16):
    modelo.eval()
    out = []
    for i in range(0, len(xu8), lote):
        out.append(modelo(a_tensor(xu8[i : i + lote]).to(DEV_TORCH)).softmax(1)[:, 1].cpu().numpy())
    return np.concatenate(out)


def mascara_cajas_fallback(det, shape, conf=0.25):
    """Si no hay pesos de U-Net en disco, aproxima el mapa de ocupación con las cajas detectadas."""
    Hh, Ww = shape[:2]
    m = np.zeros((TAM_SEG, TAM_SEG), np.float32)
    for x1, y1, x2, y2, c, _ in det[:, :6]:
        if c >= conf:
            y_a = max(0, int(y1 / Hh * TAM_SEG))
            y_b = min(TAM_SEG, int(np.ceil(y2 / Hh * TAM_SEG)))
            x_a = max(0, int(x1 / Ww * TAM_SEG))
            x_b = min(TAM_SEG, int(np.ceil(x2 / Ww * TAM_SEG)))
            m[y_a:y_b, x_a:x_b] = 0.85
    return m


# ============================ MODELOS CACHEADOS EN MEMORIA ============================
_yolo_cache = {}
_unet_model = None
_cnn_model = None
_cnn_tf = None
_sistema = None
_paquete_info = None


def get_yolo(nombre: str):
    if nombre not in _yolo_cache:
        from ultralytics import YOLO

        ruta_local = CARPETA_MODELO / f"{nombre}.pt"
        if ruta_local.exists():
            _yolo_cache[nombre] = YOLO(str(ruta_local))
        else:
            _yolo_cache[nombre] = YOLO(f"{nombre}.pt")
    return _yolo_cache[nombre]


def _res_a_det(r):
    b = r.boxes
    if b is None or len(b) == 0:
        return np.zeros((0, 6), np.float32), None
    det = np.hstack(
        [
            b.xyxy.cpu().numpy(),
            b.conf.cpu().numpy()[:, None],
            b.cls.cpu().numpy()[:, None],
        ]
    ).astype(np.float32)
    ids = b.id.cpu().numpy().astype(int) if getattr(b, "id", None) is not None else None
    return det, ids


def cargar_unet():
    """Carga la U-Net entrenada desde modelo/unet_ocupacion.pt (detecta base y skips del state_dict)."""
    global _unet_model
    if _unet_model is not None:
        return _unet_model
    ruta = CARPETA_MODELO / NOMBRE_UNET
    if not ruta.exists():
        return None
    try:
        sd = torch.load(ruta, map_location=DEV_TORCH, weights_only=True)
    except TypeError:
        sd = torch.load(ruta, map_location=DEV_TORCH)
    # Detectar automáticamente hiperparámetros (base=32 o 16, usar_skips=True o False)
    base = int(sd["inc.net.0.weight"].shape[0])
    up1_in = int(sd["up1.conv.net.0.weight"].shape[1])
    usar_skips = up1_in == (base * 16)
    modelo = UNet(n_clases=2, base=base, usar_skips=usar_skips).to(DEV_TORCH)
    modelo.load_state_dict(sd)
    modelo.eval()
    _unet_model = modelo
    return _unet_model


def embeber_cnn(imgs_rgb, lote=16):
    """Extrae embeddings de 512 dimensiones con ResNet18 si la representación usa CNN."""
    global _cnn_model, _cnn_tf
    if _cnn_model is None:
        from torchvision import models, transforms

        _cnn_model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        _cnn_model.fc = torch.nn.Identity()
        _cnn_model = _cnn_model.eval().to(DEV_TORCH)
        _cnn_tf = transforms.Compose(
            [
                transforms.ToPILImage(),
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(MEDIA_IN, STD_IN),
            ]
        )
    out = []
    with torch.no_grad():
        for i in range(0, len(imgs_rgb), lote):
            x = torch.stack([_cnn_tf(np.ascontiguousarray(im)) for im in imgs_rgb[i : i + lote]]).to(DEV_TORCH)
            out.append(_cnn_model(x).cpu().numpy())
    return np.vstack(out)


def mapa_ocupacion_unet(img_rgb, det=None, conf=0.25):
    """Devuelve (mapa_prob_256x256, ocup_total, ocup_mitad_inferior)."""
    unet = cargar_unet()
    if unet is not None:
        prob = predecir_unet(unet, preparar_x([img_rgb]))[0]
        mask = prob > 0.5
        return prob, float(mask.mean()), float(mask[TAM_SEG // 2 :].mean())
    # Fallback si aún no está unet_ocupacion.pt
    if det is not None:
        prob = mascara_cajas_fallback(det, img_rgb.shape, conf)
        mask = prob > 0.5
        return prob, float(mask.mean()), float(mask[TAM_SEG // 2 :].mean())
    return np.zeros((TAM_SEG, TAM_SEG), np.float32), 0.0, 0.0


# ============================ CLASE SISTEMA TRAFICO (SECCIÓN 6) ============================
class SistemaTrafico:
    def __init__(self, modelo, imgsz, conf, clf, representacion="YOLO12", feats=None, clases=None):
        self.nombre = modelo
        self.imgsz = int(imgsz)
        self.conf = float(conf)
        self.clf = clf
        self.representacion = representacion
        self.feats = list(feats) if feats is not None else list(FEATS)
        self.clases = list(clases) if clases is not None else list(CLASES)
        self.model = get_yolo(modelo)
        self.cols = list(clf.classes_)

    def detectar(self, img_rgb, tracking=False):
        bgr = img_rgb[:, :, ::-1]
        kw = dict(imgsz=self.imgsz, conf=0.05, iou=0.6, classes=list(VEH), device=DEVICE, verbose=False)
        if tracking:
            try:
                return _res_a_det(self.model.track(bgr, persist=True, tracker="bytetrack.yaml", **kw)[0])
            except Exception:
                pass
        return _res_a_det(self.model.predict(bgr, **kw)[0])

    def vector(self, det, img_rgb, ocup=(0.0, 0.0)):
        f = extraer_features(det, img_rgb.shape, self.conf)
        fy = np.array([f[c] for c in self.feats])[None]
        if self.representacion == "YOLO12":
            return f, fy
        if self.representacion == "YOLO12 + U-Net":
            return f, np.hstack([fy, [list(ocup)]])
        e = embeber_cnn([img_rgb])
        return f, (e if self.representacion == "CNN ResNet18" else np.hstack([fy, e]))

    def analizar_det(self, det, img_rgb):
        mapa_prob, ocup_tot, ocup_inf = mapa_ocupacion_unet(img_rgb, det=det, conf=self.conf)
        f, x = self.vector(det, img_rgb, (ocup_tot, ocup_inf))
        # Si el clasificador espera diferente número de columnas, ajustamos con seguridad
        n_esperado = getattr(self.clf, "n_features_in_", x.shape[1])
        if x.shape[1] != n_esperado:
            if n_esperado == len(self.feats):
                x = np.array([f[c] for c in self.feats])[None]
            elif n_esperado == len(self.feats) + 2:
                x = np.hstack([np.array([f[c] for c in self.feats])[None], [[ocup_tot, ocup_inf]]])
        p = self.clf.predict_proba(x)[0]
        probs = np.array([p[self.cols.index(c)] for c in self.clases])
        return dict(
            estado=self.clases[int(probs.argmax())],
            probs=probs,
            n_veh=f["n_veh"],
            pce=f["pce"],
            cobertura=f["cobertura"],
            ocup=ocup_tot,
            ocup_inf=ocup_inf,
            mapa_unet=mapa_prob,
            features=f,
        )

    def analizar(self, img_rgb):
        det, _ = self.detectar(img_rgb)
        r = self.analizar_det(det, img_rgb)
        r["det"] = det
        return r


# ============================ CARGA DEL MODELO Y MÉTRICAS ============================
def cargar_modelo() -> SistemaTrafico:
    """Carga modelo_trafico.joblib, unet_ocupacion.pt y YOLO12 una sola vez."""
    global _sistema, _paquete_info
    if _sistema is None:
        ruta = CARPETA_MODELO / NOMBRE_MODELO
        if not ruta.exists():
            raise FileNotFoundError(
                f"No encontré {ruta}. Ejecuta el cuaderno en Colab o el generador local para exportar el modelo."
            )
        paquete = joblib.load(ruta)
        _paquete_info = paquete
        cfg = paquete.get("cfg", {"modelo": "yolo12s", "imgsz": 960, "conf": 0.25})
        cargar_unet()
        _sistema = SistemaTrafico(
            modelo=cfg["modelo"],
            imgsz=cfg["imgsz"],
            conf=cfg["conf"],
            clf=paquete["clasificador"],
            representacion=paquete.get("representacion", "YOLO12"),
            feats=paquete.get("feats", FEATS),
            clases=paquete.get("clases", CLASES),
        )
    return _sistema


def leer_metricas() -> dict:
    ruta = CARPETA_MODELO / "metricas.json"
    if ruta.exists():
        try:
            return json.loads(ruta.read_text(encoding="utf-8"))
        except Exception:
            pass
    # Si no existe metricas.json pero sí modelo_trafico.joblib, leemos metadatos básicos
    ruta_mod = CARPETA_MODELO / NOMBRE_MODELO
    if ruta_mod.exists():
        try:
            p = joblib.load(ruta_mod)
            cfg = p.get("cfg", {})
            return {
                "detector": f"{cfg.get('modelo', 'yolo12s')} @ {cfg.get('imgsz', 960)}",
                "representacion": p.get("representacion", "YOLO12 + U-Net"),
                "algoritmo": p.get("nombre_clasificador", "LogReg"),
                "conf": cfg.get("conf", 0.25),
            }
        except Exception:
            pass
    return {}


# ============================ CONTRATO DE SALIDA: analizar_a_json (SECCIÓN 6.0) ============================
def analizar_a_json(entrada, umbral_dudoso=None):
    """ÚNICA puerta de entrada del sistema: valida, infiere y devuelve un diccionario serializable a JSON."""
    t0 = time.perf_counter()
    umbral = UMBRAL_DUDOSA if umbral_dudoso is None else float(umbral_dudoso)
    im, err = validar_entrada(entrada)
    if err:
        return {"ok": False, "version": VERSION_SISTEMA, "error": err, "mensaje": MENSAJES[err]}

    sistema = cargar_modelo()
    r = sistema.analizar(im)
    det = r["det"][r["det"][:, 4] >= sistema.conf]
    probs = r["probs"]
    conf = float(probs.max())
    motivo = "sin_vehiculos_detectados" if r["n_veh"] == 0 else ("confianza_baja" if conf < umbral else None)
    estado = None if r["n_veh"] == 0 else r["estado"]

    return {
        "ok": True,
        "version": VERSION_SISTEMA,
        "imagen": {"alto": int(im.shape[0]), "ancho": int(im.shape[1])},
        "estado": estado,
        "confianza": round(conf, 3),
        "probabilidades": {c: round(float(p), 3) for c, p in zip(CLASES, probs)},
        "n_vehiculos": int(r["n_veh"]),
        "pce": round(float(r["pce"]), 1),
        "cobertura": round(float(r["cobertura"]), 3),
        "ocupacion": round(float(r["ocup"]), 3),
        "ocupacion_inferior": round(float(r.get("ocup_inf", 0.0)), 3),
        "detecciones": [
            {
                "caja_xyxy": [round(float(v), 1) for v in fila[:4]],
                "clase": VEH[int(fila[5])],
                "tipo_es": TIPOS_ES.get(int(fila[5]), "Otro"),
                "color": color_vehiculo(im, fila[:4]),
                "confianza": round(float(fila[4]), 3),
            }
            for fila in det
        ],
        "requiere_revision": motivo is not None,
        "motivo_revision": motivo,
        "mensaje": MENSAJES.get(motivo, "Resultado aceptado."),
        "verde_recomendado_s": None if estado is None else VERDE_UNICO[estado],
        "latencia_ms": round(1000 * (time.perf_counter() - t0), 1),
    }


def analizar_completo(entrada, umbral_dudoso=None):
    """Ejecuta analizar_a_json y además devuelve la imagen RGB, cajas crudas y máscara U-Net para visualización en la UI."""
    t0 = time.perf_counter()
    umbral = UMBRAL_DUDOSA if umbral_dudoso is None else float(umbral_dudoso)
    im, err = validar_entrada(entrada)
    if err:
        return (
            {"ok": False, "version": VERSION_SISTEMA, "error": err, "mensaje": MENSAJES[err]},
            None,
            None,
            None,
        )

    sistema = cargar_modelo()
    r = sistema.analizar(im)
    det_filtrada = r["det"][r["det"][:, 4] >= sistema.conf]
    probs = r["probs"]
    conf = float(probs.max())
    motivo = "sin_vehiculos_detectados" if r["n_veh"] == 0 else ("confianza_baja" if conf < umbral else None)
    estado = None if r["n_veh"] == 0 else r["estado"]

    colores_det = [color_vehiculo(im, fila[:4]) for fila in det_filtrada]
    tipos_det = [TIPOS_ES.get(int(fila[5]), "Otro") for fila in det_filtrada]

    salida_json = {
        "ok": True,
        "version": VERSION_SISTEMA,
        "imagen": {"alto": int(im.shape[0]), "ancho": int(im.shape[1])},
        "estado": estado,
        "estado_estimado": r["estado"],
        "confianza": round(conf, 3),
        "probabilidades": {c: round(float(p), 3) for c, p in zip(CLASES, probs)},
        "n_vehiculos": int(r["n_veh"]),
        "pce": round(float(r["pce"]), 1),
        "cobertura": round(float(r["cobertura"]), 3),
        "ocupacion": round(float(r["ocup"]), 3),
        "ocupacion_inferior": round(float(r.get("ocup_inf", 0.0)), 3),
        "detecciones": [
            {
                "caja_xyxy": [round(float(v), 1) for v in fila[:4]],
                "clase": VEH[int(fila[5])],
                "tipo_es": t_es,
                "color": col_v,
                "confianza": round(float(fila[4]), 3),
            }
            for fila, t_es, col_v in zip(det_filtrada, tipos_det, colores_det)
        ],
        "requiere_revision": motivo is not None,
        "motivo_revision": motivo,
        "mensaje": MENSAJES.get(motivo, "Resultado aceptado."),
        "verde_recomendado_s": None if estado is None else VERDE_UNICO[estado],
        "latencia_ms": round(1000 * (time.perf_counter() - t0), 1),
    }

    datos_explorador = {
        "im": im,
        "det": det_filtrada,
        "tipos": tipos_det,
        "colores": colores_det,
        "mapa_unet": r["mapa_unet"],
    }
    return salida_json, im, r["det"], datos_explorador


# ============================ DIBUJO, COLORES HSV Y EXPLORADOR (SECCIÓN 9) ============================
def dibujar(im, det, conf=0.25):
    out = im.copy()
    g = max(2, im.shape[1] // 400)
    for x1, y1, x2, y2, c, k in det:
        if c >= conf:
            cv2.rectangle(out, (int(x1), int(y1)), (int(x2), int(y2)), COL.get(int(k), (255, 255, 0)), g)
    return out


def color_vehiculo(im, caja):
    """Color dominante del vehículo (HSV) en la zona central de la caja."""
    x1, y1, x2, y2 = [int(v) for v in caja]
    w, h = x2 - x1, y2 - y1
    crop = im[
        max(y1 + int(h * 0.25), 0) : max(y2 - int(h * 0.15), 1),
        max(x1 + int(w * 0.2), 0) : max(x2 - int(w * 0.2), 1),
    ]
    if crop.size == 0 or min(crop.shape[:2]) < 3:
        return "gris/plata"
    H, S, V = cv2.cvtColor(np.ascontiguousarray(crop), cv2.COLOR_RGB2HSV).reshape(-1, 3).astype(float).T
    cat = np.full(len(H), "gris/plata", dtype=object)
    cat[(S < 45) & (V > 185)] = "blanco"
    cat[V < 60] = "negro"
    cro = (S >= 70) & (V >= 60)
    cat[cro & ((H < 10) | (H >= 170))] = "rojo"
    cat[cro & (H >= 10) & (H < 20)] = "naranja"
    cat[cro & (H >= 20) & (H < 35)] = "amarillo"
    cat[cro & (H >= 35) & (H < 85)] = "verde"
    cat[cro & (H >= 85) & (H < 130)] = "azul"
    cat[cro & (H >= 130) & (H < 170)] = "morado"
    nombres, cuentas = np.unique(cat, return_counts=True)
    return str(nombres[np.argmax(cuentas)])


def renderizar_vista(datos_explorador, tipo="Todos", color="Todos", modo_vista="cajas"):
    """Genera la imagen RGB anotada según el filtro de vehículo, color y modo ('cajas', 'unet', 'ambos')."""
    im = datos_explorador["im"]
    det = datos_explorador["det"]
    tipos = datos_explorador["tipos"]
    colores = datos_explorador["colores"]
    mapa_unet = datos_explorador["mapa_unet"]

    out = im.copy()

    # Superponer máscara de ocupación U-Net si se solicita
    if modo_vista in ("unet", "ambos") and mapa_unet is not None:
        mask_full = cv2.resize((mapa_unet > 0.5).astype(np.uint8), (im.shape[1], im.shape[0]), interpolation=cv2.INTER_NEAREST)
        capa_naranja = np.zeros_like(out)
        capa_naranja[:, :] = (255, 110, 20)  # Naranja cálido estilo cmap='autumn'
        idx_m = mask_full > 0
        out[idx_m] = (0.45 * out[idx_m] + 0.55 * capa_naranja[idx_m]).astype(np.uint8)

    ok = [
        (tipo == "Todos" or t == tipo) and (color == "Todos" or c == color)
        for t, c in zip(tipos, colores)
    ]

    if modo_vista in ("cajas", "ambos"):
        g = max(2, im.shape[1] // 400)
        escala_txt = max(0.48, im.shape[1] / 1550)
        grosor_txt = max(1, g - 1)
        for (x1, y1, x2, y2, cf, k), t, c, v in zip(det, tipos, colores, ok):
            if not v:
                continue
            col = COL.get(int(k), (255, 255, 0))
            cv2.rectangle(out, (int(x1), int(y1)), (int(x2), int(y2)), col, g)
            etiqueta = f"{t} {c} ({cf:.0%})"
            (tw, th), _ = cv2.getTextSize(etiqueta, cv2.FONT_HERSHEY_SIMPLEX, escala_txt, grosor_txt)
            y_txt = max(int(y1) - 6, th + 6)
            cv2.rectangle(out, (int(x1), y_txt - th - 4), (int(x1) + tw + 6, y_txt + 3), (20, 20, 20), -1)
            cv2.putText(
                out,
                etiqueta,
                (int(x1) + 3, y_txt - 1),
                cv2.FONT_HERSHEY_SIMPLEX,
                escala_txt,
                col,
                grosor_txt,
                cv2.LINE_AA,
            )

    # Tabla resumen de conteo por tipo y color
    if len(det):
        tab = pd.crosstab(
            pd.Categorical(tipos, list(TIPOS_ES.values())),
            pd.Categorical(colores, COLORES),
            dropna=False,
        )
        tab = tab.loc[:, (tab.sum() > 0)]
        tab = tab.loc[(tab.sum(axis=1) > 0)]
    else:
        tab = pd.DataFrame()

    return out, sum(ok), len(det), tab


# ============================ REPARTO DE VERDE E INTERSECCIÓN (SECCIÓN 6.1) ============================
def asignar_verde(estados, ciclo=120, perdido=4, gmin=10):
    """Reparte el verde efectivo del ciclo entre accesos según el peso del estado de cada uno."""
    n = len(estados)
    efectivo = ciclo - perdido * n
    w = np.array([PESO_ESTADO.get(e, 1.0) for e in estados], float)
    return gmin + (efectivo - gmin * n) * w / w.sum()


# ============================ PROCESAMIENTO DE VIDEO Y CARPETA (SECCIÓN 6.3 Y 6.4) ============================
def ajustar_lienzo(im, W=960, Hh=540):
    s = min(W / im.shape[1], Hh / im.shape[0])
    r = cv2.resize(im, (int(im.shape[1] * s), int(im.shape[0] * s)))
    lienzo = np.zeros((Hh, W, 3), np.uint8)
    y0, x0 = (Hh - r.shape[0]) // 2, (W - r.shape[1]) // 2
    lienzo[y0 : y0 + r.shape[0], x0 : x0 + r.shape[1]] = r
    return lienzo


def anotar_frame_video(fr, det, conf, estado, resumen, verde, alerta):
    out = dibujar(fr, det, conf)
    c = COLOR_ESTADO.get(estado, (180, 180, 180))
    cv2.rectangle(out, (0, 0), (out.shape[1], 78), (20, 20, 20), -1)
    cv2.rectangle(out, (0, 0), (14, 78), c, -1)
    cv2.putText(out, f"Estado: {estado}", (28, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, c, 2, cv2.LINE_AA)
    cv2.putText(out, resumen, (28, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (230, 230, 230), 1, cv2.LINE_AA)
    cv2.putText(
        out,
        f"Verde recomendado: {verde} s",
        (out.shape[1] - 330, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    if alerta:
        cv2.putText(
            out,
            "ALERTA: CONGESTION PERSISTENTE",
            (out.shape[1] - 450, 62),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 80, 80),
            2,
            cv2.LINE_AA,
        )
    return out


def procesar_video(
    ruta_entrada,
    ruta_salida_video=None,
    ruta_salida_csv=None,
    stride=5,
    ventana=5,
    max_seg=60,
    tracking=True,
    al_progreso=None,
    detener_flag=None,
):
    """Procesa un video MP4 muestreando cada `stride` cuadros, con ByteTrack, suavizado temporal y alertas."""
    sistema = cargar_modelo()
    carpeta_out = Path(ruta_entrada).parent
    if ruta_salida_video is None:
        ruta_salida_video = str(carpeta_out / f"{Path(ruta_entrada).stem}_anotado.mp4")
    if ruta_salida_csv is None:
        ruta_salida_csv = str(carpeta_out / f"{Path(ruta_entrada).stem}_registro.csv")

    cap = cv2.VideoCapture(str(ruta_entrada))
    fps = cap.get(cv2.CAP_PROP_FPS) or 10.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    max_frames = int(min(total_frames if total_frames > 0 else fps * max_seg, fps * max_seg))

    escritor = cv2.VideoWriter(str(ruta_salida_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (960, 540))
    hist, ids_unicos, registro, seguidos, k = deque(maxlen=ventana), set(), [], 0, 0
    ultimo = None
    ultima_fila = None

    while cap.isOpened() and (k / fps) <= max_seg:
        if detener_flag is not None and detener_flag():
            break
        ok, bgr = cap.read()
        if not ok:
            break
        fr = ajustar_lienzo(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        if k % stride == 0:
            det, ids = sistema.detectar(fr, tracking=tracking)
            a = sistema.analizar_det(det, fr)
            hist.append(a["probs"])
            probs_s = np.mean(hist, axis=0)
            estado = CLASES[int(probs_s.argmax())]
            seguidos = seguidos + 1 if estado == "Congestionado" else 0
            if ids is not None and len(det):
                ids_unicos |= set(ids[det[:, 4] >= sistema.conf].tolist())
            alerta = seguidos >= ALERTA_N
            ultima_fila = dict(
                t_s=round(k / fps, 2),
                n_veh=int(a["n_veh"]),
                pce=round(float(a["pce"]), 1),
                ocupacion=round(float(a["ocup"]), 3),
                estado_instantaneo=a["estado"],
                estado=estado,
                verde_recomendado_s=VERDE_UNICO[estado],
                alerta=int(alerta),
                vehiculos_unicos_acum=len(ids_unicos),
            )
            registro.append(ultima_fila)
            resumen_txt = (
                f"vehiculos: {a['n_veh']}  PCE: {a['pce']:.1f}  ocupacion: {a['ocup']:.0%}  unicos: {len(ids_unicos)}"
            )
            ultimo = (det, estado, resumen_txt, VERDE_UNICO[estado], alerta)

        if ultimo:
            fr = anotar_frame_video(fr, ultimo[0], sistema.conf, *ultimo[1:])
        escritor.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
        k += 1

        if al_progreso and (k % stride == 1 or k == max_frames):
            progreso = min(1.0, k / max(max_frames, 1))
            al_progreso(progreso, fr, ultima_fila)

    cap.release()
    escritor.release()

    df_log = pd.DataFrame(registro)
    if len(df_log):
        df_log.to_csv(ruta_salida_csv, index=False)

    return df_log, str(ruta_salida_video), str(ruta_salida_csv)


def clasificar_carpeta(lista_rutas, salida_csv=None, organizar_en=None, al_progreso=None):
    """Clasifica automáticamente un lote de imágenes y genera el CSV de auditoría (Sección 6.4)."""
    sistema = cargar_modelo()
    filas = []
    total = len(lista_rutas)
    for idx, p in enumerate(lista_rutas, start=1):
        s = analizar_a_json(p)
        if not s["ok"]:
            filas.append(
                dict(
                    archivo=os.path.basename(p),
                    ok=False,
                    estado=None,
                    confianza=0.0,
                    p_Fluido=0.0,
                    p_Moderado=0.0,
                    p_Congestionado=0.0,
                    n_veh=0,
                    pce=0.0,
                    cobertura=0.0,
                    ocupacion=0.0,
                    verde_recomendado_s=None,
                    requiere_revision=True,
                    mensaje=s["mensaje"],
                )
            )
        else:
            est = s["estado"]
            probs = s["probabilidades"]
            filas.append(
                dict(
                    archivo=os.path.basename(p),
                    ok=True,
                    estado=est,
                    confianza=s["confianza"],
                    p_Fluido=probs.get("Fluido", 0.0),
                    p_Moderado=probs.get("Moderado", 0.0),
                    p_Congestionado=probs.get("Congestionado", 0.0),
                    n_veh=s["n_vehiculos"],
                    pce=s["pce"],
                    cobertura=s["cobertura"],
                    ocupacion=s["ocupacion"],
                    verde_recomendado_s=s["verde_recomendado_s"],
                    requiere_revision=s["requiere_revision"],
                    mensaje=s["mensaje"],
                )
            )
            if organizar_en and est in CLASES:
                dest_dir = os.path.join(organizar_en, est)
                os.makedirs(dest_dir, exist_ok=True)
                shutil.copy2(p, os.path.join(dest_dir, os.path.basename(p)))
        if al_progreso:
            al_progreso(idx / max(total, 1), idx, total)

    df = pd.DataFrame(filas)
    if salida_csv:
        df.to_csv(salida_csv, index=False)
    return df
