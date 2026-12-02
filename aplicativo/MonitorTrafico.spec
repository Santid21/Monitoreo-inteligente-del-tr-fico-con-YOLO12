# Receta de PyInstaller para crear el ejecutable de la app.
#
# Uso (desde la raíz del proyecto):   uv run pyinstaller MonitorTrafico.spec --noconfirm
# Resultado:                          dist/MonitorTrafico/MonitorTrafico.exe
#
# Usamos el modo "carpeta" (onedir) y no --onefile: con PyTorch y Ultralytics el .exe único
# tarda mucho en abrir porque cada vez descomprime cientos de MB. Inno Setup
# luego empaqueta toda la carpeta en un solo instalador.

from pathlib import Path

from PyInstaller.utils.hooks import collect_all, collect_data_files, copy_metadata

NOMBRE = "MonitorTrafico"
ICONO = Path("assets/icono.ico")

# Archivos que el ejecutable necesita: el modelo entrenado (joblib, U-Net, YOLO12, metricas.json) y los assets
datas = [("modelo", "modelo"), ("assets", "assets")]
if not ICONO.exists():
    print(f"\n⚠️  No encontré {ICONO}: el ejecutable quedará con el icono por defecto.\n")

binaries = []
hiddenimports = []

for paquete in ["ultralytics", "customtkinter"]:
    d, b, h = collect_all(paquete)
    datas += d
    binaries += b
    hiddenimports += h

datas += collect_data_files("customtkinter")

for paquete in ["ultralytics", "torch", "torchvision", "scikit-learn", "pandas", "numpy", "joblib", "pillow"]:
    try:
        datas += copy_metadata(paquete)
    except Exception:
        pass

a = Analysis(
    ["src/monitor_trafico/app.py"],
    pathex=["src"],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    excludes=["ipykernel", "jupyter_client", "notebook", "jupyterlab"],
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name=NOMBRE,
    console=False,  # sin ventana negra de consola (equivale a --windowed)
    icon=str(ICONO) if ICONO.exists() else None,
)

coll = COLLECT(exe, a.binaries, a.datas, name=NOMBRE)

import sys  # noqa: E402

if sys.platform == "darwin":
    app = BUNDLE(coll, name=f"{NOMBRE}.app", bundle_identifier="co.edu.uao.monitortrafico")
