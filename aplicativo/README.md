# 🚦 De YOLO12 y U-Net a instalador de Windows: Monitor Inteligente de Tráfico

Entrenamos y evaluamos un pipeline completo de Visión Computacional (**YOLO12 + U-Net + Clasificador**) en Google Colab, exportamos los artefactos y los integramos en una **app de escritorio profesional** hecha con **CustomTkinter**. Finalmente la empaquetamos en un `.exe` con **PyInstaller** y en un instalador `Setup.exe` con **Inno Setup**.

```text
cuaderno (Colab) ──► modelo_trafico.joblib + unet_ocupacion.pt ──► app (CustomTkinter) ──► .exe (PyInstaller) ──► Setup.exe (Inno Setup)
```

> 💡 **Arquitectura desacoplada:** el motor de visión computacional (`core.py`) está completamente separado de la interfaz (`app.py`).
> La app consume `analizar_a_json()`, `renderizar_vista()`, `asignar_verde()` y `procesar_video()` cumpliendo el contrato de integración de la Sección 6.0 de la rúbrica.

---

## 📁 Estructura del Aplicativo

```text
aplicativo/
├── pyproject.toml                   ← configuración del paquete y comando `uv run app`
├── requirements.txt                 ← dependencias del proyecto
├── MonitorTrafico.spec              ← receta de PyInstaller (modo carpeta onedir)
├── construir.ps1                    ← automatiza PyInstaller + Inno Setup
├── license.txt                      ← licencia MIT UAO
├── assets/
│   ├── icono.ico                    ← icono de semáforo para ventana, .exe e instalador
│   └── ejemplos/                    ← imágenes de prueba rápida (Fluido, Moderado, Congestionado)
├── modelo/
│   ├── modelo_trafico.joblib        ← clasificador + configuración exportada del cuaderno
│   ├── unet_ocupacion.pt            ← pesos de la red de segmentación semántica U-Net
│   └── metricas.json                ← métricas de prueba mostradas en la tarjeta lateral
├── instalador/
│   └── MonitorTrafico.iss           ← receta de Inno Setup
└── src/monitor_trafico/
    ├── __init__.py
    ├── core.py                      ← motor YOLO12 + U-Net + clasificador + contrato JSON
    └── app.py                       ← interfaz gráfica en CustomTkinter
```

---

## 🚀 Cómo ejecutar la aplicación

### 1. Sincronizar el entorno e iniciar la app
Abre PowerShell dentro de `E:\proyectoFinalVisionComputacional\aplicativo` y ejecuta:

```powershell
uv sync
uv run app
```

### 2. Actualizar con los modelos exportados desde Google Colab
Cuando ejecutes el notebook `Proyecto_Final_YOLO12_Trafico_S7_v4.ipynb` en Google Colab:
1. La última celda empaquetará y descargará automáticamente `paquete_modelo_aplicativo.zip`.
2. Descomprime su contenido:
   * Copia `modelo_trafico.joblib`, `unet_ocupacion.pt` y `metricas.json` dentro de `aplicativo/modelo/`.
   * (Opcional) Si el zip incluye las 3 fotos de ejemplo reales (`ejemplo_fluido.jpg`, `ejemplo_moderado.jpg`, `ejemplo_congestionado.jpg`), cópialas dentro de `aplicativo/assets/ejemplos/`.

### 3. Crear el ejecutable `.exe` y el instalador `Setup.exe` (Opcional)

```powershell
powershell -ExecutionPolicy Bypass -File construir.ps1
```
