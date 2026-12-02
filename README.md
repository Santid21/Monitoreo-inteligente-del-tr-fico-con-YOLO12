# Monitoreo inteligente del tráfico con YOLO12

Proyecto final · Visión Computacional con Deep Learning · Universidad Autónoma de Occidente · 2026-2

**Integrantes:** Santiago Duque Valencia · Wilson Navia · Juan David Velasco
**Profesor:** Nicolas Llanos Neuta

## Descripción

Sistema que clasifica el estado del tráfico en **Fluido**, **Moderado** o **Congestionado** a partir de una imagen o un video, y lo usa para repartir el tiempo de verde de un semáforo y emitir alertas por congestión persistente. Si no hay vehículos o la confianza es baja, marca **«requiere revisión»** en lugar de inventar un estado.

**Cómo funciona:**

1. **YOLO12** (`yolo12l` a 960 px) detecta los vehículos.
2. De las detecciones salen variables con sentido físico: conteo, PCE (equivalente de auto), cobertura y distancia entre vehículos.
3. Una **U-Net** mide la ocupación real de la vía.
4. Una **regresión logística** decide el estado y su confianza.

## Resultados (conjunto de prueba)

| Métrica | Valor |
|---|---|
| Exactitud del clasificador | 83.2 % (F1 macro 0.841) |
| Errores graves (Fluido ↔ Congestionado) | 0.5 % |
| Baseline BoVW + SVM (Laboratorio 1) | 71.6 % |
| Error del reparto de verde (2000 intersecciones simuladas) | 9.30 → 3.57 puntos (−61.6 %) |

YOLO12 (F1 0.858, 10 FPS) es equivalente en exactitud a Faster R-CNN (0.836) y Mask R-CNN (0.845), pero más rápido. La U-Net llega a IoU 0.699 y Dice 0.823 frente a pseudomáscaras de Mask R-CNN (métricas optimistas).

## Dataset

692 imágenes en tres clases: Fluido (283), Moderado (262) y Congestionado (147). Incluye fotos propias e imágenes libres de derechos (Unsplash y Wikipedia).

**Descargarlo:** [Dataset en Google Drive](https://drive.google.com/drive/folders/1XP1eai5JUqJllAMED-Op-HaGCkpagMed?usp=drive_link)

## Contenido

- `Proyecto_Final_YOLO12_Trafico_S7_v5.ipynb`: notebook completo.
- `modelos/`: clasificador (`modelo_trafico.joblib`) y U-Net (`unet_ocupacion.pt`).

## Cómo ejecutar el notebook

1. Abrir el notebook en Google Colab con GPU (T4).
2. Descargar el dataset y ajustar la ruta en la sección 1.
3. Ejecutar las celdas en orden. Si Colab se reinicia, poner `RECUPERAR_DESDE_DRIVE = True`.

## Aplicativo de escritorio

Aplicativo en Python con **[LIBRERÍA]** que muestra el estado del tráfico, la confianza, el número de vehículos y el verde recomendado.

**Descargarlo:** [Aplicativo de escritorio]([ENLACE_APLICATIVO])

**Ejecutarlo:** `pip install -r requirements.txt` y luego `python [ARCHIVO_PRINCIPAL].py`

## Limitaciones y trabajo futuro

- **Limitaciones:** etiquetas por imagen (no por carril), sin tiempos de espera reales y una foto da densidad, no velocidad.
- **Trabajo futuro:** fine-tuning con vehículos locales (buses del MIO), estimación de velocidad con seguimiento y despliegue en borde.
