# Monitoreo inteligente del tráfico con YOLO12

Proyecto final · Visión Computacional con Deep Learning · Universidad Autónoma de Occidente · 2026-2

**Integrantes:** Santiago Duque Valencia · Wilson Navia · Juan David Velasco
**Profesor:** Nicolas Llanos Neuta

## Descripción

**Monitoreo inteligente del tráfico con YOLO12** toma una imagen o un video de una cámara, detecta los vehículos con YOLO12, mide la ocupación real de la vía con una U-Net y clasifica el estado del tráfico en **Fluido**, **Moderado** o **Congestionado**. Con ese estado reparte el tiempo de verde de una intersección y levanta una alerta cuando la congestión persiste. Si no hay vehículos o la confianza es baja, marca **«requiere revisión»** en lugar de inventar un estado.

En lugar de clasificar píxeles directamente, el pipeline convierte cada imagen en variables con sentido físico y clasifica sobre ellas:

1. **YOLO12** (`yolo12l` a 960 px, confianza 0.35) detecta autos, motos, buses y camiones.
2. Con las detecciones se calculan: conteo de vehículos, PCE (equivalente de auto), cobertura de cajas y distancia entre vehículos.
3. Una **U-Net** (profesor-estudiante, con pseudomáscaras de Mask R-CNN) mide la ocupación real de la vía.
4. Un clasificador de **regresión logística** decide el estado y su confianza.
5. El estado se usa para repartir el verde en un ciclo de 120 s y emitir alertas.

## Dataset

El dataset tiene **692 imágenes** en tres clases: Fluido (283), Moderado (262) y Congestionado (147). Incluye fotos propias del equipo e imágenes libres de derechos (Unsplash y Wikipedia), con distintos ángulos, horas del día y tipos de vía.

**Descargarlo:** [Dataset en Google Drive](https://drive.google.com/drive/folders/1XP1eai5JUqJllAMED-Op-HaGCkpagMed?usp=drive_link)

La carpeta descargada debe quedar con una subcarpeta por clase (`Fluido`, `Moderado`, `Congestionado`).

## Resultados (conjunto de prueba, evaluado una sola vez)

| Métrica | Valor |
|---|---|
| Exactitud del clasificador | 83.2 % (F1 macro 0.841) |
| Errores graves (Fluido ↔ Congestionado) | 0.5 % |
| Baseline BoVW + SVM (Laboratorio 1) | 71.6 % |
| Robustez en 10 particiones | 82.9 ± 2.0 % frente a 71.3 ± 2.4 % |
| Error del reparto de verde (2000 intersecciones simuladas) | 9.30 → 3.57 puntos (−61.6 %) |

**Detectores comparados** (F1 macro en validación cruzada): YOLO12 0.858 (10.0 FPS), Faster R-CNN 0.836 (8.5 FPS), Mask R-CNN 0.845 (5.9 FPS). Las diferencias caen dentro de una desviación estándar, así que en exactitud son equivalentes; YOLO12 es el más rápido.

**U-Net:** IoU 0.699 y Dice 0.823 frente a pseudomáscaras de Mask R-CNN. Son métricas optimistas, porque no hay máscaras manuales.

## Contenido

- `Proyecto_Final_YOLO12_Trafico_S7_v5.ipynb`: notebook completo (datos, preparación, experimentos, evaluación, simulación semafórica, video y prueba interactiva).
- `modelos/`: clasificador (`modelo_trafico.joblib`) y U-Net (`unet_ocupacion.pt`) guardados por el notebook.

## Cómo ejecutarlo

1. Abrir el notebook en Google Colab con GPU (T4).
2. Descargar el dataset desde el enlace de la sección **Dataset** y ajustar la ruta en la sección 1 del notebook (carpeta con las imágenes por clase). El dataset no se incluye en este repositorio.
3. Ejecutar las celdas en orden. Si Colab se reinicia, poner `RECUPERAR_DESDE_DRIVE = True` para recargar los modelos guardados sin reentrenar.
4. La sección 9 permite subir imágenes y ver en qué categoría entran.

## Limitaciones

- Etiquetas por imagen, no por carril.
- Sin tiempos de espera reales: el reparto de verde se evalúa con un proxy contra una demanda ideal supuesta.
- Una foto da densidad, no velocidad.

## Trabajo futuro

- Fine-tuning con vehículos locales (por ejemplo, buses del MIO).
- Estimación de velocidad con seguimiento.
- Despliegue en borde.
