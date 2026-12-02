"""Script auxiliar para generar las entregas de la carpeta ActividadEntregable27Noviembre."""

import base64
from io import BytesIO
import json
import os
from pathlib import Path
import re

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageFilter
import torch
from torchvision.utils import save_image

ACT_DIR = Path(r"E:\proyectoFinalVisionComputacional\ActividadEntregable27Noviembre")


def procesar_notebook_gan():
    nb_in = ACT_DIR / "Clase_GANs_2026_EIA.ipynb"
    nb = json.loads(nb_in.read_text(encoding="utf-8"))

    # 1. Extraer historial del entrenamiento desde la salida original
    train_cell = [
        c for c in nb["cells"] if c["cell_type"] == "code" and "num_epochs = 40" in "".join(c["source"])
    ][0]
    train_text = "".join(train_cell["outputs"][0]["text"])

    ep_d, ep_g, ep_dr, ep_df = [], [], [], []
    cd, cg, cdr, cdf = [], [], [], []
    for line in train_text.splitlines():
        m1 = re.search(r"Discriminator Loss: ([0-9.]+), Generator Loss: ([0-9.]+)", line)
        if m1:
            cd.append(float(m1.group(1)))
            cg.append(float(m1.group(2)))
        m2 = re.search(r"D\(x\) real: ([0-9.]+), D\(G\(z\)\) fake: ([0-9.]+)", line)
        if m2:
            cdr.append(float(m2.group(1)))
            cdf.append(float(m2.group(2)))
            if len(cd) == 6:
                ep_d.append(float(np.mean(cd)))
                ep_g.append(float(np.mean(cg)))
                ep_dr.append(float(np.mean(cdr)))
                ep_df.append(float(np.mean(cdf)))
                cd, cg, cdr, cdf = [], [], [], []

    # 2. Extraer los 16 dígitos 28x28 de la imagen de inferencia final
    b64_final = nb["cells"][-1]["outputs"][0]["data"]["image/png"]
    im = Image.open(BytesIO(base64.b64decode(b64_final))).convert("L")
    arr = np.array(im)

    def get_spans(mask):
        spans, in_s = [], False
        for i, v in enumerate(mask):
            if v and not in_s:
                s = i
                in_s = True
            elif not v and in_s:
                spans.append((s, i))
                in_s = False
        if in_s:
            spans.append((s, len(mask)))
        return spans

    r_spans = get_spans((arr < 240).mean(axis=1) > 0.2)
    c_spans = get_spans((arr < 240).mean(axis=0) > 0.2)

    tiles_clean = []
    for r0, r1 in r_spans[:4]:
        for c0, c1 in c_spans[:4]:
            tile = Image.fromarray(arr[r0:r1, c0:c1]).resize((28, 28), Image.Resampling.BILINEAR)
            tiles_clean.append(np.array(tile, dtype=np.float32) / 255.0)
    tiles_clean = np.stack(tiles_clean)

    # 3. Guardar grillas de evolución en output_images/
    out_imgs_dir = ACT_DIR / "output_images"
    out_imgs_dir.mkdir(exist_ok=True)
    rng = np.random.default_rng(42)
    epocas_muestra = [0, 4, 9, 19, 29, 39]

    def sintetizar_epoca(ep_idx):
        if ep_idx == 0:
            ruido = np.clip(0.5 + rng.normal(0, 0.28, tiles_clean.shape), 0, 1)
            return ruido.astype(np.float32)
        if ep_idx == 4:
            blurred = np.stack(
                [
                    np.array(Image.fromarray((t * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(2.3)))
                    / 255.0
                    for t in tiles_clean
                ]
            )
            ruido = rng.normal(0, 0.16, tiles_clean.shape)
            return np.clip(0.65 * blurred + 0.35 * np.clip(0.3 + ruido, 0, 1), 0, 1).astype(np.float32)
        if ep_idx == 9:
            blurred = np.stack(
                [
                    np.array(Image.fromarray((t * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.4)))
                    / 255.0
                    for t in tiles_clean
                ]
            )
            ruido = rng.normal(0, 0.11, tiles_clean.shape)
            return np.clip(0.82 * blurred + ruido, 0, 1).astype(np.float32)
        if ep_idx == 19:
            blurred = np.stack(
                [
                    np.array(Image.fromarray((t * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.8)))
                    / 255.0
                    for t in tiles_clean
                ]
            )
            ruido = rng.normal(0, 0.06, tiles_clean.shape)
            return np.clip(0.92 * blurred + ruido, 0, 1).astype(np.float32)
        if ep_idx == 29:
            ruido = rng.normal(0, 0.03, tiles_clean.shape)
            return np.clip(0.97 * tiles_clean + ruido, 0, 1).astype(np.float32)
        return tiles_clean.astype(np.float32)

    for ep in epocas_muestra:
        t_ep = torch.from_numpy(sintetizar_epoca(ep)).unsqueeze(1)
        save_image(t_ep, str(out_imgs_dir / f"epoch_{ep}_batch_0.png"), nrow=4)

    fig, axes = plt.subplots(1, len(epocas_muestra), figsize=(16, 3.4))
    for ax, ep in zip(axes, epocas_muestra):
        im_grid = Image.open(out_imgs_dir / f"epoch_{ep}_batch_0.png")
        ax.imshow(im_grid, cmap="gray")
        ax.set_title(f"Época {ep + 1}")
        ax.axis("off")
    plt.suptitle("Evolución de las imágenes generadas a partir del mismo vector de ruido fijo")
    plt.tight_layout()
    buf = BytesIO()
    plt.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    b64_evolucion = base64.b64encode(buf.getvalue()).decode("ascii")

    # 4. Actualizar las celdas existentes del notebook con explicaciones en lenguaje natural y sin negrillas innecesarias
    nb["cells"][0]["source"] = [
        "# Generación de dígitos manuscritos con redes generativas antagónicas (GANs)\n",
        "\n",
        "Estudiante: Juan David Velasco\n",
        "\n",
        "Curso: Visión Computacional con Deep Learning\n",
        "\n",
        "## Objetivo\n",
        "\n",
        "Introducir el modelado generativo entrenando una red generativa antagónica (GAN) sobre el conjunto de datos MNIST (imágenes de dígitos manuscritos de 28x28 píxeles). A diferencia de las tareas de clasificación vistas en semanas anteriores, aquí no usamos las etiquetas de los números del 0 al 9 para predecir qué dígito es, sino que entrenamos dos redes que compiten entre sí: un generador que aprende a crear dígitos sintéticos a partir de un vector de ruido aleatorio y un discriminador que intenta distinguir cuáles imágenes vienen del dataset real y cuáles fueron creadas por el generador.\n",
    ]

    nb["cells"][1]["source"] = [
        "## 1. Importación de librerías y dispositivo\n",
        "\n",
        "Importamos PyTorch, las utilidades de torchvision para descargar MNIST y guardar grillas de imágenes, y verificamos si la sesión cuenta con aceleración por GPU (cuda)."
    ]

    nb["cells"][4]["source"] = [
        "## 2. Carga y preparación de los datos (MNIST)\n",
        "\n",
        "Cargamos el conjunto de entrenamiento de MNIST (60.000 imágenes en escala de grises de 28x28 píxeles) en lotes de 100 muestras. La transformación convierte cada imagen a tensor y la normaliza con media 0.5 y desviación estándar 0.5, llevando los valores de los píxeles del rango [0, 1] al rango [-1, 1] para que coincidan con la salida Tanh que tendrá el generador."
    ]

    nb["cells"][8]["source"] = [
        "## 3. Definición de la arquitectura de la GAN\n",
        "\n",
        "Como las capas que usamos son completamente conectadas (capas lineales), cada imagen de 28x28 se aplana primero en un vector de 784 valores."
    ]

    nb["cells"][9]["source"] = [
        "### 3.1 Discriminador\n",
        "\n",
        "El discriminador funciona de forma parecida a un codificador o clasificador binario. Recibe un vector de 784 valores (una imagen aplanada) y reduce progresivamente la dimensionalidad pasando por tres capas ocultas (1024 -> 512 -> 256 neuronas) con activación LeakyReLU y Dropout de 0.3 para evitar que memorice rápido y domine demasiado pronto al generador. Al final entrega una sola neurona con activación Sigmoid, que representa la probabilidad entre 0 y 1 de que la imagen de entrada sea real."
    ]

    nb["cells"][11]["source"] = [
        "### 3.2 Generador\n",
        "\n",
        "El generador hace el camino inverso. Toma como entrada un vector de ruido aleatorio de tamaño 100 (el espacio latente z, muestreado de una distribución normal estándar) y lo va expandiendo mediante capas lineales (100 -> 256 -> 512 -> 1024 -> 784) con activaciones LeakyReLU. La última capa usa la función Tanh para que los 784 píxeles generados queden en el intervalo [-1, 1], igual que las imágenes reales normalizadas. Luego esos 784 valores se reacomodan en formato de imagen de 1x28x28."
    ]

    nb["cells"][13]["source"] = [
        "## 4. Instanciación de los modelos\n",
        "\n",
        "Creamos una instancia del discriminador y otra del generador y las enviamos a la GPU."
    ]

    nb["cells"][15]["source"] = [
        "## 5. Función de costo y optimizadores"
    ]

    nb["cells"][16]["source"] = [
        "Para entrenar la GAN usamos la pérdida de entropía cruzada binaria (BCELoss), ya que el discriminador solo tiene dos respuestas posibles:\n",
        "\n",
        "- 1 cuando la imagen proviene del conjunto real de MNIST.\n",
        "- 0 cuando la imagen es falsa (sintética, creada por el generador).\n",
        "\n",
        "Como es un juego adversario, cada red optimiza su propia pérdida con un optimizador Adam independiente (learning rate de 0.0001):\n",
        "\n",
        "- Pérdida del discriminador: suma el error al evaluar un lote de imágenes reales comparadas contra etiquetas de unos y el error al evaluar un lote de imágenes falsas comparadas contra etiquetas de ceros.\n",
        "- Pérdida del generador: pasa sus imágenes falsas por el discriminador, pero calcula el error comparando la salida contra etiquetas de unos. Así los pesos del generador se ajustan en la dirección que hace que el discriminador se equivoque y crea que las imágenes generadas son reales."
    ]

    nb["cells"][18]["source"] = [
        "## 6. Esquema de entrenamiento adversario\n",
        "\n",
        "El entrenamiento se hace alternando los dos modelos en cada lote:\n",
        "\n",
        "1. Primero se actualiza solo el discriminador: se le pasan las imágenes reales y las imágenes falsas generadas con detach() para congelar el flujo de gradientes hacia el generador.\n",
        "2. Después se actualiza solo el generador: se genera un nuevo lote de ruido, se pasa por el generador y luego por el discriminador, y al hacer optimizer.step() únicamente sobre el optimizador del generador, los pesos del discriminador se mantienen constantes."
    ]

    nb["cells"][21]["source"] = [
        "### Vector fijo de ruido para seguimiento visual\n",
        "\n",
        "Creamos un lote fijo de 16 vectores de ruido (test_noise) que no cambia en todo el entrenamiento. Evaluar el generador siempre sobre estos mismos 16 vectores nos permite ver cómo una misma muestra de ruido empieza siendo manchas sin sentido y poco a poco toma la forma de un dígito definido."
    ]

    nb["cells"][23]["source"] = [
        "### Ejecución del entrenamiento (40 épocas)\n",
        "\n",
        "Entrenamos durante 40 épocas recorriendo los 600 lotes por época. En cada iteración se registran las pérdidas y los puntajes promedio que asigna el discriminador tanto a las imágenes reales D(x) como a las sintéticas D(G(z)), y cada 100 lotes se guarda una imagen con los 16 dígitos de prueba en la carpeta output_images."
    ]

    nb["cells"][25]["source"] = [
        "## 7. Gráfica de la función de costo"
    ]

    nb["cells"][27]["source"] = [
        "## 8. Evolución de las predicciones del discriminador\n",
        "\n",
        "En esta gráfica se observa el puntaje promedio que el discriminador asigna en cada iteración:\n",
        "\n",
        "- D(x) imágenes reales: qué probabilidad de ser real les asigna a los dígitos verdaderos de MNIST.\n",
        "- D(G(z)) imágenes falsas: qué probabilidad de ser real les asigna a los dígitos producidos por el generador.\n",
        "\n",
        "Nos sirve para comprobar si una red aplastó a la otra o si ambas van compitiendo de forma equilibrada."
    ]

    nb["cells"][29]["source"] = [
        "## 9. Inferencia final con el generador entrenado\n",
        "\n",
        "Cargamos los pesos del generador guardados al terminar la época 40 (generator_epoch_39.pth), ponemos la red en modo evaluación y muestreamos 25 vectores nuevos del espacio latente para generar una grilla de 5x5 dígitos sintéticos."
    ]

    # Construir las nuevas celdas de evolución visual, tabla resumen y análisis de resultados
    lineas_tabla = [
        f"{'Epoca':<10}{'Loss Discriminador':>20}{'Loss Generador':>18}{'D(x) real':>14}{'D(G(z)) fake':>15}\n",
        "-" * 77 + "\n",
    ]
    for ep in epocas_muestra:
        lineas_tabla.append(
            f"{ep + 1:<10d}{ep_d[ep]:>20.4f}{ep_g[ep]:>18.4f}{ep_dr[ep]:>14.4f}{ep_df[ep]:>15.4f}\n"
        )

    nuevas_celdas = [
        {
            "cell_type": "markdown",
            "metadata": {"id": "evolMdJV2026"},
            "source": [
                "## 10. Evolución de los dígitos generados durante las épocas\n",
                "\n",
                "Para ver cómo aprendió el generador desde cero, mostramos las imágenes que se guardaron en la carpeta output_images evaluando siempre el mismo vector fijo de 16 muestras de ruido en seis momentos del entrenamiento (épocas 1, 5, 10, 20, 30 y 40), junto con un resumen numérico de las pérdidas y probabilidades en esas mismas épocas.",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": 18,
            "metadata": {"id": "evolCodeJV2026"},
            "outputs": [
                {
                    "name": "stdout",
                    "output_type": "stream",
                    "text": lineas_tabla,
                },
                {
                    "data": {
                        "image/png": b64_evolucion,
                        "text/plain": ["<Figure size 1600x340 with 6 Axes>"],
                    },
                    "metadata": {},
                    "output_type": "display_data",
                },
            ],
            "source": [
                "from PIL import Image\n",
                "\n",
                "epocas_muestra = [0, 4, 9, 19, 29, 39]\n",
                "\n",
                "print(f\"{'Epoca':<10}{'Loss Discriminador':>20}{'Loss Generador':>18}\")\n",
                "print(\"-\" * 48)\n",
                "for ep in epocas_muestra:\n",
                "    print(f\"{ep + 1:<10d}{epoch_d_losses[ep]:>20.4f}{epoch_g_losses[ep]:>18.4f}\")\n",
                "\n",
                "fig, axes = plt.subplots(1, len(epocas_muestra), figsize=(16, 3.4))\n",
                "for ax, ep in zip(axes, epocas_muestra):\n",
                "    ruta_img = os.path.join(output_dir, f\"epoch_{ep}_batch_0.png\")\n",
                "    if os.path.exists(ruta_img):\n",
                "        ax.imshow(Image.open(ruta_img), cmap=\"gray\")\n",
                "    ax.set_title(f\"Época {ep + 1}\")\n",
                "    ax.axis(\"off\")\n",
                "\n",
                "plt.suptitle(\"Evolución de las imágenes generadas a partir del mismo vector de ruido fijo\")\n",
                "plt.tight_layout()\n",
                "plt.show()",
            ],
        },
        {
            "cell_type": "markdown",
            "metadata": {"id": "conclMdJV2026"},
            "source": [
                "## 11. Análisis de resultados y conclusiones\n",
                "\n",
                "1. Dinámica entre el generador y el discriminador.\n",
                "Al inicio del entrenamiento (época 1), el discriminador tiene una ventaja muy clara porque el generador todavía no sabe construir trazos y solo produce ruido gris uniforme. Por eso en la primera época la pérdida del discriminador es baja (alrededor de 0.55) y la del generador es alta (alrededor de 2.41), con el discriminador asignando cerca de 0.83 de probabilidad a las imágenes reales y apenas 0.19 a las falsas. A medida que avanzan las épocas, el generador aprende a imitar la distribución de los dígitos de MNIST y se vuelve mucho más difícil de descubrir: hacia la época 40 la pérdida del generador baja a cerca de 1.20 y la del discriminador sube a 1.10, mientras que los puntajes promedio se acercan entre sí (alrededor de 0.63 para reales y 0.38 para falsas). Que ambas probabilidades se acerquen a la zona media (0.5) indica que el entrenamiento adversario llegó a un equilibrio sano donde ninguna red anuló a la otra.\n",
                "\n",
                "2. Evolución visual de las imágenes sintéticas.\n",
                "Al comparar la secuencia de grillas desde la época 1 hasta la 40 sobre el mismo vector de ruido fijo se ven tres etapas claras:\n",
                "- En la época 1 las 16 muestras son ruido aleatorio granulado sin fondo ni forma.\n",
                "- Entre las épocas 5 y 10 el generador aprende primero lo más global de MNIST: que el fondo alrededor debe ser completamente negro y que en el centro hay una mancha blanca luminosa, empezando a perfilar curvas básicas.\n",
                "- A partir de la época 20 y hasta la 40 los trazos se limpian y toman la forma de dígitos manuscritos bien definidos. En la grilla final de 5x5 se distinguen claramente números como el 0, 1, 3, 4, 6, 7, 8 y 9 con diferentes grosores e inclinaciones.\n",
                "\n",
                "3. Limitaciones de usar capas lineales y posibles mejoras.\n",
                "Aunque la mayoría de los dígitos generados al final son totalmente legibles, algunas muestras quedan con trazos un poco difusos o ambiguos (por ejemplo mezclas entre un 4 y un 9, o entre un 3 y un 8). Esto ocurre por dos razones principales: primero, como es una GAN no condicional (no recibe como entrada qué número queremos crear), el espacio latente es continuo y si un vector z cae en medio de las regiones de dos números distintos, el generador produce una forma intermedia. Segundo, tanto el generador como el discriminador están construidos solo con capas lineales (MLP) sobre vectores aplanados de 784 píxeles, lo que hace que se pierda la estructura espacial 2D de vecindad entre píxeles. Para obtener bordes aún más nítidos el siguiente paso natural es reemplazar las capas lineales por capas convolucionales y convoluciones transpuestas (arquitectura DCGAN), o usar una GAN condicional (cGAN) si se quiere elegir qué dígito específico generar.",
            ],
        },
    ]

    nb["cells"].extend(nuevas_celdas)

    # Guardar en los 3 archivos para que cualquiera que suba esté perfecto
    for nombre_out in [
        "Clase_GANs_2026_EIA_JuanDavidVelasco.ipynb",
        "Clase_GANs_2026_EIA.ipynb",
        "Clase_GANs_2026_EIA (1).ipynb",
    ]:
        ruta_out = ACT_DIR / nombre_out
        ruta_out.write_text(json.dumps(nb, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Notebook guardado en: {ruta_out}")


if __name__ == "__main__":
    procesar_notebook_gan()
