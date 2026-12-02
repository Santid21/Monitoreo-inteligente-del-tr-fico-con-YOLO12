"""Genera el documento PDF del Cuadro Comparativo de Segmentación para Juan David Velasco."""

from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    HRFlowable,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ACT_DIR = Path(r"E:\proyectoFinalVisionComputacional\ActividadEntregable27Noviembre")


def crear_pdf_comparativo(ruta_pdf: Path):
    doc = SimpleDocTemplate(
        str(ruta_pdf),
        pagesize=letter,
        leftMargin=0.52 * inch,
        rightMargin=0.52 * inch,
        topMargin=0.45 * inch,
        bottomMargin=0.45 * inch,
        title="Cuadro Comparativo de Técnicas de Segmentación - Juan David Velasco",
        author="Juan David Velasco",
    )

    styles = getSampleStyleSheet()
    azul_oscuro = colors.HexColor("#0F172A")
    azul_acento = colors.HexColor("#1D4ED8")
    gris_texto = colors.HexColor("#334155")
    gris_suave = colors.HexColor("#64748B")
    fondo_fila_par = colors.HexColor("#F8FAFC")
    borde_tabla = colors.HexColor("#CBD5E1")
    fondo_caja = colors.HexColor("#EFF6FF")

    st_kicker = ParagraphStyle(
        "Kicker",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=8.5,
        leading=11,
        textColor=azul_acento,
    )
    st_titulo = ParagraphStyle(
        "TituloDoc",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=16.5,
        leading=20,
        textColor=azul_oscuro,
        spaceAfter=3,
    )
    st_subtitulo = ParagraphStyle(
        "SubtituloDoc",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9.5,
        leading=13,
        textColor=gris_suave,
        spaceAfter=6,
    )
    st_seccion = ParagraphStyle(
        "SeccionDoc",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=11.5,
        leading=15,
        textColor=azul_oscuro,
        spaceBefore=8,
        spaceAfter=5,
    )
    st_cuerpo = ParagraphStyle(
        "CuerpoDoc",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9.2,
        leading=12.8,
        textColor=gris_texto,
        spaceAfter=5,
    )
    st_th = ParagraphStyle(
        "TablaHeader",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=8.6,
        leading=11,
        textColor=colors.white,
    )
    st_td_bold = ParagraphStyle(
        "TablaCeldaBold",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=8.4,
        leading=11.2,
        textColor=azul_oscuro,
    )
    st_td = ParagraphStyle(
        "TablaCelda",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.3,
        leading=11.2,
        textColor=gris_texto,
    )

    def celda(texto, bold=False, header=False):
        if header:
            return Paragraph(texto, st_th)
        return Paragraph(texto, st_td_bold if bold else st_td)

    def armar_tabla(filas, col_widths):
        data = []
        for idx, fila in enumerate(filas):
            if idx == 0:
                data.append([celda(c, header=True) for c in fila])
            else:
                data.append([celda(c, bold=(j == 0)) for j, c in enumerate(fila)])
        t = Table(data, colWidths=col_widths, repeatRows=1)
        estilo = [
            ("BACKGROUND", (0, 0), (-1, 0), azul_oscuro),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ("GRID", (0, 0), (-1, -1), 0.5, borde_tabla),
        ]
        for r in range(1, len(filas)):
            if r % 2 == 0:
                estilo.append(("BACKGROUND", (0, r), (-1, r), fondo_fila_par))
        t.setStyle(TableStyle(estilo))
        return t

    story = []

    # Encabezado con el nombre de Juan David Velasco al inicio
    story.append(Paragraph("VISIÓN COMPUTACIONAL CON DEEP LEARNING · UNIVERSIDAD AUTÓNOMA DE OCCIDENTE", st_kicker))
    story.append(Paragraph("Cuadro Comparativo de Técnicas de Segmentación y Modelos", st_titulo))
    story.append(
        Paragraph(
            "Estudiante: Juan David Velasco  |  Profesor: Nicolas Llanos Neuta  |  Semana 7: Segmentación y Modelado Generativo",
            st_subtitulo,
        )
    )
    story.append(HRFlowable(width="100%", thickness=1.5, color=azul_acento, spaceBefore=2, spaceAfter=8))

    # Introducción breve en lenguaje natural
    story.append(
        Paragraph(
            "En visión computacional, clasificar una imagen asigna una sola etiqueta global a toda la foto y detectar objetos los localiza con cajas rectangulares (bounding boxes). La segmentación da un paso más: trabaja a nivel de píxel para describir la forma exacta de cada elemento de la escena. A continuación se comparan las tres técnicas principales de segmentación vistas en clase y las arquitecturas y modelos asociados.",
            st_cuerpo,
        )
    )

    # 1. Tabla principal: Actividad de la diapositiva 2 (Semántica vs Instancias vs Panóptica)
    filas_t1 = [
        [
            "Criterio",
            "Segmentación Semántica",
            "Segmentación de Instancias",
            "Segmentación Panóptica",
        ],
        [
            "Pregunta que responde",
            "¿A qué categoría o clase pertenece cada píxel de la imagen?",
            "¿Dónde está cada objeto individual contable y cuál es su contorno exacto?",
            "¿A qué clase pertenece cada píxel de la escena y a qué individuo corresponde si es un objeto contable?",
        ],
        [
            "Tratamiento de objetos y fondo",
            "Clasifica todos los píxeles por igual, tanto el fondo continuo (vía, cielo, pasto, edificios) como los objetos, pero sin separar individuos de la misma clase.",
            "Se enfoca solo en objetos contables (personas, carros, perros, motos). Ignora el fondo continuo y no le asigna máscara.",
            "Unifica ambos mundos: clasifica el fondo continuo por categoría (stuff) y separa cada objeto contable con un identificador único (things).",
        ],
        [
            "¿Separa objetos de la misma clase?",
            "No. Si hay tres carros juntos o solapados, todos sus píxeles reciben la misma etiqueta de carro y forman una sola región.",
            "Sí. Cada carro o persona detectada recibe su propia máscara independiente (carro 1, carro 2, carro 3), incluso si se tocan.",
            "Sí para los objetos contables (cada individuo tiene su propio ID) y agrupa por clase las regiones de fondo.",
        ],
        [
            "Formato de salida del modelo",
            "Tensor H x W x n (un vector de probabilidades de n clases por píxel) que con argmax produce un mapa H x W de etiquetas.",
            "Conjunto de N detecciones; cada una incluye su caja delimitadora, clase, puntaje de confianza y máscara binaria H x W.",
            "Mapa completo H x W donde cada píxel tiene un par (clase semántica, ID de instancia) sin dejar píxeles vacíos ni solapados.",
        ],
        [
            "Arquitecturas representativas",
            "FCN, U-Net (encoder-decoder con skip connections), DeepLabV3 / DeepLabV3+ (convoluciones dilatadas), SegFormer.",
            "Mask R-CNN (dos etapas con RoI Align), YOLACT, SOLOv2, variantes de YOLO con cabeza de segmentación.",
            "Panoptic FPN (Feature Pyramid Network), Mask2Former, Panoptic-DeepLab.",
        ],
        [
            "Métricas habituales",
            "IoU (Intersection over Union / Jaccard), coeficiente Dice (F1 por píxel) y exactitud global por píxel.",
            "mAP de máscaras (mean Average Precision evaluado a distintos umbrales de IoU, como mAP@0.5 y mAP@0.5:0.95).",
            "PQ (Panoptic Quality), que combina la calidad de segmentación (SQ) y la calidad de reconocimiento (RQ).",
        ],
        [
            "Ventajas y limitaciones",
            "Es rápida y mide muy bien el área ocupada sobre una superficie, pero no permite contar cuántos objetos individuales hay cuando se tocan.",
            "Permite contar y medir cada objeto por separado, pero es más costosa y no informa nada sobre la calzada, el cielo o el entorno.",
            "Ofrece la comprensión más completa de toda la escena en una sola salida, a cambio de mayor complejidad de entrenamiento y anotación.",
        ],
        [
            "Aplicaciones prácticas",
            "Medir porcentaje de ocupación de una vía, delimitar carriles y zonas navegables, segmentación de órganos o lesiones en imágenes médicas.",
            "Conteo individual de vehículos o peatones con oclusión, recorte de objetos en edición fotográfica, manipulación con robots.",
            "Conducción autónoma (necesita ver tanto la calzada libre como cada carro y peatón por separado) y navegación de robots móviles.",
        ],
    ]
    story.append(
        KeepTogether(
            [
                Paragraph(
                    "1. Comparación entre Segmentación Semántica, de Instancias y Panóptica",
                    st_seccion,
                ),
                armar_tabla(filas_t1, [1.28 * inch, 2.02 * inch, 2.02 * inch, 2.04 * inch]),
            ]
        )
    )

    # 2. Tabla de las 5 tareas de visión computacional (diapositivas 3 y 4)
    filas_t2 = [
        ["Tarea", "Nivel de predicción", "Salida entregada", "Modelos típicos", "Cuándo conviene usarla"],
        [
            "Clasificación de imágenes",
            "Toda la imagen",
            "Una etiqueta de clase y su vector de probabilidades.",
            "ResNet, VGG, EfficientNet, ViT",
            "Cuando solo interesa saber qué categoría predomina en la foto (ej. estado general o tipo de pieza).",
        ],
        [
            "Detección de objetos",
            "Regiones (cajas)",
            "Lista de cajas [x1, y1, x2, y2], clase y confianza.",
            "YOLO12, Faster R-CNN, SSD, DETR",
            "Cuando necesitamos ubicar y contar objetos rápido pero basta con aproximarlos mediante un rectángulo.",
        ],
        [
            "Segmentación semántica",
            "Cada píxel (por clase)",
            "Mapa H x W con la categoría de cada píxel.",
            "U-Net, DeepLabV3, SegFormer",
            "Cuando los rectángulos sobrestiman el área y necesitamos medir la superficie real ocupada por una clase.",
        ],
        [
            "Segmentación de instancias",
            "Cada objeto (máscara)",
            "Caja, clase y máscara binaria por cada individuo.",
            "Mask R-CNN, YOLACT, SOLOv2",
            "Cuando hay varios objetos pegados y debemos separar el contorno exacto de cada uno para contarlos o medirlos.",
        ],
        [
            "Segmentación panóptica",
            "Escena completa (píxel + ID)",
            "Mapa H x W con clase de fondo e ID de cada objeto.",
            "Panoptic FPN, Mask2Former",
            "Cuando el sistema debe interactuar tanto con la superficie de fondo como con los objetos móviles.",
        ],
    ]
    story.append(
        KeepTogether(
            [
                Paragraph(
                    "2. Evolución de las Tareas en Visión Computacional (de la imagen completa al píxel)",
                    st_seccion,
                ),
                armar_tabla(filas_t2, [1.32 * inch, 1.18 * inch, 1.56 * inch, 1.32 * inch, 1.98 * inch]),
            ]
        )
    )

    # 3. Tabla de arquitecturas de segmentación vistas en la Semana 7 (Autoencoder vs U-Net vs DeepLabV3 vs Mask R-CNN)
    filas_t3 = [
        [
            "Arquitectura",
            "Cómo maneja la resolución espacial",
            "Aporte principal",
            "Limitación a tener en cuenta",
        ],
        [
            "Autoencoder clásico (Encoder - Decoder)",
            "El encoder comprime la imagen hasta un cuello de botella (espacio latente z) usando pooling y el decoder intenta reconstruirla desde z.",
            "Aprende representaciones compactas de forma sencilla (X -> Z -> X) y sirve como base conceptual de la reconstrucción densa.",
            "Al comprimir todo en el cuello de botella se pierde la localización fina: produce bordes borrosos y los objetos pequeños desaparecen.",
        ],
        [
            "U-Net",
            "Conecta cada nivel del encoder con su nivel equivalente en el decoder mediante conexiones de salto (skip connections).",
            "El encoder aprende qué hay y el decoder aprende dónde está; las skip connections recuperan bordes, detalles finos y localización.",
            "Como es segmentación semántica pura, no separa instancias individuales que se tocan a menos que se agregue posprocesamiento.",
        ],
        [
            "DeepLabV3 / DeepLabV3+",
            "Evita reducir tanto la imagen desde el inicio empleando convoluciones dilatadas (atrous convolutions) con distintas tasas (ASPP).",
            "Aumenta el campo receptivo introduciendo espacios en el kernel, capturando contexto global y detalles locales sin destruir la resolución.",
            "Su decoder es más directo que el de U-Net, por lo que en objetos con contornos muy finos (como pelo o espejos) los bordes salen suaves.",
        ],
        [
            "Mask R-CNN",
            "Usa una red de propuestas de región (RPN) en dos etapas y aplica RoI Align para extraer características alineadas por cada caja candidata.",
            "Agrega una rama paralela que predice una máscara binaria independiente por cada objeto detectado (segmentación de instancias).",
            "Tiene mayor latencia y costo computacional que los modelos de una sola pasada, y no segmenta las clases de fondo continuo.",
        ],
    ]
    story.append(
        KeepTogether(
            [
                Paragraph(
                    "3. Comparación de Arquitecturas de Segmentación (Autoencoder, U-Net, DeepLabV3 y Mask R-CNN)",
                    st_seccion,
                ),
                armar_tabla(filas_t3, [1.36 * inch, 2.04 * inch, 2.04 * inch, 1.92 * inch]),
            ]
        )
    )

    # 4. Tabla de Modelos Generativos y Funciones de Pérdida (complemento Semana 7)
    filas_t4 = [
        [
            "Modelo",
            "Principio de funcionamiento",
            "Función de pérdida habitual",
            "Calidad visual y comportamiento",
            "Aplicaciones comunes",
        ],
        [
            "Autoencoder / VAE",
            "Codifica la entrada x en un espacio latente z de baja dimensión y un decodificador reconstruye la imagen.",
            "Error de reconstrucción (MSE o BCE entre la entrada original y la reconstruida, más divergencia KL en VAE).",
            "Entrenamiento muy estable y rápido, aunque las imágenes generadas tienden a verse un poco suaves o borrosas.",
            "Reducción de dimensionalidad, eliminación de ruido en imágenes y compresión de características.",
        ],
        [
            "Redes Generativas Antagónicas (GAN)",
            "Juego competitivo entre un generador que crea imágenes desde ruido z y un discriminador que distingue reales de falsas.",
            "Entropía cruzada binaria (BCELoss) entrenada en pasos alternos congelando una red mientras se actualiza la otra.",
            "Genera imágenes nítidas en un solo paso de inferencia, pero requiere cuidar el equilibrio entre ambas redes (colapso de modo).",
            "Generación de imágenes sintéticas, traducción de estilo o temporada (CycleGAN) y aumento de datos.",
        ],
        [
            "Modelos de Difusión",
            "Agregan ruido gaussiano gradualmente a las imágenes y entrenan una red (tipo U-Net) para revertir el proceso paso a paso.",
            "MSE sobre el ruido predicho en cada paso temporal del proceso inverso.",
            "Alcanzan la mayor fidelidad y diversidad visual actual, con la desventaja de que la inferencia es lenta por ser iterativa.",
            "Generación fotorrealista guiada por texto, relleno de regiones (inpainting) y edición visual.",
        ],
    ]
    story.append(
        KeepTogether(
            [
                Paragraph(
                    "4. Modelos de Variables Latentes y Modelos Generativos (Autoencoders, GANs y Difusión)",
                    st_seccion,
                ),
                armar_tabla(filas_t4, [1.22 * inch, 1.68 * inch, 1.54 * inch, 1.54 * inch, 1.38 * inch]),
            ]
        )
    )

    story.append(Spacer(1, 6))
    # Caja de síntesis final escrita con tono natural
    sintesis = Table(
        [
            [
                Paragraph(
                    "Síntesis práctica para elegir la técnica adecuada: si solo necesitamos medir cuánta área de la imagen ocupa una categoría (por ejemplo la fracción de calzada ocupada por vehículos o el área de un órgano), la segmentación semántica con U-Net o DeepLabV3 es la opción más directa y eficiente. Si necesitamos separar y contar objetos individuales que se solapan, conviene usar segmentación de instancias como Mask R-CNN. Y si el sistema necesita entender al mismo tiempo tanto las superficies del entorno como cada objeto individual, la solución completa es la segmentación panóptica.",
                    st_cuerpo,
                )
            ]
        ],
        colWidths=[7.2 * inch],
    )
    sintesis.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), fondo_caja),
                ("BOX", (0, 0), (-1, -1), 0.8, azul_acento),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    story.append(KeepTogether([sintesis]))

    doc.build(story)
    print(f"PDF creado en: {ruta_pdf}")


def main():
    for nombre in [
        "Cuadro_Comparativo_Segmentacion_JuanDavidVelasco.pdf",
        "Cuadros Comparativos - Visión Computacional.pdf",
    ]:
        crear_pdf_comparativo(ACT_DIR / nombre)


if __name__ == "__main__":
    main()
