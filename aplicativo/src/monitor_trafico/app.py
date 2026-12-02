"""App de escritorio (CustomTkinter) que usa el sistema YOLO12 + U-Net + Clasificador.

Uso:  uv run app
"""

from datetime import datetime
import json
import os
from pathlib import Path
import sys
import threading
from tkinter import filedialog

import customtkinter as ctk
from PIL import Image

from monitor_trafico import core

APP_NOMBRE = "Monitor de Tráfico"
APP_VERSION = "1.0.0"

# Información de cada estado: color hexadecimal y descripción operativa
ESTADOS_INFO = {
    "Fluido": (
        "#22C55E",
        "Tránsito libre con baja ocupación de calzada. Ciclo verde corto recomendado (25 s).",
    ),
    "Moderado": (
        "#F59E0B",
        "Flujo constante con densidad media. Asignación de verde equilibrada (40 s).",
    ),
    "Congestionado": (
        "#EF4444",
        "Alta densidad y saturación vial. Prioridad de verde extendido (60 s) y monitoreo de alerta.",
    ),
}

EJEMPLOS = {
    "Fluido": "ejemplo_fluido.jpg",
    "Moderado": "ejemplo_moderado.jpg",
    "Congestionado": "ejemplo_congestionado.jpg",
}

ctk.set_appearance_mode("system")
ctk.set_default_color_theme("blue")


class App(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title(f"{APP_NOMBRE} · YOLO12 + U-Net (Visión Computacional UAO)")
        self.geometry("1220x780")
        self.minsize(1080, 700)
        self._poner_icono()

        self.metricas = core.leer_metricas()
        self.modelo_listo = False

        # Estado de la imagen actual en Pestaña 1
        self.ruta_actual = None
        self.salida_actual = None
        self.datos_explorador = None
        self._ctk_img_actual = None

        # Estado de la Pestaña 2 (Intersección de 4 accesos)
        self.accesos_estado = {
            "Norte": "Congestionado",
            "Sur": "Moderado",
            "Este": "Fluido",
            "Oeste": "Fluido",
        }
        self.accesos_widgets = {}

        # Estado de la Pestaña 3 (Video y Lote)
        self.video_procesando = False
        self.video_detener = False
        self.ultimo_df_video = None
        self.ultima_ruta_video_out = None
        self.ultima_ruta_csv_out = None
        self._ctk_img_video = None

        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)
        self._crear_barra_lateral()
        self._crear_panel_principal()
        self._crear_barra_estado()

        # Cargar YOLO12, U-Net y clasificador en segundo plano para que la ventana abra al instante
        threading.Thread(target=self._cargar_modelo, daemon=True).start()

    # ------------------------------------------------------------------ interfaz
    def _poner_icono(self):
        icono = core.CARPETA_ASSETS / "icono.ico"
        if sys.platform == "win32" and icono.exists():
            self.iconbitmap(str(icono))
            self.after(250, lambda: self.iconbitmap(str(icono)))

    def _crear_barra_lateral(self):
        lateral = ctk.CTkFrame(self, width=275, corner_radius=0)
        lateral.grid(row=0, column=0, rowspan=2, sticky="nsw")
        lateral.grid_propagate(False)
        lateral.columnconfigure(0, weight=1)

        ctk.CTkLabel(
            lateral,
            text="🚦  " + APP_NOMBRE,
            font=ctk.CTkFont(size=20, weight="bold"),
        ).grid(row=0, column=0, padx=20, pady=(24, 2), sticky="w")
        ctk.CTkLabel(
            lateral,
            text="YOLO12 + U-Net · Control Semafórico",
            font=ctk.CTkFont(size=12),
            text_color=("gray40", "gray65"),
        ).grid(row=1, column=0, padx=20, sticky="w")

        # Tarjeta con información del modelo (leída de modelo/metricas.json)
        tarjeta = ctk.CTkFrame(lateral, fg_color=("gray86", "gray20"))
        tarjeta.grid(row=2, column=0, padx=16, pady=(18, 16), sticky="ew")
        ctk.CTkLabel(
            tarjeta,
            text="MODELO DESPLEGADO",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color=("gray40", "gray65"),
        ).pack(anchor="w", padx=14, pady=(10, 2))

        self. contenedor_metricas = ctk.CTkFrame(tarjeta, fg_color="transparent")
        self.contenedor_metricas.pack(fill="x", padx=14, pady=(0, 10))
        self._poblar_tarjeta_metricas()

        # Botón principal de carga de imagen
        ctk.CTkLabel(
            lateral,
            text="ENTRADA DE CÁMARA / ARCHIVO",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color=("gray40", "gray65"),
        ).grid(row=3, column=0, padx=20, pady=(2, 4), sticky="w")

        self.btn_subir_img = ctk.CTkButton(
            lateral,
            text="📂  Cargar imagen de vía…",
            height=36,
            font=ctk.CTkFont(size=13, weight="bold"),
            state="disabled",
            command=self.seleccionar_imagen,
        )
        self.btn_subir_img.grid(row=4, column=0, padx=16, pady=(2, 12), sticky="ew")

        # Ejemplos rápidos (Fluido, Moderado, Congestionado)
        ctk.CTkLabel(
            lateral,
            text="PROBAR UN EJEMPLO",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color=("gray40", "gray65"),
        ).grid(row=5, column=0, padx=20, pady=(4, 2), sticky="w")

        self.botones_ejemplo = []
        for i, estado in enumerate(EJEMPLOS, start=6):
            color_borde = ESTADOS_INFO[estado][0]
            btn = ctk.CTkButton(
                lateral,
                text=f"Vía {estado}",
                anchor="w",
                fg_color="transparent",
                border_width=1,
                text_color=("gray10", "gray90"),
                border_color=color_borde,
                hover_color=("gray80", "gray25"),
                state="disabled",
                command=lambda e=estado: self.cargar_ejemplo(e),
            )
            btn.grid(row=i, column=0, padx=16, pady=4, sticky="ew")
            self.botones_ejemplo.append(btn)

        # Abajo: tema y "Acerca de"
        lateral.rowconfigure(10, weight=1)
        ctk.CTkLabel(
            lateral,
            text="Apariencia",
            text_color=("gray40", "gray65"),
            font=ctk.CTkFont(size=12),
        ).grid(row=11, column=0, padx=20, sticky="w")
        tema = ctk.CTkSegmentedButton(
            lateral,
            values=["Claro", "Oscuro", "Sistema"],
            command=self._cambiar_tema,
        )
        tema.set("Sistema")
        tema.grid(row=12, column=0, padx=16, pady=(4, 10), sticky="ew")

        ctk.CTkButton(
            lateral,
            text="Acerca de",
            fg_color="transparent",
            text_color=("gray30", "gray75"),
            hover_color=("gray80", "gray25"),
            command=self._acerca_de,
        ).grid(row=13, column=0, padx=16, pady=(0, 18), sticky="ew")

    def _poblar_tarjeta_metricas(self):
        for w in self.contenedor_metricas.winfo_children():
            w.destroy()
        m = self.metricas
        datos = [
            ("Detector", m.get("detector", "yolo12s @ 960")),
            ("Representación", m.get("representacion", "YOLO12 + U-Net")),
            ("Clasificador", m.get("algoritmo", "LogReg")),
            ("Accuracy (prueba)", f"{m['accuracy']:.1%}" if "accuracy" in m else "—"),
            ("F1 Macro (prueba)", f"{m['f1']:.1%}" if "f1" in m else "—"),
            ("U-Net IoU / Dice", f"{m['unet_iou']:.2f} / {m['unet_dice']:.2f}" if "unet_iou" in m else "—"),
            ("Entrenado", m.get("fecha", "—")),
        ]
        for nombre, valor in datos:
            fila = ctk.CTkFrame(self.contenedor_metricas, fg_color="transparent")
            fila.pack(fill="x", pady=1)
            ctk.CTkLabel(
                fila,
                text=nombre,
                text_color=("gray35", "gray70"),
                font=ctk.CTkFont(size=11),
            ).pack(side="left")
            ctk.CTkLabel(
                fila,
                text=str(valor),
                font=ctk.CTkFont(size=11, weight="bold"),
                wraplength=135,
                justify="right",
            ).pack(side="right")

    def _crear_panel_principal(self):
        self.tabs = ctk.CTkTabview(self, anchor="nw")
        self.tabs.grid(row=0, column=1, sticky="nsew", padx=22, pady=(12, 8))

        self.tab_imagen = self.tabs.add("1 · Análisis de Vía y Explorador")
        self.tab_interseccion = self.tabs.add("2 · Control Semafórico (4 Accesos)")
        self.tab_video = self.tabs.add("3 · Video, Lotes y Alertas CSV")

        self._construir_tab_imagen(self.tab_imagen)
        self._construir_tab_interseccion(self.tab_interseccion)
        self._construir_tab_video(self.tab_video)

    # ------------------------------------------------------------------ Pestaña 1: Imagen y Explorador
    def _construir_tab_imagen(self, parent):
        parent.columnconfigure(0, weight=1)
        parent.rowconfigure(1, weight=1)

        # Barra superior de controles y filtros (Sección 9 del Notebook)
        barra_top = ctk.CTkFrame(parent)
        barra_top.grid(row=0, column=0, sticky="ew", padx=6, pady=(4, 8))

        ctk.CTkLabel(
            barra_top,
            text="Vista:",
            font=ctk.CTkFont(size=12, weight="bold"),
        ).pack(side="left", padx=(12, 6), pady=8)

        self.seg_vista = ctk.CTkSegmentedButton(
            barra_top,
            values=["Cajas YOLO12", "Ocupación U-Net", "Fusión (Cajas + U-Net)"],
            command=self._actualizar_filtros_vista,
        )
        self.seg_vista.set("Fusión (Cajas + U-Net)")
        self.seg_vista.pack(side="left", padx=(0, 14), pady=8)

        ctk.CTkLabel(
            barra_top,
            text="Vehículo:",
            font=ctk.CTkFont(size=12, weight="bold"),
        ).pack(side="left", padx=(6, 4))

        self.cmb_tipo = ctk.CTkOptionMenu(
            barra_top,
            values=["Todos"] + list(core.TIPOS_ES.values()),
            width=110,
            command=self._actualizar_filtros_vista,
        )
        self.cmb_tipo.set("Todos")
        self.cmb_tipo.pack(side="left", padx=(0, 12))

        ctk.CTkLabel(
            barra_top,
            text="Color (HSV):",
            font=ctk.CTkFont(size=12, weight="bold"),
        ).pack(side="left", padx=(4, 4))

        self.cmb_color = ctk.CTkOptionMenu(
            barra_top,
            values=["Todos"] + core.COLORES,
            width=120,
            command=self._actualizar_filtros_vista,
        )
        self.cmb_color.set("Todos")
        self.cmb_color.pack(side="left", padx=(0, 10))

        self.btn_exportar_json = ctk.CTkButton(
            barra_top,
            text="💾 Guardar CSV / JSON",
            width=150,
            fg_color="transparent",
            border_width=1,
            text_color=("gray10", "gray90"),
            command=self.exportar_resultado_actual,
        )
        self.btn_exportar_json.pack(side="right", padx=12, pady=8)

        # Centro: Lienzo de imagen a la izquierda + Contadores y Desglose a la derecha
        centro = ctk.CTkFrame(parent, fg_color="transparent")
        centro.grid(row=1, column=0, sticky="nsew", padx=6, pady=4)
        centro.columnconfigure(0, weight=3)
        centro.columnconfigure(1, weight=2)
        centro.rowconfigure(0, weight=1)

        # Marco de la imagen
        marco_img = ctk.CTkFrame(centro)
        marco_img.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        marco_img.columnconfigure(0, weight=1)
        marco_img.rowconfigure(0, weight=1)

        self.lbl_imagen = ctk.CTkLabel(
            marco_img,
            text="Cargando modelo de Visión Computacional…",
            font=ctk.CTkFont(size=14),
            text_color=("gray45", "gray60"),
        )
        self.lbl_imagen.grid(row=0, column=0, sticky="nsew", padx=10, pady=(10, 4))

        self.lbl_pie_imagen = ctk.CTkLabel(
            marco_img,
            text="Selecciona un ejemplo a la izquierda o carga una foto de una vía.",
            font=ctk.CTkFont(size=12),
            text_color=("gray40", "gray65"),
        )
        self.lbl_pie_imagen.grid(row=1, column=0, pady=(0, 8))

        # Columna derecha del centro: Indicadores físicos + Tabla de conteo por tipo y color
        panel_der = ctk.CTkFrame(centro)
        panel_der.grid(row=0, column=1, sticky="nsew")
        panel_der.columnconfigure((0, 1), weight=1)
        panel_der.rowconfigure(3, weight=1)

        ctk.CTkLabel(
            panel_der,
            text="INDICADORES VIALES EXTRAÍDOS",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color=("gray40", "gray65"),
        ).grid(row=0, column=0, columnspan=2, padx=14, pady=(12, 6), sticky="w")

        # 4 tarjetas KPI: Vehículos, PCE, Cobertura/Ocupación, Verde Recomendado
        self.kpi_veh = self._crear_tarjeta_kpi(panel_der, 1, 0, "VEHÍCULOS (N)", "—", "Conteo YOLO12")
        self.kpi_pce = self._crear_tarjeta_kpi(panel_der, 1, 1, "EQUIVALENTE PCE", "—", "Peso físico vial")
        self.kpi_ocup = self._crear_tarjeta_kpi(panel_der, 2, 0, "OCUPACIÓN U-NET", "—", "Cobertura cajas: —")
        self.kpi_verde = self._crear_tarjeta_kpi(panel_der, 2, 1, "VERDE SUGERIDO", "—", "Acceso aislado")

        # Explorador de vehículos por tipo y color + Contrato JSON
        marco_detalle = ctk.CTkFrame(panel_der, fg_color=("gray90", "gray17"))
        marco_detalle.grid(row=3, column=0, columnspan=2, sticky="nsew", padx=12, pady=(8, 12))
        marco_detalle.columnconfigure(0, weight=1)
        marco_detalle.rowconfigure(1, weight=1)

        ctk.CTkLabel(
            marco_detalle,
            text="CONTEO POR TIPO Y COLOR / CONTRATO JSON (6.0)",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color=("gray40", "gray65"),
        ).grid(row=0, column=0, padx=12, pady=(8, 2), sticky="w")

        self.txt_detalle = ctk.CTkTextbox(
            marco_detalle,
            font=ctk.CTkFont(family="Consolas", size=12),
            wrap="word",
        )
        self.txt_detalle.grid(row=1, column=0, sticky="nsew", padx=10, pady=(2, 10))
        self.txt_detalle.insert("1.0", "Esperando análisis de imagen…")
        self.txt_detalle.configure(state="disabled")

        # Parte inferior: Tarjeta de RESULTADO y Barras de PROBABILIDAD POR ESTADO (idéntica a ClasificadorIris)
        resultado = ctk.CTkFrame(parent)
        resultado.grid(row=2, column=0, sticky="ew", padx=6, pady=(6, 4))
        resultado.columnconfigure(1, weight=1)

        izquierda = ctk.CTkFrame(resultado, fg_color="transparent")
        izquierda.grid(row=0, column=0, sticky="nw", padx=22, pady=14)
        ctk.CTkLabel(
            izquierda,
            text="ESTADO DEL TRÁFICO Y DECISIÓN",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color=("gray40", "gray65"),
        ).pack(anchor="w")
        self.lbl_estado_vial = ctk.CTkLabel(
            izquierda,
            text="—",
            font=ctk.CTkFont(size=32, weight="bold"),
        )
        self.lbl_estado_vial.pack(anchor="w")
        self.lbl_confianza = ctk.CTkLabel(izquierda, text="", font=ctk.CTkFont(size=14, weight="bold"))
        self.lbl_confianza.pack(anchor="w")
        self.lbl_descripcion = ctk.CTkLabel(
            izquierda,
            text="",
            wraplength=360,
            justify="left",
            text_color=("gray35", "gray70"),
            font=ctk.CTkFont(size=12),
        )
        self.lbl_descripcion.pack(anchor="w", pady=(4, 0))

        derecha = ctk.CTkFrame(resultado, fg_color="transparent")
        derecha.grid(row=0, column=1, sticky="ew", padx=22, pady=14)
        derecha.columnconfigure(1, weight=1)
        ctk.CTkLabel(
            derecha,
            text="PROBABILIDAD POR ESTADO DE LA VÍA",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color=("gray40", "gray65"),
        ).grid(row=0, column=0, columnspan=3, sticky="w")

        self.barras = {}
        for i, (estado, (color, _)) in enumerate(ESTADOS_INFO.items(), start=1):
            ctk.CTkLabel(
                derecha,
                text=estado,
                width=115,
                anchor="w",
                font=ctk.CTkFont(size=13, weight="bold"),
            ).grid(row=i, column=0, pady=5)
            barra = ctk.CTkProgressBar(derecha, height=14, progress_color=color)
            barra.set(0)
            barra.grid(row=i, column=1, sticky="ew", padx=10)
            porcentaje = ctk.CTkLabel(derecha, text="0 %", width=55, anchor="e", font=ctk.CTkFont(size=13))
            porcentaje.grid(row=i, column=2)
            self.barras[estado] = (barra, porcentaje)

    def _crear_tarjeta_kpi(self, parent, row, col, titulo, valor_ini, sub_ini):
        card = ctk.CTkFrame(parent, fg_color=("gray90", "gray17"))
        card.grid(row=row, column=col, sticky="ew", padx=6, pady=4)
        ctk.CTkLabel(
            card,
            text=titulo,
            font=ctk.CTkFont(size=10, weight="bold"),
            text_color=("gray40", "gray65"),
        ).pack(anchor="w", padx=12, pady=(8, 0))
        lbl_val = ctk.CTkLabel(
            card,
            text=valor_ini,
            font=ctk.CTkFont(size=22, weight="bold"),
        )
        lbl_val.pack(anchor="w", padx=12, pady=(0, 0))
        lbl_sub = ctk.CTkLabel(
            card,
            text=sub_ini,
            font=ctk.CTkFont(size=11),
            text_color=("gray40", "gray65"),
        )
        lbl_sub.pack(anchor="w", padx=12, pady=(0, 8))
        return lbl_val, lbl_sub

    # ------------------------------------------------------------------ Pestaña 2: Intersección de 4 Accesos
    def _construir_tab_interseccion(self, parent):
        parent.columnconfigure(0, weight=1)

        encabezado = ctk.CTkFrame(parent)
        encabezado.grid(row=0, column=0, sticky="ew", padx=10, pady=(8, 12))
        ctk.CTkLabel(
            encabezado,
            text="Control Semafórico Adaptativo · Intersección de 4 Accesos (Sección 6.1 y 6.2)",
            font=ctk.CTkFont(size=18, weight="bold"),
        ).pack(anchor="w", padx=16, pady=(12, 2))
        ctk.CTkLabel(
            encabezado,
            text=(
                "Asigna un estado o analiza una foto de cámara para cada acceso (Norte, Sur, Este, Oeste). "
                "El sistema reparte el ciclo de 120 s (4 s perdidos por fase, verde mínimo 10 s) en proporción a la demanda "
                "(Fluido=1, Moderado=2, Congestionado=4) y lo compara con el reparto fijo tradicional (26 s por acceso)."
            ),
            wraplength=880,
            justify="left",
            text_color=("gray35", "gray70"),
        ).pack(anchor="w", padx=16, pady=(0, 12))

        grilla = ctk.CTkFrame(parent)
        grilla.grid(row=1, column=0, sticky="ew", padx=10, pady=6)
        grilla.columnconfigure((0, 1, 2, 3), weight=1)

        for idx, acc in enumerate(core.ACCESOS):
            card = ctk.CTkFrame(grilla, fg_color=("gray90", "gray17"))
            card.grid(row=0, column=idx, sticky="nsew", padx=8, pady=12)

            ctk.CTkLabel(
                card,
                text=f"ACCESO {acc.upper()}",
                font=ctk.CTkFont(size=13, weight="bold"),
            ).pack(pady=(14, 6))

            cmb = ctk.CTkOptionMenu(
                card,
                values=core.CLASES,
                command=lambda val, a=acc: self._cambiar_acceso_manual(a, val),
            )
            cmb.set(self.accesos_estado[acc])
            cmb.pack(padx=14, pady=4, fill="x")

            btn_foto = ctk.CTkButton(
                card,
                text="📷 Analizar cámara…",
                fg_color="transparent",
                border_width=1,
                text_color=("gray10", "gray90"),
                command=lambda a=acc: self._cargar_foto_acceso(a),
            )
            btn_foto.pack(padx=14, pady=(4, 8), fill="x")

            lbl_info_foto = ctk.CTkLabel(
                card,
                text="Asignación manual / ejemplo",
                font=ctk.CTkFont(size=11),
                text_color=("gray40", "gray65"),
            )
            lbl_info_foto.pack(pady=(0, 6))

            lbl_verde = ctk.CTkLabel(
                card,
                text="— s",
                font=ctk.CTkFont(size=30, weight="bold"),
            )
            lbl_verde.pack(pady=(4, 2))

            lbl_vs_fijo = ctk.CTkLabel(
                card,
                text="Reparto fijo: 26.0 s",
                font=ctk.CTkFont(size=12),
                text_color=("gray40", "gray65"),
            )
            lbl_vs_fijo.pack(pady=(0, 10))

            barra_v = ctk.CTkProgressBar(card, height=12)
            barra_v.pack(padx=14, pady=(0, 16), fill="x")

            self.accesos_widgets[acc] = {
                "cmb": cmb,
                "lbl_info": lbl_info_foto,
                "lbl_verde": lbl_verde,
                "lbl_vs": lbl_vs_fijo,
                "barra": barra_v,
            }

        # Resumen de ciclo abajo
        resumen_ciclo = ctk.CTkFrame(parent)
        resumen_ciclo.grid(row=2, column=0, sticky="ew", padx=10, pady=12)
        self.lbl_resumen_interseccion = ctk.CTkLabel(
            resumen_ciclo,
            text="",
            font=ctk.CTkFont(size=14, weight="bold"),
            justify="left",
        )
        self.lbl_resumen_interseccion.pack(anchor="w", padx=18, pady=14)

        self._recalcular_interseccion()

    def _cambiar_acceso_manual(self, acceso, nuevo_estado):
        self.accesos_estado[acceso] = nuevo_estado
        self.accesos_widgets[acceso]["lbl_info"].configure(text="Selección manual")
        self._recalcular_interseccion()

    def _cargar_foto_acceso(self, acceso):
        if not self.modelo_listo:
            return
        ruta = filedialog.askopenfilename(
            title=f"Seleccionar imagen para Acceso {acceso}",
            filetypes=[("Imágenes de tráfico", "*.jpg *.jpeg *.png *.webp *.bmp *.heic")],
        )
        if not ruta:
            return
        s = core.analizar_a_json(ruta)
        if not s["ok"] or s["estado"] is None:
            self.accesos_widgets[acceso]["lbl_info"].configure(
                text=f"⚠ {s.get('mensaje', 'Sin estado válido')[:32]}",
            )
            return
        est = s["estado"]
        self.accesos_estado[acceso] = est
        self.accesos_widgets[acceso]["cmb"].set(est)
        self.accesos_widgets[acceso]["lbl_info"].configure(
            text=f"{os.path.basename(ruta)[:18]} ({s['n_vehiculos']} veh · {s['confianza']:.0%})"
        )
        self._recalcular_interseccion()

    def _recalcular_interseccion(self):
        estados = [self.accesos_estado[a] for a in core.ACCESOS]
        verdes = core.asignar_verde(estados, ciclo=120, perdido=4, gmin=10)
        fijo = 120 / 4 - 4  # 26 s

        for acc, est, v in zip(core.ACCESOS, estados, verdes):
            w = self.accesos_widgets[acc]
            color = ESTADOS_INFO[est][0]
            dif = v - fijo
            signo = "+" if dif >= 0 else ""
            w["lbl_verde"].configure(text=f"{v:.1f} s", text_color=color)
            w["lbl_vs"].configure(text=f"Fijo: {fijo:.0f} s ({signo}{dif:.1f} s)")
            w["barra"].configure(progress_color=color)
            w["barra"].set(min(1.0, v / 74.0))

        detalle_txt = "  |  ".join(
            f"{a} ({self.accesos_estado[a]}): {v:.1f} s" for a, v in zip(core.ACCESOS, verdes)
        )
        self.lbl_resumen_interseccion.configure(
            text=f"⏱️  Ciclo total: 120 s (104 s efectivos + 16 s perdidos)   →   {detalle_txt}"
        )

    # ------------------------------------------------------------------ Pestaña 3: Video y Lote CSV
    def _construir_tab_video(self, parent):
        parent.columnconfigure(0, weight=3)
        parent.columnconfigure(1, weight=2)
        parent.rowconfigure(1, weight=1)

        barra_vid = ctk.CTkFrame(parent)
        barra_vid.grid(row=0, column=0, columnspan=2, sticky="ew", padx=6, pady=(4, 8))

        self.btn_cargar_video = ctk.CTkButton(
            barra_vid,
            text="🎬  Procesar video MP4 (ByteTrack + Alertas)…",
            font=ctk.CTkFont(size=13, weight="bold"),
            command=self.iniciar_procesamiento_video,
        )
        self.btn_cargar_video.pack(side="left", padx=12, pady=8)

        self.btn_detener_video = ctk.CTkButton(
            barra_vid,
            text="⏹ Detener",
            width=90,
            fg_color="#EF4444",
            hover_color="#DC2626",
            state="disabled",
            command=self._solicitar_detener_video,
        )
        self.btn_detener_video.pack(side="left", padx=4, pady=8)

        self.btn_clasificar_carpeta = ctk.CTkButton(
            barra_vid,
            text="📁  Clasificar carpeta completa a CSV (6.4)…",
            fg_color="transparent",
            border_width=1,
            text_color=("gray10", "gray90"),
            command=self.ejecutar_clasificacion_carpeta,
        )
        self.btn_clasificar_carpeta.pack(side="right", padx=12, pady=8)

        # Visor de video a la izquierda
        marco_visor = ctk.CTkFrame(parent)
        marco_visor.grid(row=1, column=0, sticky="nsew", padx=(6, 6), pady=4)
        marco_visor.columnconfigure(0, weight=1)
        marco_visor.rowconfigure(0, weight=1)

        self.lbl_video_preview = ctk.CTkLabel(
            marco_visor,
            text=(
                "Selecciona un archivo de video (.mp4) para ejecutar el seguimiento multi-objeto (ByteTrack),\n"
                "suavizado temporal (ventana de 5 mediciones), recomendación dinámica de verde\n"
                "y detección de ALERTA por congestión persistente."
            ),
            font=ctk.CTkFont(size=13),
            text_color=("gray45", "gray60"),
        )
        self.lbl_video_preview.grid(row=0, column=0, sticky="nsew", padx=10, pady=10)

        self.progreso_video = ctk.CTkProgressBar(marco_visor, height=12)
        self.progreso_video.set(0)
        self.progreso_video.grid(row=1, column=0, sticky="ew", padx=16, pady=(0, 12))

        # Bitácora CSV en vivo a la derecha
        marco_log = ctk.CTkFrame(parent)
        marco_log.grid(row=1, column=1, sticky="nsew", padx=(2, 6), pady=4)
        marco_log.columnconfigure(0, weight=1)
        marco_log.rowconfigure(1, weight=1)

        ctk.CTkLabel(
            marco_log,
            text="BITÁCORA DE AUDITORÍA (registro_trafico.csv)",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color=("gray40", "gray65"),
        ).grid(row=0, column=0, padx=12, pady=(10, 4), sticky="w")

        self.txt_log_video = ctk.CTkTextbox(
            marco_log,
            font=ctk.CTkFont(family="Consolas", size=12),
        )
        self.txt_log_video.grid(row=1, column=0, sticky="nsew", padx=10, pady=(2, 10))
        self.txt_log_video.insert(
            "1.0",
            "t_s | veh | PCE  | ocup | estado         | verde | alerta | únicos\n"
            + "-" * 68
            + "\n",
        )
        self.txt_log_video.configure(state="disabled")

    def _crear_barra_estado(self):
        self.estado = ctk.CTkLabel(
            self,
            text="⏳  Cargando YOLO12, U-Net y clasificador en segundo plano…",
            anchor="w",
            text_color=("gray40", "gray65"),
            font=ctk.CTkFont(size=12),
        )
        self.estado.grid(row=1, column=1, sticky="ew", padx=24, pady=(0, 8))

    # ------------------------------------------------------------------ lógica y eventos
    def _cargar_modelo(self):
        try:
            core.cargar_modelo()
            self.metricas = core.leer_metricas()
            self.after(0, self._modelo_cargado)
        except Exception as error:  # noqa: BLE001
            mensaje = str(error)
            self.after(0, lambda: self._mostrar_error(mensaje))

    def _modelo_cargado(self):
        self.modelo_listo = True
        self._poblar_tarjeta_metricas()
        self.btn_subir_img.configure(state="normal")
        for btn in self.botones_ejemplo:
            btn.configure(state="normal")
        self.estado.configure(text="✅  Sistema YOLO12 + U-Net listo para inferencia")
        # Cargar el primer ejemplo automáticamente si existe
        for est, archivo in EJEMPLOS.items():
            if (core.CARPETA_EJEMPLOS / archivo).exists():
                self.cargar_ejemplo(est)
                break

    def _mostrar_error(self, mensaje):
        self.estado.configure(text=f"❌  {mensaje}", text_color="#EF4444")

    def cargar_ejemplo(self, estado):
        if not self.modelo_listo:
            return
        ruta = core.CARPETA_EJEMPLOS / EJEMPLOS[estado]
        if not ruta.exists():
            self._mostrar_error(f"No se encontró la imagen de ejemplo: {ruta.name}")
            return
        self.tabs.set("1 · Análisis de Vía y Explorador")
        self.analizar_ruta(str(ruta))

    def seleccionar_imagen(self):
        if not self.modelo_listo:
            return
        ruta = filedialog.askopenfilename(
            title="Seleccionar imagen de vía o cámara de tráfico",
            filetypes=[("Imágenes soportadas", "*.jpg *.jpeg *.png *.webp *.bmp *.heic"), ("Todos los archivos", "*.*")],
        )
        if ruta:
            self.tabs.set("1 · Análisis de Vía y Explorador")
            self.analizar_ruta(ruta)

    def analizar_ruta(self, ruta):
        self.ruta_actual = ruta
        self.estado.configure(text=f"⏳  Analizando {os.path.basename(ruta)}…", text_color=("gray40", "gray65"))
        self.update_idletasks()

        salida, _, _, datos_exp = core.analizar_completo(ruta)
        self.salida_actual = salida
        self.datos_explorador = datos_exp

        if not salida["ok"]:
            self.lbl_estado_vial.configure(text="Entrada Inválida", text_color="#EF4444")
            self.lbl_confianza.configure(text=f"Código: {salida['error']}")
            self.lbl_descripcion.configure(text=salida["mensaje"])
            for barra, porcentaje in self.barras.values():
                barra.set(0)
                porcentaje.configure(text="0 %")
            self._mostrar_error(salida["mensaje"])
            return

        # Actualizar tarjetas KPI
        self.kpi_veh[0].configure(text=str(salida["n_vehiculos"]))
        self.kpi_veh[1].configure(text=f"Latencia: {salida['latencia_ms']:.0f} ms")
        self.kpi_pce[0].configure(text=f"{salida['pce']:.1f}")
        self.kpi_pce[1].configure(text="Auto=1 · Moto=0.5 · Bus=2.5")
        self.kpi_ocup[0].configure(text=f"{salida['ocupacion']:.1%}")
        self.kpi_ocup[1].configure(text=f"Cobertura cajas: {salida['cobertura']:.1%}")

        verde = salida["verde_recomendado_s"]
        self.kpi_verde[0].configure(text=f"{verde} s" if verde is not None else "Revisar")
        self.kpi_verde[1].configure(
            text="⚠ Requiere revisión" if salida["requiere_revision"] else "Control automático OK"
        )

        # Actualizar resultado principal y barras
        estado = salida["estado"]
        probs = salida["probabilidades"]
        if estado is None:
            self.lbl_estado_vial.configure(text="SIN ESTADO (0 veh.)", text_color="#F59E0B")
            self.lbl_confianza.configure(text="Regla de seguridad activada")
            self.lbl_descripcion.configure(text=salida["mensaje"])
        else:
            color, desc = ESTADOS_INFO.get(estado, ("gray50", ""))
            texto_est = f"Vía {estado}" + (" (⚠ Revisar)" if salida["requiere_revision"] else "")
            self.lbl_estado_vial.configure(text=texto_est, text_color=color)
            self.lbl_confianza.configure(
                text=f"Confianza: {salida['confianza']:.0%}   ·   Verde recomendado: {verde} s"
            )
            self.lbl_descripcion.configure(
                text=salida["mensaje"] if salida["requiere_revision"] else desc
            )

        for nombre, (barra, porcentaje) in self.barras.items():
            p = probs.get(nombre, 0.0)
            barra.set(p)
            porcentaje.configure(text=f"{p:.0%}")

        self._actualizar_filtros_vista()
        self.estado.configure(
            text=f"✅  {os.path.basename(ruta)} procesada en {salida['latencia_ms']:.1f} ms",
            text_color=("gray40", "gray65"),
        )

    def _actualizar_filtros_vista(self, _=None):
        if not self.datos_explorador or not self.salida_actual:
            return
        modo_str = self.seg_vista.get()
        modo = (
            "cajas"
            if modo_str == "Cajas YOLO12"
            else ("unet" if modo_str == "Ocupación U-Net" else "ambos")
        )
        tipo = self.cmb_tipo.get()
        color = self.cmb_color.get()

        img_anotada, mostrados, total, tabla = core.renderizar_vista(
            self.datos_explorador, tipo=tipo, color=color, modo_vista=modo
        )

        # Escalar proporcionalmente para encajar en el visor
        pil_im = Image.fromarray(img_anotada)
        max_w, max_h = 560, 360
        r = min(max_w / pil_im.width, max_h / pil_im.height)
        nw, nh = max(1, int(pil_im.width * r)), max(1, int(pil_im.height * r))
        self._ctk_img_actual = ctk.CTkImage(light_image=pil_im, dark_image=pil_im, size=(nw, nh))
        self.lbl_imagen.configure(image=self._ctk_img_actual, text="")

        nombre_arch = os.path.basename(self.ruta_actual) if self.ruta_actual else "Imagen"
        self.lbl_pie_imagen.configure(
            text=f"{nombre_arch}  ·  Mostrando {mostrados} de {total} vehículos (Filtro: {tipo} / {color})"
        )

        # Actualizar cuadro de texto con tabla Tipo × Color y JSON del contrato 6.0
        self.txt_detalle.configure(state="normal")
        self.txt_detalle.delete("1.0", "end")
        if not tabla.empty:
            self.txt_detalle.insert("end", "=== VEHÍCULOS POR TIPO Y COLOR ===\n")
            self.txt_detalle.insert("end", tabla.to_string() + "\n\n")
        else:
            self.txt_detalle.insert("end", "=== SIN VEHÍCULOS DETECTADOS ===\n\n")

        resumen_json = dict(self.salida_actual)
        dets = resumen_json.get("detecciones", [])
        if len(dets) > 4:
            resumen_json["detecciones"] = dets[:4] + [f"... ({len(dets)} vehículos en total)"]
        self.txt_detalle.insert("end", "=== SALIDA analizar_a_json (SECCIÓN 6.0) ===\n")
        self.txt_detalle.insert("end", json.dumps(resumen_json, indent=2, ensure_ascii=False))
        self.txt_detalle.configure(state="disabled")

    def exportar_resultado_actual(self):
        if not self.salida_actual:
            return
        ruta_csv = filedialog.asksaveasfilename(
            title="Guardar registro de auditoría en CSV",
            defaultextension=".csv",
            initialfile="registro_trafico_imagen.csv",
            filetypes=[("Archivo CSV", "*.csv"), ("Archivo JSON", "*.json")],
        )
        if not ruta_csv:
            return
        if ruta_csv.lower().endswith(".json"):
            Path(ruta_csv).write_text(json.dumps(self.salida_actual, indent=2, ensure_ascii=False), encoding="utf-8")
        else:
            s = self.salida_actual
            fila = dict(
                fecha=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                archivo=os.path.basename(self.ruta_actual or ""),
                ok=s["ok"],
                estado=s.get("estado"),
                confianza=s.get("confianza"),
                n_vehiculos=s.get("n_vehiculos"),
                pce=s.get("pce"),
                cobertura=s.get("cobertura"),
                ocupacion=s.get("ocupacion"),
                verde_recomendado_s=s.get("verde_recomendado_s"),
                requiere_revision=int(s.get("requiere_revision", True)),
                mensaje=s.get("mensaje"),
            )
            import pandas as pd

            pd.DataFrame([fila]).to_csv(ruta_csv, index=False)
        self.estado.configure(text=f"💾  Resultado exportado en: {ruta_csv}")

    # ------------------------------------------------------------------ Procesamiento de Video y Carpeta
    def iniciar_procesamiento_video(self):
        if not self.modelo_listo or self.video_procesando:
            return
        ruta = filedialog.askopenfilename(
            title="Seleccionar video de tráfico (.mp4)",
            filetypes=[("Videos de tráfico", "*.mp4 *.avi *.mov *.mkv"), ("Todos los archivos", "*.*")],
        )
        if not ruta:
            return

        self.video_procesando = True
        self.video_detener = False
        self.btn_cargar_video.configure(state="disabled")
        self.btn_detener_video.configure(state="normal")
        self.progreso_video.set(0)

        self.txt_log_video.configure(state="normal")
        self.txt_log_video.delete("1.0", "end")
        self.txt_log_video.insert(
            "end",
            f"Archivo: {os.path.basename(ruta)}\n"
            "t_s   | veh | PCE  | ocup | estado         | verde | alerta | únicos\n"
            + "-" * 70
            + "\n",
        )
        self.txt_log_video.configure(state="disabled")

        threading.Thread(target=self._hilo_video, args=(ruta,), daemon=True).start()

    def _solicitar_detener_video(self):
        self.video_detener = True

    def _hilo_video(self, ruta):
        def callback_progreso(prog, frame_rgb, fila):
            self.after(0, lambda: self._actualizar_ui_video(prog, frame_rgb, fila))

        try:
            df_log, out_vid, out_csv = core.procesar_video(
                ruta,
                stride=5,
                ventana=5,
                max_seg=60,
                tracking=True,
                al_progreso=callback_progreso,
                detener_flag=lambda: self.video_detener,
            )
            self.ultimo_df_video = df_log
            self.ultima_ruta_video_out = out_vid
            self.ultima_ruta_csv_out = out_csv
            self.after(0, lambda: self._fin_video(out_vid, out_csv, len(df_log)))
        except Exception as e:  # noqa: BLE001
            msg = str(e)
            self.after(0, lambda: self._error_video(msg))

    def _actualizar_ui_video(self, prog, frame_rgb, fila):
        self.progreso_video.set(prog)
        if frame_rgb is not None:
            pil_im = Image.fromarray(frame_rgb)
            self._ctk_img_video = ctk.CTkImage(light_image=pil_im, dark_image=pil_im, size=(540, 304))
            self.lbl_video_preview.configure(image=self._ctk_img_video, text="")
        if fila is not None:
            al_txt = "🚨 SÍ" if fila["alerta"] else "no"
            linea = (
                f"{fila['t_s']:5.1f} | {fila['n_veh']:3d} | {fila['pce']:4.1f} | "
                f"{fila['ocupacion']:3.0%} | {fila['estado']:<14} | {fila['verde_recomendado_s']:3d} s | "
                f"{al_txt:<6} | {fila['vehiculos_unicos_acum']}\n"
            )
            self.txt_log_video.configure(state="normal")
            self.txt_log_video.insert("end", linea)
            self.txt_log_video.see("end")
            self.txt_log_video.configure(state="disabled")

    def _fin_video(self, out_vid, out_csv, n_med):
        self.video_procesando = False
        self.btn_cargar_video.configure(state="normal")
        self.btn_detener_video.configure(state="disabled")
        self.progreso_video.set(1.0)
        self.txt_log_video.configure(state="normal")
        self.txt_log_video.insert(
            "end",
            "\n" + "=" * 70 + f"\n✅ Finalizado ({n_med} mediciones).\nVideo: {out_vid}\nCSV:   {out_csv}\n",
        )
        self.txt_log_video.see("end")
        self.txt_log_video.configure(state="disabled")
        self.estado.configure(text=f"✅  Video procesado y guardado junto con {os.path.basename(out_csv)}")

    def _error_video(self, msg):
        self.video_procesando = False
        self.btn_cargar_video.configure(state="normal")
        self.btn_detener_video.configure(state="disabled")
        self._mostrar_error(f"Error en video: {msg}")

    def ejecutar_clasificacion_carpeta(self):
        if not self.modelo_listo:
            return
        carpeta = filedialog.askdirectory(title="Seleccionar carpeta con imágenes de tráfico")
        if not carpeta:
            return
        archivos = [
            os.path.join(carpeta, f)
            for f in sorted(os.listdir(carpeta))
            if f.lower().endswith(core.EXT)
        ]
        if not archivos:
            self._mostrar_error("La carpeta seleccionada no contiene imágenes soportadas.")
            return

        salida_csv = os.path.join(carpeta, "clasificacion_automatica.csv")
        self.estado.configure(text=f"⏳  Clasificando {len(archivos)} imágenes de la carpeta…")
        self.update_idletasks()

        df = core.clasificar_carpeta(archivos, salida_csv=salida_csv)
        self.txt_log_video.configure(state="normal")
        self.txt_log_video.delete("1.0", "end")
        self.txt_log_video.insert(
            "end",
            f"=== CLASIFICACIÓN AUTOMÁTICA DE CARPETA (SECCIÓN 6.4) ===\n"
            f"Carpeta: {carpeta}\n"
            f"CSV guardado en: {salida_csv}\n\n"
            + df[["archivo", "estado", "confianza", "n_veh", "pce", "ocupacion", "verde_recomendado_s"]].to_string(
                index=False
            )
            + "\n",
        )
        self.txt_log_video.configure(state="disabled")
        self.estado.configure(text=f"✅  Clasificadas {len(df)} imágenes → {salida_csv}")

    def _cambiar_tema(self, opcion):
        ctk.set_appearance_mode({"Claro": "light", "Oscuro": "dark"}.get(opcion, "system"))

    def _acerca_de(self):
        ventana = ctk.CTkToplevel(self)
        ventana.title("Acerca de")
        ventana.geometry("430x260")
        ventana.resizable(False, False)
        ventana.transient(self)
        ventana.after(100, ventana.grab_set)
        ctk.CTkLabel(
            ventana,
            text=f"🚦 {APP_NOMBRE} {APP_VERSION}",
            font=ctk.CTkFont(size=18, weight="bold"),
        ).pack(pady=(20, 6))
        ctk.CTkLabel(
            ventana,
            justify="center",
            text=(
                "Monitoreo inteligente del estado del tráfico con YOLO12 y U-Net:\n"
                "de la detección de vehículos a la decisión semafórica.\n\n"
                "Universidad Autónoma de Occidente · 2026-2\n"
                "Profesor: Nicolas Llanos Neuta\n"
                "Integrantes: Santiago Duque Valencia · Wilson Navia · Juan David Velasco\n\n"
                "Interfaz: CustomTkinter · Empaquetado: PyInstaller & Inno Setup"
            ),
        ).pack(padx=16)
        ctk.CTkButton(ventana, text="Cerrar", width=100, command=ventana.destroy).pack(pady=16)


def preparar_windows():
    """Ajustes que solo aplican en Windows."""
    if sys.platform != "win32":
        return
    import ctypes

    ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("MonitorTrafico.App")


def main():
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w")

    preparar_windows()
    App().mainloop()


if __name__ == "__main__":
    import multiprocessing

    multiprocessing.freeze_support()
    main()
