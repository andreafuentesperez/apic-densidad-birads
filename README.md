# Clasificación automática de la densidad mamaria y la categoría BI-RADS en mamografía mediante deep learning

Proyecto de la asignatura **Análisis y procesado de imágenes clínicas** (Grado en Ingeniería Biomédica, Universidad de Alicante, curso 2026-27).

**Autoras:** Andrea Fuentes y Laura Rodríguez · Grupo 01

## Descripción

Sistema que, a partir de las vistas craneocaudal (CC) y mediolateral oblicua (MLO) de cada mama, clasifica a la vez:

- la **densidad mamaria** (A–D), y
- la **categoría BI-RADS** (1–5),

mediante una red **EfficientNet-B0 multivista y multitarea**. Se compara con un **método clásico** (características de intensidad y textura con Random Forest y SVM) y se analiza si el rendimiento empeora en las mamas densas (efecto de enmascaramiento).

### Resultados principales (test, 2.000 mamas)

| | Red | Random Forest | SVM |
|---|---|---|---|
| Kappa ponderado (densidad) | **0,675** | 0,588 | 0,565 |
| AUC densa / no densa | **0,968** | 0,944 | 0,951 |

- BI-RADS: kappa ponderado 0,539; 21 de 23 mamas BI-RADS 5 detectadas.
- Sensibilidad para mamas sospechosas (BI-RADS 3–5): 89 % en A+B, 60 % en C y 35 % en D.

## Datos

Se usa **VinDr-Mammo** (Nguyen et al., *Scientific Data*, 2023), disponible en PhysioNet:
<https://physionet.org/content/vindr-mammo/1.0.0/>

> **Este repositorio no contiene imágenes, etiquetas ni ningún otro dato del conjunto.** Su acceso requiere acreditación en PhysioNet y la firma de un acuerdo de uso de datos que prohíbe redistribuirlo. Para reproducir el trabajo hay que solicitar el acceso y descargarlo desde PhysioNet.

## Estructura del repositorio

```
├── README.md
├── requirements.txt
├── src/
│   ├── preprocesado.py        # DICOM → PNG 1024×512, máscara y partición
│   ├── caracteristicas.py     # 19 características del método clásico
│   └── evaluacion.py          # Métricas, intervalos de confianza por bootstrap y agrupaciones clínicas
└── notebooks/
    ├── 1_exploracion.ipynb    # Análisis exploratorio de las etiquetas
    ├── 2_metodo_clasico.ipynb # Random Forest y SVM
    ├── 3_deep_learning.ipynb  # Red multivista y multitarea (todas las versiones: desbalanceo, CORN, 3 clases y test)
    ├── 4_gradcam.ipynb        # Mapas de interpretabilidad
    └── 5_evaluacion_final.ipynb  # Comparación en test y análisis por densidad
```

## Cómo reproducirlo

1. Descargar VinDr-Mammo desde PhysioNet (ZIP completo, 50,7 GB).
2. Instalar las dependencias: `pip install -r requirements.txt`
3. Preprocesar las imágenes (en local, leyendo directamente del ZIP):
   `python src/preprocesado.py --zip ruta/al/vindr-mammo.zip --csv carpeta/con/los/csv --salida vindr_preprocesado`
4. Subir a una carpeta `APIC` de Google Drive la salida del preprocesado y los archivos de `src/` (los cuadernos los importan desde ahí).
5. Ejecutar los cuadernos en orden en Google Colab (GPU T4 para `3_deep_learning` y `4_gradcam`). Los experimentos de `3_deep_learning` se eligen con las variables de configuración del principio (`CORRECCION`, `ORDINAL`, `DENSIDAD_3_CLASES` y `EVALUAR_TEST`).

Los cuadernos se publican sin resultados para no redistribuir imágenes del conjunto de datos.

## Referencias principales

- Nguyen H. T. et al. VinDr-Mammo: A large-scale benchmark dataset for computer-aided diagnosis in full-field digital mammography. *Scientific Data*, 10:277, 2023.
- Tan M., Le Q. V. EfficientNet: Rethinking model scaling for convolutional neural networks. *ICML*, 2019.
- Shi X., Cao W., Raschka S. Deep neural networks for rank-consistent ordinal regression based on conditional probabilities. *Pattern Analysis and Applications*, 26(3):941–955, 2023.
- Selvaraju R. R. et al. Grad-CAM: Visual explanations from deep networks via gradient-based localization. *ICCV*, 2017.
