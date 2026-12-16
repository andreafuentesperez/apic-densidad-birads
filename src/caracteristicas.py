"""
Características del método clásico (sección 5.3 de la memoria).

Sobre la vista CC preprocesada y su máscara de la mama se calculan:
  - Porcentaje de tejido denso: fracción de píxeles de la mama que superan un
    umbral de Otsu calculado dentro de la propia mama.
  - Estadísticos del histograma dentro de la mama: media, desviación típica,
    asimetría, curtosis y percentiles.
  - Textura (GLCM): contraste, homogeneidad, energía y correlación.
"""

import numpy as np
from PIL import Image
from scipy.stats import kurtosis, skew
from skimage.feature import graycomatrix, graycoprops
from skimage.filters import threshold_otsu

NIVELES = 64                     # niveles de gris para la GLCM
DISTANCIAS = [1, 3]              # píxeles
ANGULOS = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
PERCENTILES = [5, 25, 50, 75, 95]


def caracteristicas_mama(ruta_img, ruta_mascara):
    img = np.asarray(Image.open(ruta_img), dtype=np.float32) / 255.0
    mascara = np.asarray(Image.open(ruta_mascara)) > 0
    valores = img[mascara]

    c = {}
    # 1. Porcentaje de tejido denso (Otsu dentro de la mama)
    umbral = threshold_otsu(valores)
    c["porcentaje_denso"] = 100 * (valores > umbral).mean()
    c["umbral_otsu"] = umbral

    # 2. Estadísticos del histograma
    c["media"] = valores.mean()
    c["desviacion"] = valores.std()
    c["asimetria"] = skew(valores)
    c["curtosis"] = kurtosis(valores)
    for p, v in zip(PERCENTILES, np.percentile(valores, PERCENTILES)):
        c[f"percentil_{p}"] = v

    # 3. Textura GLCM, solo con píxeles de la mama: el fondo se codifica como
    #    nivel 0 y se descarta antes de calcular los descriptores
    cuant = np.zeros(img.shape, dtype=np.uint8)
    cuant[mascara] = 1 + np.minimum((img[mascara] * NIVELES).astype(int), NIVELES - 1)
    glcm = graycomatrix(cuant, DISTANCIAS, ANGULOS, levels=NIVELES + 1, symmetric=True)
    glcm = glcm[1:, 1:, :, :].astype(np.float64)
    glcm /= glcm.sum(axis=(0, 1), keepdims=True) + 1e-12
    for prop in ["contrast", "homogeneity", "energy", "correlation"]:
        nombre = {"contrast": "contraste", "homogeneity": "homogeneidad",
                  "energy": "energia", "correlation": "correlacion"}[prop]
        valores_prop = graycoprops(glcm, prop)  # (distancias x ángulos)
        for k, d in enumerate(DISTANCIAS):
            c[f"{nombre}_d{d}"] = valores_prop[k].mean()  # media de los 4 ángulos
    return c
