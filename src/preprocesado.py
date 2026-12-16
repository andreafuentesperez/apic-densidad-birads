"""
Preprocesado de VinDr-Mammo (sección 5.2 de la memoria).

Lee los DICOM directamente desde el ZIP descargado de PhysioNet (sin
descomprimirlo) y, para cada imagen:
  1. Lectura e inversión: aplica la ventana de la cabecera DICOM e invierte
     las imágenes MONOCHROME1 (Planmed).
  2. Segmentación de la mama: umbral de Otsu + componente conexa mayor
     (elimina el fondo y las etiquetas impresas). Se calcula sobre los
     valores originales, antes de la ventana, para no perder el borde.
  3. Orientación común: refleja las mamas derechas según la lateralidad del
     DICOM, para que todas tengan la pared torácica a la izquierda.
  4. Recorte y redimensionado: recorta el rectángulo de la mama y lo
     redimensiona a 1024 x 512 manteniendo la proporción (con relleno negro).
  (5. La normalización a [0, 1] y con la media/desviación de ImageNet se hace
      al cargar las imágenes en el entrenamiento, no aquí.)

Además, crea la partición de validación (sección 5.1): se separa del
entrenamiento agrupando por estudio y estratificando a la vez por densidad y
BI-RADS. El test oficial no se toca.

Uso (desde la carpeta donde están este script y los tres CSV):
    python preprocesado.py --zip "C:/ruta/vindr-mammo-1.0.0.zip" --salida vindr_preprocesado
"""

import argparse
import io
import warnings
import random
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import pydicom
from PIL import Image
from scipy import ndimage
from skimage.filters import threshold_otsu
from skimage.measure import label
from sklearn.model_selection import StratifiedGroupKFold
from tqdm import tqdm

try:
    from pydicom.pixels import apply_voi_lut
except ImportError:  # versiones antiguas de pydicom
    from pydicom.pixel_data_handlers.util import apply_voi_lut

warnings.filterwarnings("ignore", category=UserWarning)

ALTO, ANCHO = 1024, 512  # tamaño final (sección 5.2)
SEMILLA = 42


# --------------------------------------------------------------------------
# Paso 1: lectura e inversión
# --------------------------------------------------------------------------
def leer_dicom(datos):
    dcm = pydicom.dcmread(io.BytesIO(datos))
    bruta = dcm.pixel_array.astype(np.float32)
    img = apply_voi_lut(dcm.pixel_array, dcm).astype(np.float32)  # ventana de la cabecera
    img = (img - img.min()) / (img.max() - img.min() + 1e-8)      # escala a [0, 1]
    bruta = (bruta - bruta.min()) / (bruta.max() - bruta.min() + 1e-8)
    if dcm.PhotometricInterpretation == "MONOCHROME1":  # Planmed: escala invertida
        img, bruta = 1.0 - img, 1.0 - bruta
    lateralidad = str(getattr(dcm, "ImageLaterality", "") or getattr(dcm, "Laterality", ""))
    # 'bruta' (sin ventana) se usa solo para segmentar: la ventana deja a 0 la
    # piel y la grasa del borde, y la mama quedaría recortada.
    return img, bruta, lateralidad.upper(), str(getattr(dcm, "Manufacturer", ""))


# --------------------------------------------------------------------------
# Paso 2: segmentación de la mama
# --------------------------------------------------------------------------
def segmentar_mama(bruta):
    # Otsu y componentes conexas sobre una versión reducida (mucho más rápido)
    peq = bruta[::4, ::4]
    mascara = peq > threshold_otsu(peq)
    etiquetas = label(mascara)
    if etiquetas.max() == 0:
        return np.ones_like(bruta, dtype=bool)
    mayor = np.argmax(np.bincount(etiquetas.ravel())[1:]) + 1
    mascara = ndimage.binary_fill_holes(etiquetas == mayor)
    # vuelve al tamaño original
    mascara = np.kron(mascara, np.ones((4, 4), dtype=bool))[: bruta.shape[0], : bruta.shape[1]]
    if mascara.shape != bruta.shape:
        completa = np.zeros(bruta.shape, dtype=bool)
        completa[: mascara.shape[0], : mascara.shape[1]] = mascara
        mascara = completa
    return mascara


# --------------------------------------------------------------------------
# Pasos 3 y 4: orientación, recorte y redimensionado
# --------------------------------------------------------------------------
def orientar_recortar(img, mascara, lateralidad):
    if lateralidad == "R":  # pared torácica siempre a la izquierda
        img, mascara = img[:, ::-1], mascara[:, ::-1]
    img = img * mascara  # fondo y etiquetas a negro

    filas, cols = np.where(mascara)
    img = img[filas.min(): filas.max() + 1, cols.min(): cols.max() + 1]
    mascara = mascara[filas.min(): filas.max() + 1, cols.min(): cols.max() + 1]

    escala = min(ALTO / img.shape[0], ANCHO / img.shape[1])
    nuevo = (max(1, round(img.shape[1] * escala)), max(1, round(img.shape[0] * escala)))
    img_r = Image.fromarray((img * 255).astype(np.uint8)).resize(nuevo, Image.BILINEAR)
    msk_r = Image.fromarray(mascara.astype(np.uint8) * 255).resize(nuevo, Image.NEAREST)

    # relleno: pegada a la izquierda (pared torácica) y centrada en vertical
    lienzo_i = Image.new("L", (ANCHO, ALTO), 0)
    lienzo_m = Image.new("L", (ANCHO, ALTO), 0)
    y0 = (ALTO - nuevo[1]) // 2
    lienzo_i.paste(img_r, (0, y0))
    lienzo_m.paste(msk_r, (0, y0))
    return lienzo_i, lienzo_m


# Comprobación de la orientación: la mitad izquierda debería tener más mama
def lado_correcto(mascara_png):
    m = np.asarray(mascara_png) > 0
    return m[:, : ANCHO // 2].sum() >= m[:, ANCHO // 2:].sum()


# --------------------------------------------------------------------------
# Procesado de una imagen (se ejecuta en paralelo)
# --------------------------------------------------------------------------
def procesar(args):
    ruta_zip, nombre_en_zip, image_id, lat_csv, dir_img, dir_msk = args
    salida_img = Path(dir_img) / f"{image_id}.png"
    salida_msk = Path(dir_msk) / f"{image_id}.png"
    if salida_img.exists() and salida_msk.exists():  # permite reanudar
        return image_id, "ya_existia", None
    try:
        with zipfile.ZipFile(ruta_zip) as z:
            datos = z.read(nombre_en_zip)
        img, bruta, lat_dicom, _ = leer_dicom(datos)
        lateralidad = lat_dicom if lat_dicom in ("L", "R") else lat_csv
        mascara = segmentar_mama(bruta)
        img_png, msk_png = orientar_recortar(img, mascara, lateralidad)
        img_png.save(salida_img)
        msk_png.save(salida_msk)
        aviso = None if lado_correcto(msk_png) else "orientacion_dudosa"
        return image_id, "ok", aviso
    except Exception as e:  # se registra y se sigue con las demás
        return image_id, "error", str(e)


# --------------------------------------------------------------------------
# Partición de validación (sección 5.1)
# --------------------------------------------------------------------------
def crear_particion(mamas, fraccion_val=0.2):
    test = mamas[mamas.split == "test"].copy()
    train = mamas[mamas.split == "training"].copy()
    estrato = train.density + "_" + train.birads.astype(str)
    sgkf = StratifiedGroupKFold(n_splits=round(1 / fraccion_val), shuffle=True, random_state=SEMILLA)
    _, idx_val = next(sgkf.split(train, estrato, groups=train.study_id))
    train["particion"] = "entrenamiento"
    train.iloc[idx_val, train.columns.get_loc("particion")] = "validacion"
    test["particion"] = "test"
    return pd.concat([train, test]).sort_values(["particion", "study_id", "laterality"])


# --------------------------------------------------------------------------
# Revisión visual: una lámina por fabricante (sección 5.2)
# --------------------------------------------------------------------------
def laminas_revision(meta, dir_img, dir_rev, n=12):
    for fabricante, grupo in meta.groupby("Manufacturer"):
        ids = [i for i in grupo.image_id if (Path(dir_img) / f"{i}.png").exists()]
        random.Random(SEMILLA).shuffle(ids)
        ids = ids[:n]
        if not ids:
            continue
        miniaturas = [Image.open(Path(dir_img) / f"{i}.png").resize((128, 256)) for i in ids]
        lamina = Image.new("L", (128 * 6, 256 * ((len(miniaturas) + 5) // 6)), 255)
        for k, mini in enumerate(miniaturas):
            lamina.paste(mini, ((k % 6) * 128, (k // 6) * 256))
        lamina.save(Path(dir_rev) / f"revision_{fabricante.replace(' ', '_')}.png")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--zip", required=True, help="ruta al ZIP de VinDr-Mammo")
    p.add_argument("--csv", default=".", help="carpeta con los tres CSV")
    p.add_argument("--salida", default="vindr_preprocesado")
    p.add_argument("--procesos", type=int, default=4)
    p.add_argument("--limite", type=int, default=0, help="procesar solo N imágenes (para probar)")
    a = p.parse_args()

    csv = Path(a.csv)
    salida = Path(a.salida)
    dir_img, dir_msk, dir_rev = salida / "imagenes", salida / "mascaras", salida / "revision"
    for d in (dir_img, dir_msk, dir_rev):
        d.mkdir(parents=True, exist_ok=True)

    anot = pd.read_csv(csv / "breast-level_annotations.csv")
    meta = pd.read_csv(csv / "metadata.csv").rename(columns={"SOP Instance UID": "image_id"})
    anot["density"] = anot.breast_density.str.replace("DENSITY ", "")
    anot["birads"] = anot.breast_birads.str.replace("BI-RADS ", "").astype(int)

    # Localiza cada DICOM dentro del ZIP por su nombre de archivo
    with zipfile.ZipFile(a.zip) as z:
        en_zip = {Path(n).stem: n for n in z.namelist() if n.lower().endswith(".dicom")}
    print(f"DICOM encontrados en el ZIP: {len(en_zip)}")

    tareas = [
        (a.zip, en_zip[r.image_id], r.image_id, r.laterality, str(dir_img), str(dir_msk))
        for r in anot.itertuples() if r.image_id in en_zip
    ]
    if a.limite:
        tareas = tareas[: a.limite]

    registro = []
    with ProcessPoolExecutor(max_workers=a.procesos) as ex:
        futuros = [ex.submit(procesar, t) for t in tareas]
        for f in tqdm(as_completed(futuros), total=len(futuros), desc="Preprocesando"):
            registro.append(f.result())
    reg = pd.DataFrame(registro, columns=["image_id", "estado", "detalle"])
    reg.to_csv(salida / "registro.csv", index=False)

    # Tabla final: una fila por mama, con sus dos vistas
    vistas = anot.pivot_table(index=["study_id", "laterality"], columns="view_position",
                              values="image_id", aggfunc="first").reset_index()
    vistas.columns.name = None
    mamas = anot.drop_duplicates(["study_id", "laterality"])[
        ["study_id", "laterality", "density", "birads", "split"]].merge(vistas, on=["study_id", "laterality"])
    mamas = mamas.merge(meta[["image_id", "Manufacturer"]], left_on="CC", right_on="image_id",
                        how="left").drop(columns="image_id")
    mamas = crear_particion(mamas)
    mamas = mamas.rename(columns={"CC": "imagen_cc", "MLO": "imagen_mlo", "Manufacturer": "fabricante"})
    mamas.to_csv(salida / "mamas.csv", index=False)

    laminas_revision(meta, dir_img, dir_rev)

    # Resumen
    print("\nResumen del preprocesado:")
    print(reg.estado.value_counts().to_string())
    print(f"Orientación dudosa: {(reg.detalle == 'orientacion_dudosa').sum()}")
    print("\nMamas por partición:")
    print(mamas.particion.value_counts().to_string())
    print("\nDensidad por partición:")
    print(pd.crosstab(mamas.density, mamas.particion).to_string())
    sin_mlo = mamas.imagen_mlo.isna().sum()
    if sin_mlo:
        print(f"\nAviso: {sin_mlo} mama(s) sin vista MLO (se excluirán del modelo multivista).")
    print(f"\nRevisa las láminas de '{dir_rev}' antes de entrenar.")


if __name__ == "__main__":  # necesario en Windows para el procesamiento en paralelo
    main()
