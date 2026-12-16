"""
Métricas de evaluación (sección 5.6 de la memoria).

Se usa igual para el método clásico y para el modelo de deep learning:

    from evaluacion import evaluar, agrupar_densidad, agrupar_birads
    res = evaluar(y_real, y_pred, prob, clases=["A", "B", "C", "D"], grupos=study_ids)

Métricas: F1 macro, exactitud balanceada, sensibilidad por clase, matriz de
confusión, kappa ponderado cuadrático y AUC de cada clase frente al resto.
Todas con intervalo de confianza del 95 % por bootstrap, remuestreando por estudio.
"""

import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import (balanced_accuracy_score, cohen_kappa_score, confusion_matrix,
                             f1_score, recall_score, roc_auc_score)

warnings.filterwarnings("ignore")


def metricas(y_real, y_pred, prob, clases):
    """Calcula todas las métricas una vez (sin intervalos)."""
    y_real, y_pred = np.asarray(y_real), np.asarray(y_pred)
    idx = {c: i for i, c in enumerate(clases)}
    r = {
        # F1 macro sobre las clases presentes (en un remuestreo puede faltar una clase escasa)
        "F1 macro": f1_score(y_real, y_pred, average="macro", zero_division=0,
                             labels=[c for c in clases if (y_real == c).any() or (y_pred == c).any()]),
        "Exactitud balanceada": balanced_accuracy_score(y_real, y_pred),
        "Kappa ponderado": cohen_kappa_score([idx[v] for v in y_real], [idx[v] for v in y_pred],
                                             labels=list(range(len(clases))), weights="quadratic"),
    }
    sens = recall_score(y_real, y_pred, labels=clases, average=None, zero_division=0)
    for c, s in zip(clases, sens):
        r[f"Sensibilidad {c}"] = s if (y_real == c).any() else np.nan
    if prob is not None:
        prob = np.asarray(prob)
        for i, c in enumerate(clases):
            positivos = (y_real == c)
            r[f"AUC {c}"] = (roc_auc_score(positivos, prob[:, i])
                             if 0 < positivos.sum() < len(positivos) else np.nan)
    return r


def evaluar(y_real, y_pred, prob=None, clases=None, grupos=None, n_boot=1000, semilla=42):
    """
    Devuelve una tabla con cada métrica, su valor y su IC del 95 % por bootstrap.
    - prob: matriz (n_mamas x n_clases) con la probabilidad de cada clase (para el AUC).
    - grupos: study_id de cada mama; el bootstrap remuestrea estudios completos.
    """
    y_real, y_pred = np.asarray(y_real), np.asarray(y_pred)
    prob = None if prob is None else np.asarray(prob)
    grupos = np.arange(len(y_real)) if grupos is None else np.asarray(grupos)

    base = metricas(y_real, y_pred, prob, clases)

    rng = np.random.default_rng(semilla)
    estudios = np.unique(grupos)
    filas_por_estudio = {g: np.where(grupos == g)[0] for g in estudios}
    remuestreos = []
    for _ in range(n_boot):
        elegidos = rng.choice(estudios, size=len(estudios), replace=True)
        idx = np.concatenate([filas_por_estudio[g] for g in elegidos])
        remuestreos.append(metricas(y_real[idx], y_pred[idx],
                                    None if prob is None else prob[idx], clases))
    boot = pd.DataFrame(remuestreos)

    tabla = pd.DataFrame({
        "Valor": pd.Series(base),
        "IC 95% inf": boot.quantile(0.025),
        "IC 95% sup": boot.quantile(0.975),
    })
    return tabla.round(3)


def matriz_confusion(y_real, y_pred, clases):
    """Matriz de confusión con nombres (filas = real, columnas = predicción)."""
    m = confusion_matrix(y_real, y_pred, labels=clases)
    return pd.DataFrame(m, index=[f"Real {c}" for c in clases],
                        columns=[f"Pred {c}" for c in clases])


# --- Agrupación en categorías de uso clínico (sección 5.6) ---------------
def agrupar_densidad(y):
    """A+B -> 'No densa', C+D -> 'Densa'."""
    return np.where(np.isin(np.asarray(y), ["A", "B"]), "No densa", "Densa")


def agrupar_birads(y):
    """BI-RADS 1-2 -> 'Benigna', 3-5 -> 'Sospechosa'."""
    return np.where(np.asarray(y).astype(int) >= 3, "Sospechosa", "Benigna")


CLASES_DENSIDAD_AGRUP = ["No densa", "Densa"]
CLASES_BIRADS_AGRUP = ["Benigna", "Sospechosa"]


def agrupar_prob_densidad(prob):
    """prob con columnas A, B, C, D -> columnas 'No densa', 'Densa'."""
    prob = np.asarray(prob)
    no_densa = prob[:, 0] + prob[:, 1]
    return np.column_stack([no_densa, 1 - no_densa])


def agrupar_prob_birads(prob):
    """prob con columnas BI-RADS 1..5 -> columnas 'Benigna', 'Sospechosa'."""
    prob = np.asarray(prob)
    benigna = prob[:, 0] + prob[:, 1]
    return np.column_stack([benigna, 1 - benigna])
