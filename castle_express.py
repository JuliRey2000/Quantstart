"""
castle_express.py - Método CASTLE · Edición gratuita
====================================================
Todo el método en un solo archivo, sin PyTorch: solo numpy, polars y matplotlib.

    C · Captura          -> cargar_velas, descargar_velas_12h
    A · Alfa             -> agregar_variables, ajustar_l1, predecir, metricas
    S · Simulación       -> simular
    T · Tamaño           -> kelly, monte_carlo, resumen_monte_carlo, precio_liquidacion
    L · Libre de sesgos  -> prueba_permutaciones
    E · Ejecución        -> senal_de_hoy, anotar_en_diario, guardar_modelo, cargar_modelo (los usa bot.py)

Proyecto: Castle Quant · Quantstart · «De la Emoción a la Ecuación».
Material educativo. No es asesoría financiera ni una recomendación de inversión.
"""

from __future__ import annotations

import csv
import itertools
import json
import os
from datetime import datetime, timezone
from typing import Dict, List, Sequence

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

# Comisiones de futuros perpetuos en Binance (nivel base)
MAKER_FEE = 0.0002
TAKER_FEE = 0.0005

# Raíz del número de velas de 12 horas en un año: convierte el Sharpe por vela en Sharpe anual
ANUALIZAR_12H = float(np.sqrt(365 * 2))

OBJETIVO = "retorno"

# ============================================================================
# ESTILO DE LAS GRÁFICAS (colores de Castle Quant)
# ============================================================================

NAVY, LINEA, TEXTO, GRIS, AZUL, DORADO, ROJO, VERDE = (
    "#0b1a2e", "#22395a", "#f5f7fa", "#8e9ab5", "#7fa3e6", "#cfb97d", "#e07a7a", "#7fd1b9")

plt.rcParams.update({
    "figure.facecolor": NAVY, "axes.facecolor": NAVY, "axes.edgecolor": LINEA, "axes.labelcolor": TEXTO,
    "text.color": TEXTO, "xtick.color": GRIS, "ytick.color": GRIS, "grid.color": LINEA, "axes.grid": True,
    "axes.titleweight": "bold", "figure.figsize": (12, 4.5), "figure.dpi": 100, "legend.frameon": False,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.prop_cycle": plt.cycler(color=[AZUL, DORADO, ROJO, VERDE]),
})


def grafica(df: pl.DataFrame, columnas: Sequence[str], titulo: str = "", etiquetas: Sequence[str] | None = None) -> None:
    """Una o varias columnas contra la fecha."""
    for i, col in enumerate(columnas):
        plt.plot(df["datetime"].to_numpy(), df[col].to_numpy(), lw=1.4,
                 label=etiquetas[i] if etiquetas else col)
    plt.title(titulo)
    if len(columnas) > 1:
        plt.legend()
    plt.show()


# ============================================================================
# C · CAPTURA
# ============================================================================

def cargar_velas(ruta: str = "BTCUSDT_12h_ohlc.csv") -> pl.DataFrame:
    """Velas de 12 horas guardadas en CSV (datetime, open, high, low, close)."""
    return pl.read_csv(ruta, try_parse_dates=True).sort("datetime")


def descargar_velas_12h(sym: str = "BTCUSDT", limite: int = 30) -> pl.DataFrame:
    """
    Últimas velas de 12 horas CERRADAS del futuro perpetuo, desde la API pública de Binance.
    No necesita claves ni cuenta. La vela que todavía está abierta se descarta.
    """
    import requests

    url = "https://fapi.binance.com/fapi/v1/klines"
    filas = requests.get(url, params={"symbol": sym, "interval": "12h", "limit": limite + 1}, timeout=15).json()
    if not isinstance(filas, list):
        raise RuntimeError(f"Binance respondió: {filas}")
    ahora_ms = datetime.now(timezone.utc).timestamp() * 1000
    filas = [f for f in filas if f[6] < ahora_ms]          # f[6] = hora de cierre: solo velas cerradas
    return pl.DataFrame({
        "datetime": [datetime.fromtimestamp(f[0] / 1000, tz=timezone.utc).replace(tzinfo=None) for f in filas],
        "open": [float(f[1]) for f in filas],
        "high": [float(f[2]) for f in filas],
        "low": [float(f[3]) for f in filas],
        "close": [float(f[4]) for f in filas],
    }).tail(limite)


# ============================================================================
# A · ALFA
# ============================================================================

def rezagos(n: int) -> List[str]:
    return [f"lag_{i}" for i in range(1, n + 1)]


def agregar_variables(velas: pl.DataFrame, max_rezagos: int = 4) -> pl.DataFrame:
    """
    `retorno`: retorno logarítmico de la vela, ln(cierre / cierre anterior). Es lo que se quiere predecir.
    `lag_k`: el retorno de hace k velas. Es lo único que el modelo puede mirar (ya ocurrió al abrir la vela).
    """
    df = velas.with_columns((pl.col("close") / pl.col("close").shift(1)).log().alias(OBJETIVO))
    return df.with_columns([pl.col(OBJETIVO).shift(k).alias(f"lag_{k}") for k in range(1, max_rezagos + 1)]).drop_nulls()


def dividir(df: pl.DataFrame, val: float = 0.2, prueba: float = 0.2):
    """Partición cronológica: entrenamiento (60 %), validación (20 %) y prueba (20 %). Nunca se baraja."""
    i_val, i_prueba = int(len(df) * (1 - val - prueba)), int(len(df) * (1 - prueba))
    return df[:i_val], df[i_val:i_prueba], df[i_prueba:]


def ajustar_l1(df: pl.DataFrame, variables: Sequence[str], iteraciones: int = 200) -> Dict[str, float]:
    """
    Regresión lineal que minimiza el error ABSOLUTO medio (L1), por mínimos cuadrados reponderados.
    El error absoluto le da menos peso a las velas extremas que el error cuadrático.
    Devuelve un peso por variable y el sesgo.
    """
    X = np.column_stack([df[v].to_numpy() for v in variables] + [np.ones(len(df))])
    y = df[OBJETIVO].to_numpy()
    beta = np.linalg.lstsq(X, y, rcond=None)[0]               # punto de partida: mínimos cuadrados
    for _ in range(iteraciones):
        w = 1 / np.maximum(np.abs(y - X @ beta), 1e-8)        # las velas con error grande pesan menos
        beta_nuevo = np.linalg.solve(X.T @ (X * w[:, None]), X.T @ (w * y))
        if np.allclose(beta, beta_nuevo, atol=1e-12, rtol=0):
            break
        beta = beta_nuevo
    return {**{v: float(b) for v, b in zip(variables, beta[:-1])}, "sesgo": float(beta[-1])}


def predecir(df: pl.DataFrame, modelo: Dict[str, float]) -> pl.DataFrame:
    """Agrega la predicción `y_hat` y la dirección `senal` (+1 comprado, -1 vendido)."""
    y_hat = pl.lit(modelo["sesgo"])
    for v, w in modelo.items():
        if v != "sesgo":
            y_hat = y_hat + w * pl.col(v)
    return df.with_columns(y_hat.alias("y_hat")).with_columns(
        pl.when(pl.col("y_hat") >= 0).then(1).otherwise(-1).alias("senal"))


def metricas(df: pl.DataFrame) -> Dict[str, float]:
    """Métricas de la señal antes de comisiones, una operación por vela."""
    r = (df["senal"] * df[OBJETIVO]).to_numpy()
    curva = np.cumsum(r)
    return {
        "velas": len(r),
        "acierto": float((r > 0).mean()),
        "ev": float(r.mean()),                                     # ventaja promedio por vela (log)
        "retorno_total": float(np.exp(r.sum()) - 1),
        "sharpe": float(r.mean() / r.std(ddof=1) * ANUALIZAR_12H),
        "caida_max": float(np.exp((curva - np.maximum.accumulate(np.maximum(curva, 0))).min()) - 1),
    }


def comparar_modelos(entreno: pl.DataFrame, validacion: pl.DataFrame, max_rezagos: int = 4,
                     max_variables: int = 2) -> pl.DataFrame:
    """Ajusta todas las combinaciones de rezagos en el entrenamiento y las ordena por Sharpe en la validación."""
    filas = []
    for k in range(1, max_variables + 1):
        for combo in itertools.combinations(rezagos(max_rezagos), k):
            modelo = ajustar_l1(entreno, combo)
            filas.append({"variables": " + ".join(combo), **metricas(predecir(validacion, modelo))})
    return pl.DataFrame(filas).sort("sharpe", descending=True)


# ============================================================================
# S · SIMULACIÓN  y  T · TAMAÑO
# ============================================================================

def simular(df: pl.DataFrame, capital: float = 100.0, apalancamiento: float = 1.0,
            comision: float = TAKER_FEE) -> pl.DataFrame:
    """
    Backtest con tamaño compuesto: en cada vela se opera `apalancamiento` veces el capital que dejó la anterior.
    Se paga comisión solo cuando cambia la dirección (1 operación al abrir, 2 al dar la vuelta).
    Si el capital llega a cero, la cuenta queda en cero.
    """
    df = df.with_columns(
        (pl.col("senal") * pl.col(OBJETIVO)).alias("retorno_operacion"),
        (pl.col("senal") - pl.col("senal").shift(1).fill_null(0)).abs().alias("operaciones"),
    )
    bruto = apalancamiento * (pl.col("retorno_operacion").exp() - 1)
    crecimiento = (1 + bruto - apalancamiento * comision * pl.col("operaciones")).clip(lower_bound=0)
    return df.with_columns(
        (capital * (1 + bruto).clip(lower_bound=0).cum_prod()).alias("capital_bruto"),
        (capital * crecimiento.cum_prod()).alias("capital"),
        pl.col(OBJETIVO).cum_sum().exp().mul(capital).alias("comprar_y_mantener"),
    )


def retorno_final(sim: pl.DataFrame, capital: float = 100.0) -> float:
    return float(sim["capital"][-1] / capital - 1)


def kelly(sim: pl.DataFrame, comision: float = TAKER_FEE) -> float:
    """Fracción de Kelly: retorno medio / varianza de las operaciones, ya descontadas las comisiones."""
    neto = sim["retorno_operacion"] - sim["operaciones"] * comision
    return float(neto.mean() / neto.var())


def precio_liquidacion(precio: float, apalancamiento: float, lado: int, margen_mant: float = 0.005) -> float:
    """Precio aproximado al que se liquida una posición aislada (lado +1 largo, -1 corto)."""
    if lado == 1:
        return precio * apalancamiento / (apalancamiento + 1 - margen_mant * apalancamiento)
    return precio * apalancamiento / (apalancamiento - 1 + margen_mant * apalancamiento)


def liquidaciones(df: pl.DataFrame, apalancamiento: float, margen_mant: float = 0.005) -> pl.DataFrame:
    """Velas en las que el mínimo (si estábamos comprados) o el máximo (si vendidos) tocó el precio de liquidación."""
    largo = pl.col("open") * apalancamiento / (apalancamiento + 1 - margen_mant * apalancamiento)
    corto = pl.col("open") * apalancamiento / (apalancamiento - 1 + margen_mant * apalancamiento)
    return df.with_columns(pl.when(pl.col("senal") == 1).then(largo).otherwise(corto).alias("liquidacion")).filter(
        ((pl.col("senal") == 1) & (pl.col("low") <= pl.col("liquidacion")))
        | ((pl.col("senal") == -1) & (pl.col("high") >= pl.col("liquidacion")))
    ).select("datetime", "open", "low", "high", "senal", "liquidacion")


def monte_carlo(sim: pl.DataFrame, capital: float = 100.0, apalancamiento: float = 1.0, comision: float = TAKER_FEE,
                escenarios: int = 1000, bloque: int = 14, semilla: int = 42) -> np.ndarray:
    """
    `escenarios` años sintéticos armados con bloques de `bloque` velas de la propia estrategia, tomados al azar.
    Los bloques conservan las rachas. Devuelve una curva de capital por fila.
    """
    rng = np.random.default_rng(semilla)
    g = np.clip(1 + apalancamiento * (np.exp(sim["retorno_operacion"].to_numpy()) - 1)
                - apalancamiento * comision * sim["operaciones"].to_numpy(), 0, None)
    n = len(g)
    inicios = rng.integers(0, n - bloque + 1, size=(escenarios, int(np.ceil(n / bloque))))
    idx = (inicios[:, :, None] + np.arange(bloque)).reshape(escenarios, -1)[:, :n]
    return capital * np.cumprod(g[idx], axis=1)


def resumen_monte_carlo(caminos: np.ndarray, capital: float = 100.0) -> Dict[str, float]:
    final = caminos[:, -1]
    con_inicio = np.concatenate([np.full((len(caminos), 1), capital), caminos], axis=1)
    caida = (con_inicio / np.maximum.accumulate(con_inicio, axis=1) - 1).min(axis=1)
    return {
        "capital_p5": float(np.percentile(final, 5)),
        "capital_mediana": float(np.median(final)),
        "capital_p95": float(np.percentile(final, 95)),
        "prob_perdida": float((final < capital).mean()),
        "caida_max_mediana": float(np.median(caida)),
    }


def grafica_monte_carlo(caminos: np.ndarray, real=None, titulo: str = "", lineas: int = 100) -> None:
    x = np.arange(caminos.shape[1])
    for c in caminos[:lineas]:
        plt.plot(x, c, lw=0.6, color=AZUL, alpha=0.25)
    plt.plot(x, np.percentile(caminos, 95, axis=0), lw=1.3, ls="--", color=VERDE, label="Percentil 95")
    plt.plot(x, np.median(caminos, axis=0), lw=2, color=DORADO, label="Mediana")
    plt.plot(x, np.percentile(caminos, 5, axis=0), lw=1.3, ls="--", color=ROJO, label="Percentil 5")
    if real is not None:
        plt.plot(x, np.asarray(real, dtype=float), lw=1.6, color=TEXTO, label="Lo que ocurrió")
    plt.title(titulo)
    plt.xlabel("Vela")
    plt.legend()
    plt.show()


# ============================================================================
# L · LIBRE DE SESGOS
# ============================================================================

def prueba_permutaciones(df: pl.DataFrame, veces: int = 1000, semilla: int = 42):
    """
    Baraja las señales `veces` veces: mismas velas, misma cantidad de largos y cortos, momentos al azar.
    Devuelve el retorno log de la estrategia, el de cada estrategia al azar y el valor p.
    """
    rng = np.random.default_rng(semilla)
    s, r = df["senal"].to_numpy(), df[OBJETIVO].to_numpy()
    real = float((s * r).sum())
    azar = np.array([(rng.permutation(s) * r).sum() for _ in range(veces)])
    return real, azar, float((azar >= real).mean())


def grafica_permutaciones(azar: np.ndarray, real: float, titulo: str) -> None:
    plt.hist(azar, bins=50, color=AZUL, label="Señales barajadas")
    plt.axvline(real, color=DORADO, lw=2.5, label="Nuestra estrategia")
    plt.title(titulo)
    plt.legend()
    plt.show()


# ============================================================================
# E · EJECUCIÓN (señal, sin órdenes)
# ============================================================================

def senal_de_hoy(modelo: Dict[str, float], velas: pl.DataFrame) -> Dict[str, object]:
    """La decisión para la próxima vela de 12 horas con las últimas velas cerradas."""
    n = max(int(v.split("_")[1]) for v in modelo if v != "sesgo")
    ultima = predecir(agregar_variables(velas, n), modelo).tail(1).row(0, named=True)
    return {
        "vela_cerrada": ultima["datetime"],
        "cierre": ultima["close"],
        "prediccion": ultima["y_hat"],
        "direccion": "COMPRADO" if ultima["senal"] == 1 else "VENDIDO",
    }


def anotar_en_diario(senal: Dict[str, object], ruta: str = "diario_de_senales.csv") -> pl.DataFrame:
    """Guarda la señal en un CSV (una fila por vela; si ya existe, no la repite) y devuelve el diario."""
    nuevo = not os.path.exists(ruta)
    if not nuevo:
        ya = pl.read_csv(ruta)["vela_cerrada"].cast(pl.Utf8).to_list()
        if str(senal["vela_cerrada"]) in ya:
            return pl.read_csv(ruta)
    with open(ruta, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(senal))
        if nuevo:
            w.writeheader()
        w.writerow({k: str(v) for k, v in senal.items()})
    return pl.read_csv(ruta)


def guardar_modelo(modelo: Dict[str, float], ruta: str = "modelo.json") -> None:
    """Guarda los pesos del modelo en un JSON legible: es lo que lee bot.py."""
    with open(ruta, "w") as f:
        json.dump(modelo, f, indent=2)


def cargar_modelo(ruta: str = "modelo.json") -> Dict[str, float]:
    with open(ruta) as f:
        return {k: float(v) for k, v in json.load(f).items()}
