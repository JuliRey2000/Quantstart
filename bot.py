"""
bot.py - Quantstart · el bot del Método CASTLE en un solo archivo
==================================================================
Cada 12 horas (00:00 y 12:00 UTC), cuando cierra la vela de BTCUSDT:

    1. Lee las últimas velas cerradas del mercado real (API pública de Binance, sin claves).
    2. Calcula la predicción del modelo guardado en modelo.json.
    3. Si la dirección cambió, opera para quedar COMPRADO o VENDIDO con todo el capital, sin apalancamiento.
    4. Anota la decisión en registros/decisiones_<modo>.csv.

Dos modos:
    simulado (por defecto)  cuenta en papel guardada en registros/. No necesita claves.
    demo                    cuenta de Binance DEMO Trading (futuros, dinero ficticio). Necesita claves en .env.

Comandos (desde la carpeta del repositorio):
    python bot.py --una-vez                  una decisión en modo simulado y termina
    python bot.py                            el bot simulado, cada 12 horas
    python bot.py --modo demo --revisar      comprueba las claves y muestra saldo y posición
    python bot.py --modo demo --una-vez      una decisión en la cuenta demo
    python bot.py --modo demo                el bot en la cuenta demo, cada 12 horas
    python bot.py --modo demo --cerrar       cierra la posición de la cuenta demo

Material educativo. No es asesoría financiera. Este bot NO opera en la cuenta real:
la dirección de órdenes está fija en demo-fapi.binance.com.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import hmac
import json
import math
import os
import time
from datetime import datetime, timedelta, timezone
from urllib.parse import urlencode

import requests

import castle_express as cx

SYM = "BTCUSDT"
DEMO_URL = "https://demo-fapi.binance.com"      # Binance Demo Trading (futuros). Nunca la cuenta real.
CARPETA = os.path.dirname(os.path.abspath(__file__))
REGISTROS = os.path.join(CARPETA, "registros")
ESPERA_TRAS_CIERRE = 10                         # segundos tras el cierre, para que Binance publique la vela


# ============================================================================
# CLAVES (archivo .env, sin librerías extra)
# ============================================================================

def leer_env(ruta: str = os.path.join(CARPETA, ".env")) -> None:
    if not os.path.exists(ruta):
        return
    for linea in open(ruta, encoding="utf-8"):
        linea = linea.strip()
        if linea and not linea.startswith("#") and "=" in linea:
            k, v = linea.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


# ============================================================================
# CUENTA SIMULADA (en papel)
# ============================================================================

class CuentaSimulada:
    """Efectivo y posición guardados en registros/cuenta_simulada.json. Paga la comisión taker de Binance."""

    def __init__(self, capital: float):
        self.ruta = os.path.join(REGISTROS, "cuenta_simulada.json")
        if os.path.exists(self.ruta):
            self.estado = json.load(open(self.ruta))
        else:
            self.estado = {"efectivo": capital, "cantidad": 0.0}

    def posicion(self) -> float:
        return self.estado["cantidad"]

    def capital(self, precio: float) -> float:
        return self.estado["efectivo"] + self.estado["cantidad"] * precio

    def ordenar(self, cantidad: float, precio: float) -> dict:
        cantidad = round(cantidad, 6)
        self.estado["efectivo"] -= cantidad * precio + abs(cantidad) * precio * cx.TAKER_FEE
        self.estado["cantidad"] += cantidad
        json.dump(self.estado, open(self.ruta, "w"), indent=2)
        return {"cantidad": cantidad, "precio": precio}


# ============================================================================
# CUENTA DEMO DE BINANCE (futuros USDⓈ-M)
# ============================================================================

class CuentaDemo:
    def __init__(self):
        leer_env()
        self.key = os.environ.get("BINANCE_DEMO_API_KEY", "")
        self.secret = os.environ.get("BINANCE_DEMO_API_SECRET", "").encode()
        if not self.key or not self.secret:
            raise SystemExit("Faltan las claves. Copia .env.example como .env y pega tu API Key y Secret de Binance Demo.")
        self.http = requests.Session()
        self.http.headers["X-MBX-APIKEY"] = self.key
        self.desfase = 0
        self.desfase = self._pedir("GET", "/fapi/v1/time", firmado=False)["serverTime"] - int(time.time() * 1000)
        filtros = next(s for s in self._pedir("GET", "/fapi/v1/exchangeInfo", firmado=False)["symbols"] if s["symbol"] == SYM)
        lote = next(f for f in filtros["filters"] if f["filterType"] == "MARKET_LOT_SIZE")
        self.paso, self.minimo = float(lote["stepSize"]), float(lote["minQty"])

    def _pedir(self, metodo: str, ruta: str, params: dict | None = None, firmado: bool = True):
        params = dict(params or {})
        if firmado:
            params.update(recvWindow=5000, timestamp=int(time.time() * 1000) + self.desfase)
        consulta = urlencode(params)
        if firmado:
            consulta += "&signature=" + hmac.new(self.secret, consulta.encode(), hashlib.sha256).hexdigest()
        r = self.http.request(metodo, f"{DEMO_URL}{ruta}?{consulta}", timeout=20)
        if r.status_code != 200:
            raise RuntimeError(f"Binance Demo respondió {r.status_code}: {r.text}")
        return r.json()

    def saldo(self) -> float:
        return float(self._pedir("GET", "/fapi/v2/account")["totalMarginBalance"])

    def posicion(self) -> float:
        return sum(float(p["positionAmt"]) for p in self._pedir("GET", "/fapi/v2/positionRisk", {"symbol": SYM}))

    def capital(self, precio: float) -> float:
        return self.saldo()

    def preparar(self) -> None:
        """Modo de una sola posición (one-way) y apalancamiento 1x."""
        if self._pedir("GET", "/fapi/v1/positionSide/dual")["dualSidePosition"]:
            if self.posicion() != 0:
                raise SystemExit("La cuenta demo está en modo cobertura (hedge) y tiene posiciones: ciérralas y vuelve a intentar.")
            self._pedir("POST", "/fapi/v1/positionSide/dual", {"dualSidePosition": "false"})
        self._pedir("POST", "/fapi/v1/leverage", {"symbol": SYM, "leverage": 1})

    def redondear(self, cantidad: float) -> float:
        pasos = math.floor(abs(cantidad) / self.paso + 1e-9)
        decimales = max(0, -int(math.floor(math.log10(self.paso))))
        return math.copysign(round(pasos * self.paso, decimales), cantidad)

    def ordenar(self, cantidad: float, precio: float) -> dict:
        cantidad = self.redondear(cantidad)
        if abs(cantidad) < self.minimo:
            return {"cantidad": 0.0, "precio": precio}
        orden = self._pedir("POST", "/fapi/v1/order", {
            "symbol": SYM, "side": "BUY" if cantidad > 0 else "SELL", "type": "MARKET",
            "quantity": f"{abs(cantidad):f}".rstrip("0").rstrip("."), "newOrderRespType": "RESULT"})
        return {"cantidad": cantidad, "precio": float(orden.get("avgPrice") or precio), "id": orden.get("orderId")}


# ============================================================================
# LA DECISIÓN
# ============================================================================

def anotar(modo: str, fila: dict) -> None:
    ruta = os.path.join(REGISTROS, f"decisiones_{modo}.csv")
    nuevo = not os.path.exists(ruta)
    with open(ruta, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(fila))
        if nuevo:
            w.writeheader()
        w.writerow(fila)


def decidir(cuenta, modelo: dict, modo: str, capital_max: float) -> dict:
    velas = cx.descargar_velas_12h(SYM, limite=10)
    senal = cx.senal_de_hoy(modelo, velas)
    precio = float(senal["cierre"])
    actual = cuenta.posicion()
    lado = 1 if senal["direccion"] == "COMPRADO" else -1

    orden = {"cantidad": 0.0, "precio": precio}
    if actual == 0 or math.copysign(1, actual) != lado:          # solo se opera si cambia la dirección
        capital = min(cuenta.capital(precio), capital_max)
        objetivo = lado * capital * 0.95 / precio                # 95 %: deja margen para comisiones y deslizamiento
        orden = cuenta.ordenar(objetivo - actual, precio)

    fila = {
        "hora_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "vela_cerrada": str(senal["vela_cerrada"]),
        "cierre": precio,
        "prediccion": f"{senal['prediccion']:.6f}",
        "direccion": senal["direccion"],
        "posicion_antes": actual,
        "orden": orden["cantidad"],
        "posicion_despues": cuenta.posicion(),
        "capital_usdt": round(cuenta.capital(precio), 2),
    }
    anotar(modo, fila)
    texto = "sin orden (la dirección no cambió)" if orden["cantidad"] == 0 else f"orden {orden['cantidad']:+} BTC"
    print(f"[{fila['hora_utc']}] vela {fila['vela_cerrada']} · cierre {precio:,.1f} · {senal['direccion']} · {texto} "
          f"· capital {fila['capital_usdt']:,.2f} USDT")
    return fila


def proximo_cierre(ahora: datetime) -> datetime:
    siguiente = ahora.replace(minute=0, second=0, microsecond=0, hour=0 if ahora.hour < 12 else 12) + timedelta(hours=12)
    return siguiente + timedelta(seconds=ESPERA_TRAS_CIERRE)


def main() -> None:
    p = argparse.ArgumentParser(description="Bot del Método CASTLE (Quantstart)")
    p.add_argument("--modo", choices=["simulado", "demo"], default="simulado")
    p.add_argument("--capital", type=float, default=1000, help="capital máximo en USDT (por defecto 1000)")
    p.add_argument("--modelo", default=os.path.join(CARPETA, "modelo.json"))
    p.add_argument("--una-vez", action="store_true", help="una decisión y termina")
    p.add_argument("--revisar", action="store_true", help="solo muestra saldo y posición")
    p.add_argument("--cerrar", action="store_true", help="cierra la posición y termina")
    a = p.parse_args()

    os.makedirs(REGISTROS, exist_ok=True)
    cuenta = CuentaDemo() if a.modo == "demo" else CuentaSimulada(a.capital)

    if a.revisar or a.cerrar:
        precio = float(cx.descargar_velas_12h(SYM, limite=1)["close"][-1])
        if a.cerrar and cuenta.posicion() != 0:
            print("Cerrando:", cuenta.ordenar(-cuenta.posicion(), precio))
        print(f"Modo {a.modo} · posición {cuenta.posicion()} BTC · capital {cuenta.capital(precio):,.2f} USDT")
        return

    if a.modo == "demo":
        cuenta.preparar()
    modelo = cx.cargar_modelo(a.modelo)
    print(f"Modelo {modelo} · modo {a.modo} · capital máximo {a.capital:,.0f} USDT")

    decidir(cuenta, modelo, a.modo, a.capital)                   # decide de inmediato con la última vela cerrada
    while not a.una_vez:
        espera = proximo_cierre(datetime.now(timezone.utc))
        print(f"Próxima decisión: {espera:%Y-%m-%d %H:%M:%S} UTC. Deja esta terminal abierta (Ctrl + C para detener).")
        time.sleep(max(0.0, (espera - datetime.now(timezone.utc)).total_seconds()))
        try:
            decidir(cuenta, modelo, a.modo, a.capital)
        except Exception as e:                                   # un fallo de red no apaga el bot
            print(f"Error en la decisión, se reintenta en el próximo cierre: {e}")


if __name__ == "__main__":
    main()
