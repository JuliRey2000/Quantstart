# Quantstart · Método CASTLE

**De la Emoción a la Ecuación**, de Castle Quant: cómo se construye un sistema de trading cuantitativo sobre el futuro perpetuo **BTCUSDT** de Binance, desde las velas hasta un bot que opera solo en una cuenta demo. Es un notebook de unos 45 minutos y un bot de un solo archivo.

> **Aviso.** Material educativo. No es asesoría financiera ni una recomendación de inversión. Los resultados son simulaciones sobre datos históricos y no garantizan resultados futuros. El bot solo opera en una cuenta simulada o en **Binance Demo Trading**, con dinero ficticio.

## El método

| Letra | Qué haces | Qué te llevas |
|---|---|---|
| **C · Captura** | Cargas las velas de 12 horas y las conviertes en retornos logarítmicos y rezagos. | Por qué se predice el retorno y no el precio. |
| **A · Alfa** | Partes los datos en entrenamiento, validación y prueba sellada; comparas 10 modelos lineales y eliges uno. | Un modelo que se lee en una línea: reversión a la media, momentum y sesgo alcista. |
| **S · Simulación** | Conviertes la predicción en una regla con las comisiones de Binance. | Cuánto queda después de pagarle al exchange. |
| **T · Tamaño** | Kelly, 1x / 4x / 8x, precios de liquidación y 1.000 escenarios de Monte Carlo. | Por qué el apalancamiento no crea ventaja y cuándo te arruina. |
| **L · Libre de sesgos** | Sesgo de anticipación, apertura de la prueba y prueba de permutaciones. | El veredicto honesto: dentro de muestra casi duplica el capital; fuera de muestra pierde y no le gana al azar. |
| **E · Ejecución** | La señal de hoy, un diario de señales y el bot. | Un protocolo de 30 días y un bot listo para la cuenta demo. |

El notebook tiene las salidas guardadas: se puede leer sin ejecutar nada.

## Cómo abrirlo

**En Google Colab:** abre `https://colab.research.google.com/github/JuliRey2000/Quantstart/blob/main/quantstart_metodo_castle.ipynb` y pulsa *Entorno de ejecución → Ejecutar todo*.

**En tu computador** (Python 3.10 o superior):

```bash
git clone https://github.com/JuliRey2000/Quantstart.git
```

```bash
cd Quantstart
```

```bash
pip install -r requirements.txt
```

Abre la carpeta en [Visual Studio Code](https://code.visualstudio.com/) con las extensiones *Python* y *Jupyter*, entra al notebook y pulsa **Run All**.

## El bot

`bot.py` ejecuta la regla del notebook. Cada 12 horas (00:00 y 12:00 UTC; 7 p. m. y 7 a. m. en Colombia), cuando cierra la vela:

1. Lee las últimas velas cerradas del **mercado real** (API pública de Binance, sin claves).
2. Calcula la predicción con el modelo guardado en `modelo.json`.
3. Si la dirección cambió, opera para quedar comprado o vendido con todo el capital, **sin apalancamiento**.
4. Anota la decisión en `registros/`.

Se ejecuta desde una terminal abierta en la carpeta `Quantstart`, que debe quedar abierta, con el computador sin suspenderse:

| Comando | Qué hace |
|---|---|
| `python bot.py --una-vez` | Una decisión en la **cuenta simulada** (en papel). No necesita claves. |
| `python bot.py` | El bot simulado, cada 12 horas. |
| `python bot.py --modo demo --revisar` | Comprueba las claves y muestra saldo y posición de la cuenta demo. No envía órdenes. |
| `python bot.py --modo demo --una-vez` | Una decisión en la cuenta demo. |
| `python bot.py --modo demo` | El bot en la cuenta demo, cada 12 horas. Decide de inmediato con la última vela cerrada y luego en cada cierre. |
| `python bot.py --modo demo --cerrar` | Cierra la posición. Detener el bot con `Ctrl + C` **no** la cierra. |

Opcional: `--capital 500` limita el capital que usa el bot (por defecto, 1000 USDT).

**Para la cuenta demo** necesitas una cuenta en **Binance Demo Trading** con futuros y una **API Key creada dentro de Demo Trading**. Copia `.env.example` como `.env` y pega ahí las claves. Ese archivo está excluido de Git. No pegues las claves en notebooks, chats ni capturas de pantalla. El bot solo puede enviar órdenes a `demo-fapi.binance.com`, nunca a la cuenta real.

Si se reinicia el computador, basta con volver a ejecutar el bot: lee la posición, decide con la última vela cerrada y no duplica órdenes.

**El bot es funcional, no rentable.** El notebook muestra que este modelo no le ganó al azar fuera de muestra. Sirve para recoger datos y aprender el ciclo completo. Cuando tengas un alfa mejor, solo cambias `modelo.json`.

## Archivos

| Archivo | Para qué sirve |
|---|---|
| `quantstart_metodo_castle.ipynb` | El notebook con las seis letras, los resultados y el veredicto. |
| `castle_express.py` | Todo el método en un archivo de unas 330 líneas comentadas. Solo usa numpy, polars y matplotlib. |
| `bot.py` | El bot: cuenta simulada y cuenta Binance Demo. |
| `modelo.json` | Los pesos del modelo que entrena el notebook. |
| `BTCUSDT_12h_ohlc.csv` | Velas de 12 horas del perpetuo BTCUSDT, de enero de 2022 a octubre de 2026. |
| `.env.example` | Plantilla para las claves de Binance Demo. |

## ¿Quieres ir más profundo?

**Castle Labs**, la mentoría de Castle Quant, trabaja sobre esta misma base: captura desde velas de 1 minuto para cualquier mercado y temporalidad, modelos en PyTorch, un sistema de ejecución en streaming con avisos por Telegram, tu ficha de alfa con tus propias variables y variables nuevas como la exposición gamma de las opciones.

## Créditos y licencia

Castle Quant, a partir del Método CASTLE de la **Mentoría Quant** de Julián Castillo y de material del curso *Build a Quant Trading System* de **MemLabs** (licencia MIT). Licencia MIT. Ver [`LICENSE`](LICENSE).
