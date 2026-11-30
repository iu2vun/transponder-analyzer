# Transponder Analyzer — Mode A/C / Mode S / ADS-B

*Tornado Laboratori* — analizzatore, generatore di interrogazioni e replicatore per transponder SSR su SDR **LibreSDR / ADALM-Pluto (AD9361/AD9363)**. Lavora a **1090 MHz** (downlink: risposte e squitter) e a **1030 MHz** (uplink: interrogazioni). DSP in numpy/scipy, GUI PySide6 + pyqtgraph.

![Mode S](frame_modeS.png)

## Cosa fa

**Analisi (RX, 1090 MHz)**
- Acquisizione IQ a 2,4–20 Msps con rivelazione d'inviluppo PPM.
- Decodifica **Mode S / ADS-B** (tutti i DF) con CRC-24; Comm-B/BDS estesa se è installato `pyModeS`, altrimenti decodifica minimale.
- Decodifica **Mode A/C** (squawk, quota con codice Gillham).
- Display della demodulata con **trigger sull'inviluppo**: cattura la finestra quando l'inviluppo supera il livello, classifica il frame (Mode S / Mode A/C), misura larghezza e spaziatura degli impulsi e assegna i nomi standard (F1, F2, …). Senza trigger non aggiorna, quindi niente rumore a schermo.
- Spettro RF e waterfall, tabella dei velivoli (`AircraftDB`: volo, squawk, quota, velocità, rotta, rateo, posizione con CPR globale/locale).
- Primitive di misura in stile ramp test (`testset.py`): misure temporali e relative dirette; potenza assoluta in dBm, frequenza assoluta e MTL richiedono un offset di calibrazione con strumenti di riferimento.
- Esportazione di un'immagine didattica del frame (richiede `matplotlib`).

**Generazione (TX, 1030 MHz) — interrogatore**
- Banda base su due canali: **Somma (Σ)** con P1/P3 (A/C) o P1/P2/P6 (Mode S) e **Controllo (Ω)** con P2 (A/C) o P5 (S), per provare il side-lobe suppression (**SLS**, **ISLS**, eco SLS).
- Larghezze, spaziature, ampiezze e abilitazione di ogni singolo impulso sono parametri. Mode S usa DPSK sul P6; il parity AP usa lo stesso CRC dell'analizzatore, quindi si possono indirizzare interrogazioni a un transponder specifico.
- Trasmissione su AD9361 a 2 canali in modo ciclico, a flusso continuo o singolo treno.

**Replicatore (TX, 1090 MHz)**
- `replier_app.py` (autonomo) e finestra "Replicatore" (`xpdr/replier.py`): emette risposte Mode A/C scegliendo gli impulsi del treno `F1 · C1 A1 C2 A2 C4 A4 [X] B1 D1 B2 D2 B4 D4 · F2 · [SPI]`, con lettura in tempo reale di squawk e altitudine; si può anche impostare uno squawk/quota e far posizionare gli impulsi.

**Loopback e diagnostica**
- `loopback.py`: TX1→RX1 (somma) e TX2→RX2 (controllo) con un solo contesto radio; trasmette un pattern noto e verifica spaziature, larghezze e rapporto SLS.
- `tx_diag.py`, `tx_monitor.py`, `cw_1240.py`: prove di trasmissione continua (CW a 1090 MHz, treno Mode A squawk 1240) e monitor dello stato dell'AD9361 (`ensm_mode`, `tx_lo`, guadagno, temperatura).

## Installazione

```bash
pip install -r requirements.txt
python app.py
```

`app.py` avvia la suite a schede (ILS · VOR · MLS · XPDR); i tre strumenti ILS/VOR/MLS stanno in `instruments/` e il transponder in `xpdr/`. Gli script `replier_app.py`, `cw_1240.py`, `tx_diag.py` e `tx_monitor.py` si avviano da soli:

```bash
python replier_app.py usb:1.6.5
python cw_1240.py usb:1.6.5 1240
```

Senza hardware la sorgente **Demo** genera frame sintetici.

## Struttura

```
sources.py      sorgenti IQ (Demo, LibreSDR)
engine.py       acquisizione + analizzatore di repliche (QThread, modello "a pesca")
dsp_modes.py    CRC-24, decodifica Mode S/ADS-B e Mode A/C, rilevatori, generatori OOK
dsp_spectrum.py PSD per spettro e waterfall
aircraft.py     aggregatore dei velivoli
interrogator.py generazione delle interrogazioni (1030 MHz)
tx.py           trasmissione AD9361 (cyclic / stream / once)
loopback.py     self-test TX→RX
testset.py      misure stile ramp test
windows*.py     pannelli GUI
xpdr/           versione a pacchetto incorporata nella suite
```

## ⚠ Trasmissione

1030 e 1090 MHz sono **frequenze aeronautiche protette**. Trasmetti **solo in cavo con attenuatori (≥ 20 dB) o in gabbia schermata**, come un ramp test set. Irradiare questi segnali in aria è illegale e pericoloso.

## Licenza

Vedi `LICENSE`.
