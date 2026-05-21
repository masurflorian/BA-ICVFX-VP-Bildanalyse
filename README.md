# ICVFX Bildanalyse-Skript

Auswertungsskript zur Bachelorarbeit von Florian Masur an der Hochschule Mittweida (HSMW), Studiengang Media and Acoustical Engineering (B.Eng.).

**Titel der Arbeit:** Einfluss ausgewählter technischer und szenischer Parameter auf die visuelle Qualität von In-Camera VFX Aufnahmen in kompakten Virtual-Production-Studios.

**Erstprüferin:** Prof. Dr. Rika Fleck. **Zweitprüfer:** Prof. Marbach.

**Stand:** Abgabe-Snapshot Mai 2026. Diese Abschluss-Version reproduziert die in der Bachelorarbeit Tabellen 8 bis 13 berichteten Mess-Werte.

---

## Zweck

Das Skript berechnet objektive Bildqualitäts- und Bildanalysemetriken für In-Camera-VFX-Aufnahmen in einem kompakten Virtual-Production-Studio und schreibt die Ergebnisse als Excel-Tabelle. Es enthält genau die Funktionen und Mess-Größen, die in der vorliegenden Bachelorarbeit verwendet werden.

## Metriken pro Take

**Statische Takes (S1 bis S13):**

- **BRISQUE** — Blind/Referenceless Image Spatial Quality Evaluator (Mittal, Moorthy und Bovik 2012)
- **NIQE** — Naturalness Image Quality Evaluator (Mittal, Soundararajan und Bovik 2013)
- **MUSIQ** — Multi-Scale Image Quality Transformer (Ke et al. 2021)
- **CLIP-IQA** — CLIP-basierte No-Reference-IQA (Wang, Chan und Loy 2023)
- **Laplacian Motiv** und **Laplacian Wand** — regional getrennte Schärfemetrik über Bounding-Box-Masken (Pertuz, Puig und Garcia 2013)
- **FFT-Moiré-Score** im Frequenzband 0,15 bis 0,45 von Nyquist (Eigen-Operationalisierung auf Basis von Hani Muammar und Dragotti 2013)

**Dynamische Takes (B1 bis B4) zusätzlich:**

- **Wand-Flow** — Mittel der Magnitude in Wand-Bbox über alle Frames (Farnebäck-Algorithmus)
- **Wand-Konsistenz** — Mittel von 1/spatial_std in Wand-Bbox über alle Frames
- **Zeitliche Varianz der Flow-Streuung** — Varianz der globalen spatial_std über Frames

## Installation

Voraussetzung ist Python 3.9 oder neuer. Empfohlen ist eine virtuelle Umgebung.

```bash
python -m venv venv
source venv/bin/activate     # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Der erstmalige Aufruf lädt die pyiqa-Modelle einmalig nach (etwa 1 GB). Eine GPU mit CUDA beschleunigt die Auswertung, ist aber nicht zwingend. Auf Apple-Silicon unterstützt das Skript zusätzlich das `mps`-Device.

## Verwendung

```bash
python evaluate_takes.py \
    --takelog Take-Log_Auswertung.xlsx \
    --videos /pfad/zu/Aufnahmen \
    --output Ergebnisse_Auswertung.xlsx \
    --bbox-config bbox_config.json \
    --device cpu
```

**Pflicht-Parameter:**

- `--takelog` — Pfad zur Take-Log Excel-Datei
- `--videos` — Verzeichnis mit den `.mov`-Aufnahmen
- `--output` — Pfad zur Ausgabe-Excel
- `--bbox-config` — JSON-Konfiguration mit Bounding Boxes für Motiv und Wand pro Setup

**Optional:**

- `--device cpu` (Default) oder `cuda` oder `mps` für die pyiqa-Berechnung

## Eingabe-Format

### Take-Log

Die Take-Log-Datei ist eine Excel-Tabelle mit einer Zeile pro Take. Pflichtspalten umfassen `Take-Nr.`, `Bedingung`, `Take`, `Dateiname` (Video-Datei im Aufnahmen-Verzeichnis) und `Status`.

### Bbox-Konfiguration

Die JSON-Konfiguration definiert pro Setup zwei Rechteck-Regionen für Motiv und Wand im Format `[x, y, breite, hoehe]` in Pixel-Koordinaten. Vorlage siehe `bbox_config.template.json`.

## Ausgabe

Die Excel-Datei enthält zwei Sheets:

- **Statisch** — eine Zeile pro Take aus S1 bis S13, gefolgt von einer fett markierten Mittelwert-Zeile mit M ± SD über die OK-Takes pro Setup. NG-Takes erscheinen mit Status-Markierung nach den OK-Takes.
- **Dynamisch** — analoge Struktur für B1 bis B4 inklusive der drei zusätzlichen Optical-Flow-Größen.

Die Bbox-Konvention ist `[x, y, w, h]` (Position plus Größe), konsistent zur internen `apply_mask`-Funktion.

## Reproduzierbarkeit der BA-Mess-Werte

Die in der Bachelorarbeit Tabellen 8 bis 13 berichteten Werte entsprechen dem in diesem Repository hinterlegten Skript-Stand zum Abgabezeitpunkt. Eingangsdaten sind die 34 ausgewerteten Takes des HSMW-Studios vom 13. Mai 2026. Das Eingangs-Video-Material liegt aus Speicher- und Rechte-Gründen nicht im Repository.

## Lizenz

Der Code steht unter der MIT-Lizenz. Siehe Datei `LICENSE`.

## Zitation

Bei Verwendung in wissenschaftlichen Arbeiten bitte zitieren als:

> Masur, Florian (2026): ICVFX Bildanalyse-Skript zur Bachelorarbeit „Einfluss ausgewählter technischer und szenischer Parameter auf die visuelle Qualität von In-Camera VFX Aufnahmen in kompakten Virtual-Production-Studios". Hochschule Mittweida.

Die persistente DOI dieser Code-Veröffentlichung wird hier ergänzt, sobald der Zenodo-Release verfügbar ist.

## Kontakt

Florian Masur · Hochschule Mittweida · gond.wana.one@gmail.com
