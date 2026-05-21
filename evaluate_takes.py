"""
evaluate_takes_FINAL.py — Abschluss-Version der ICVFX-Auswertungspipeline
========================================================================

Datum: 2026-05-17
Reproduziert die Output-Struktur von Ergebnisse_Auswertung.xlsx wie sie in
der Bachelorarbeit referenziert wird. Enthält nur die Funktionen und Mess-
Größen, die tatsächlich in der Arbeit verwendet werden.

Mess-Größen pro Take
--------------------
Statische Takes (S1 bis S13):
  - BRISQUE, NIQE, MUSIQ, CLIP-IQA (pyiqa, global über extract_middle_frame)
  - Laplacian Motiv, Laplacian Wand (regional via apply_mask)
  - FFT-Moiré-Score (global)

Dynamische Takes (B1 bis B4):
  - Alle statischen Größen wie oben
  - Wand-Flow (Mittel der Magnitude in Wand-Bbox über alle Frames)
  - Wand-Konsistenz (Mittel von 1/spatial_std in Wand-Bbox über alle Frames)
  - Zeitliche Varianz der Flow-Streuung (Var der globalen spatial_std über Frames)

Output: Ergebnisse_Auswertung.xlsx mit zwei Sheets "Statisch" und "Dynamisch".
Pro Setup folgen die Take-Zeilen (OK zuerst, dann NG mit Status-Markierung),
danach eine fett markierte Mittelwert-Zeile mit M ± SD über die OK-Takes.

Bbox-Konvention: [x, y, w, h] (Position plus Größe), konsistent zu apply_mask.

Verwendung:
  python3 evaluate_takes_FINAL.py \
      --takelog Take-Log_Auswertung.xlsx \
      --videos /pfad/zu/Aufnahmen \
      --output Ergebnisse_Auswertung.xlsx \
      --bbox-config bbox_config.json \
      --device mps
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill


# ============================================================
# KONSTANTEN
# ============================================================

N_FRAME_PAIRS_DYNAMIC = 10  # Stichproben falls Optical-Flow-Sanity-Check nötig
FFT_FREQ_BAND = (0.15, 0.45)
EPS = 1e-6
DYNAMIC_BLOCK_PREFIX = "B"


# ============================================================
# IQA-METRIKEN (pyiqa)
# ============================================================

def init_iqa_metrics(device: str = "cpu") -> dict:
    """Initialisiert pyiqa-Metriken mit Hybrid-Mapping fuer MPS.

    Wenn device == "mps": BRISQUE und MUSIQ laufen auf MPS, NIQE und CLIP-IQA
    bleiben auf CPU (NIQE braucht float64, CLIP-IQA ist auf MPS extrem langsam).
    """
    import pyiqa
    if device == "mps":
        device_map = {
            "BRISQUE":  "mps",
            "NIQE":     "cpu",
            "MUSIQ":    "mps",
            "CLIP-IQA": "cpu",
        }
    else:
        device_map = {k: device for k in ("BRISQUE", "NIQE", "MUSIQ", "CLIP-IQA")}
    print(f"  Initialisiere IQA-Metriken auf {device} (Map: {device_map})...")
    metrics = {
        "BRISQUE":  pyiqa.create_metric("brisque",  device=device_map["BRISQUE"]),
        "NIQE":     pyiqa.create_metric("niqe",     device=device_map["NIQE"]),
        "MUSIQ":    pyiqa.create_metric("musiq",    device=device_map["MUSIQ"]),
        "CLIP-IQA": pyiqa.create_metric("clipiqa",  device=device_map["CLIP-IQA"]),
    }
    print("  IQA-Metriken bereit.")
    return metrics


def compute_iqa_scores(img_rgb: np.ndarray, metrics: dict) -> dict:
    """Wendet alle pyiqa-Metriken auf ein RGB-Bild an, je Metric eigenes Device."""
    import torch
    base_tensor = (
        torch.from_numpy(img_rgb).float().permute(2, 0, 1).unsqueeze(0) / 255.0
    )
    results = {}
    for name, metric in metrics.items():
        try:
            target_device = next(metric.parameters()).device
        except StopIteration:
            target_device = torch.device("cpu")
        tensor = base_tensor.to(target_device)
        with torch.no_grad():
            value = metric(tensor).item()
        results[name] = float(value)
    return results


# ============================================================
# FRAME-EXTRAKTION
# ============================================================

def extract_middle_frame(video_path: Path) -> np.ndarray | None:
    """Liest den mittleren Frame eines Videos als RGB-Array."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if n_frames < 1:
        cap.release()
        return None
    cap.set(cv2.CAP_PROP_POS_FRAMES, n_frames // 2)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        return None
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def extract_all_frame_pairs(video_path: Path) -> tuple[list, float]:
    """Extrahiert alle konsekutiven Frame-Paare plus die Bildrate."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return [], 0.0
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if n_frames < 2:
        cap.release()
        return [], fps
    pairs, prev_frame = [], None
    for _ in range(n_frames):
        ret, frame = cap.read()
        if not ret:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        if prev_frame is not None:
            pairs.append((prev_frame, rgb))
        prev_frame = rgb
    cap.release()
    return pairs, fps


# ============================================================
# BBOX-AUSWAHL UND REGIONALE SCHAERFE
# ============================================================

def load_bbox_config(path: Path | None) -> dict:
    """Laedt Bbox-Konfiguration aus JSON. Liefert leeres Dict bei fehlender Datei."""
    if path is None or not path.exists():
        if path is not None:
            print(f"  WARNUNG: Bbox-Config {path} nicht gefunden, "
                  "verwende globale Schaerfe-Messung")
        return {}
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def apply_mask(image: np.ndarray, bbox: list) -> np.ndarray:
    """Schneidet ROI aus Bild. Bbox-Konvention [x, y, w, h]."""
    x, y, w, h = (int(v) for v in bbox)
    H, W = image.shape[:2]
    x1c, y1c = max(0, x), max(0, y)
    x2c, y2c = min(W, x + w), min(H, y + h)
    if x2c <= x1c or y2c <= y1c:
        return np.array([])
    return image[y1c:y2c, x1c:x2c]


def laplacian_variance_regional(img_gray: np.ndarray,
                                  motiv_bbox: list | None,
                                  wall_bbox: list | None) -> dict:
    """Berechnet Laplacian-Varianz fuer Motiv- und Wand-Region.

    Bei fehlender Bbox liefert die jeweilige Region NaN.
    """
    result = {"laplacian_motiv": float("nan"), "laplacian_wall": float("nan")}
    if motiv_bbox is not None:
        roi = apply_mask(img_gray, motiv_bbox)
        if roi.size > 0:
            result["laplacian_motiv"] = float(cv2.Laplacian(roi, cv2.CV_64F).var())
    if wall_bbox is not None:
        roi = apply_mask(img_gray, wall_bbox)
        if roi.size > 0:
            result["laplacian_wall"] = float(cv2.Laplacian(roi, cv2.CV_64F).var())
    return result


# ============================================================
# FFT-MOIRE-SCORE
# ============================================================

def fft_moire_score(img_gray: np.ndarray,
                     freq_band: tuple = FFT_FREQ_BAND) -> float:
    """Differenz aus Maximum und Median der FFT-Magnitude im Frequenzband.

    Hoehere Werte bedeuten staerkere periodische Bildstrukturen.
    """
    f = np.fft.fft2(img_gray.astype(np.float64))
    fshift = np.fft.fftshift(f)
    magnitude = np.log1p(np.abs(fshift))
    h, w = magnitude.shape
    cy, cx = h // 2, w // 2
    y, x = np.indices(magnitude.shape)
    r = np.hypot(x - cx, y - cy)
    r_norm = r / r.max()
    mask = (r_norm >= freq_band[0]) & (r_norm <= freq_band[1])
    if not mask.any():
        return 0.0
    band = magnitude[mask]
    return float(band.max() - np.median(band))


# ============================================================
# OPTICAL FLOW REGIONAL (nur fuer dynamische Takes B1 bis B4)
# ============================================================

def optical_flow_regional(frame_pairs: list, wall_bbox: list | None) -> dict:
    """Berechnet Optical Flow pro Frame-Paar und aggregiert wand-spezifische Werte.

    Liefert:
      wall_flow: Mittel der mittleren Magnitude in der Wand-Bbox ueber alle Frames
      wall_consistency: Mittel von 1/spatial_std in der Wand-Bbox ueber alle Frames
      temporal_variance_flow: Varianz der globalen raeumlichen Streuung ueber Frames
    """
    if not frame_pairs or wall_bbox is None:
        return {
            "wall_flow": float("nan"),
            "wall_consistency": float("nan"),
            "temporal_variance_flow": float("nan"),
        }

    wall_mag, wall_sstd, global_sstd = [], [], []

    for f1, f2 in frame_pairs:
        g1 = cv2.cvtColor(f1, cv2.COLOR_RGB2GRAY)
        g2 = cv2.cvtColor(f2, cv2.COLOR_RGB2GRAY)
        flow = cv2.calcOpticalFlowFarneback(
            g1, g2, None, 0.5, 3, 15, 3, 5, 1.2, 0
        )
        mag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
        global_sstd.append(float(mag.std()))

        roi = apply_mask(mag, wall_bbox)
        if roi.size > 0:
            wall_mag.append(float(roi.mean()))
            wall_sstd.append(float(roi.std()))
        else:
            wall_mag.append(float("nan"))
            wall_sstd.append(float("nan"))

    def _safe_mean(arr):
        a = np.asarray(arr, dtype=float)
        valid = a[~np.isnan(a)]
        return float(valid.mean()) if valid.size > 0 else float("nan")

    wall_mag_arr = np.asarray(wall_mag, dtype=float)
    wall_sstd_arr = np.asarray(wall_sstd, dtype=float)

    valid_sstd = wall_sstd_arr[~np.isnan(wall_sstd_arr)]
    consistency_per_frame = 1.0 / (valid_sstd + EPS) if valid_sstd.size > 0 else np.array([])

    return {
        "wall_flow": _safe_mean(wall_mag_arr),
        "wall_consistency": float(consistency_per_frame.mean()) if consistency_per_frame.size > 0 else float("nan"),
        "temporal_variance_flow": float(np.var(global_sstd)) if len(global_sstd) >= 2 else float("nan"),
    }


# ============================================================
# PROCESS TAKE
# ============================================================

def process_take(video_path: Path, condition: str, iqa_metrics: dict,
                  bbox_config: dict, bbox_id: str | None) -> dict | None:
    """Verarbeitet einen Take und berechnet alle relevanten Metriken."""
    is_dynamic = str(condition).startswith(DYNAMIC_BLOCK_PREFIX)

    frame = extract_middle_frame(video_path)
    if frame is None:
        print(f"    Frame nicht lesbar: {video_path.name}")
        return None
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)

    iqa = compute_iqa_scores(frame, iqa_metrics)
    moire = fft_moire_score(gray)

    motiv_bbox, wall_bbox = None, None
    if bbox_config and bbox_id and str(bbox_id).strip():
        entry = bbox_config.get(str(bbox_id).strip())
        if entry:
            motiv_bbox = entry.get("motiv")
            wall_bbox = entry.get("wall")
    sharpness = laplacian_variance_regional(gray, motiv_bbox, wall_bbox)

    result = {
        **iqa,
        "laplacian_motiv": sharpness["laplacian_motiv"],
        "laplacian_wall": sharpness["laplacian_wall"],
        "fft_moire_score": moire,
    }

    if is_dynamic and wall_bbox is not None:
        pairs, _ = extract_all_frame_pairs(video_path)
        flow_results = optical_flow_regional(pairs, wall_bbox)
        result.update(flow_results)
    else:
        result.update({
            "wall_flow": float("nan"),
            "wall_consistency": float("nan"),
            "temporal_variance_flow": float("nan"),
        })

    return result


# ============================================================
# TAKE-LOG-VALIDIERUNG
# ============================================================

def find_takelog_table(takelog_path: Path) -> pd.DataFrame:
    """Findet die Take-Tabelle im Take-Log Excel."""
    raw = pd.read_excel(takelog_path, header=None)
    header_row = None
    for i, row in raw.iterrows():
        if any(str(v).strip() == "Take-Nr." for v in row.values):
            header_row = i
            break
    if header_row is None:
        raise ValueError("Take-Tabelle nicht gefunden. Erwartet Spalte 'Take-Nr.'.")
    df = pd.read_excel(takelog_path, header=header_row)
    return df[df["Take-Nr."].notna()].reset_index(drop=True)


def validate_takelog_and_videos(takelog_path: Path, video_dir: Path):
    """Validiert Take-Log und Video-Verfuegbarkeit vor pyiqa-Init."""
    skipped = []
    df = find_takelog_table(takelog_path)

    cond_missing = df["Bedingung"].isna()
    for _, row in df[cond_missing].iterrows():
        skipped.append({"Take-Nr.": row["Take-Nr."], "Bedingung": "(fehlt)",
                        "Dateiname": row.get("Dateiname", ""), "Grund": "Bedingung fehlt"})
    df = df[~cond_missing]

    fname_missing = df["Dateiname"].apply(lambda x: pd.isna(x) or not str(x).strip())
    for _, row in df[fname_missing].iterrows():
        skipped.append({"Take-Nr.": row["Take-Nr."], "Bedingung": row["Bedingung"],
                        "Dateiname": "(leer)", "Grund": "Kein Dateiname"})
    df = df[~fname_missing]

    valid_rows = []
    for _, row in df.iterrows():
        fname = str(row["Dateiname"]).strip()
        path = video_dir / fname
        if not path.exists():
            skipped.append({"Take-Nr.": row["Take-Nr."], "Bedingung": row["Bedingung"],
                            "Dateiname": fname, "Grund": "Datei nicht im Verzeichnis"})
            continue
        if path.stat().st_size < 100_000:
            skipped.append({"Take-Nr.": row["Take-Nr."], "Bedingung": row["Bedingung"],
                            "Dateiname": fname, "Grund": f"Datei zu klein ({path.stat().st_size} bytes)"})
            continue
        valid_rows.append(row)

    df_valid = pd.DataFrame(valid_rows).reset_index(drop=True) if valid_rows else df.iloc[:0]
    return df_valid, skipped


# ============================================================
# OUTPUT — Ergebnisse_Auswertung.xlsx
# ============================================================

def setup_sort_key(setup: str) -> tuple:
    """Sortier-Key fuer Setup-Namen wie S1, S2, ..., S13, B1, ..."""
    prefix = setup[0]
    try:
        n = int(setup[1:])
    except ValueError:
        n = 0
    return (prefix, n)


def fmt_round(v, d=1):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return ""
    return round(float(v), d)


def fmt_msd(m, s, d=1):
    if m is None or (isinstance(m, float) and np.isnan(m)):
        return ""
    if s is None or s == 0 or (isinstance(s, float) and np.isnan(s)):
        return f"{m:.{d}f}"
    return f"{m:.{d}f} ± {s:.{d}f}"


def aggregate_ok_takes(rows: list, col_key: str):
    """Mittelwert und SD ueber OK-Takes einer Setup-Gruppe."""
    vals = [r[col_key] for r in rows if not r["_ng"] and r.get(col_key) is not None
            and not (isinstance(r[col_key], float) and np.isnan(r[col_key]))]
    if not vals:
        return None, None
    if len(vals) == 1:
        return vals[0], 0.0
    return statistics.mean(vals), statistics.stdev(vals)


def write_results_xlsx(results: list, output_path: Path):
    """Schreibt die Ergebnis-Datei mit zwei Sheets Statisch und Dynamisch."""
    wb = Workbook()
    wb.remove(wb.active)

    bold = Font(bold=True)
    agg_fill = PatternFill(start_color="FFF2CC", end_color="FFF2CC", fill_type="solid")

    statisch = [r for r in results if not r["bedingung"].startswith("B")]
    dynamisch = [r for r in results if r["bedingung"].startswith("B")]

    # === Sheet "Statisch" ===
    ws_s = wb.create_sheet("Statisch")
    header_stat = ["Setup", "Take", "Status",
                   "BRISQUE ↓", "NIQE ↓", "MUSIQ ↑", "CLIP-IQA ↑",
                   "Laplacian Motiv ↑", "Laplacian Wand ↓", "FFT-Moiré ↓"]
    ws_s.append(header_stat)

    setups = sorted({r["bedingung"] for r in statisch}, key=setup_sort_key)
    for setup in setups:
        rows = [r for r in statisch if r["bedingung"] == setup]
        rows.sort(key=lambda r: (r["_ng"], r["take"]))
        for r in rows:
            ws_s.append([setup, r["take"], "NG" if r["_ng"] else "OK",
                         fmt_round(r.get("BRISQUE"), 1),
                         fmt_round(r.get("NIQE"), 1),
                         fmt_round(r.get("MUSIQ"), 1),
                         fmt_round(r.get("CLIP-IQA"), 2),
                         fmt_round(r.get("laplacian_motiv"), 1),
                         fmt_round(r.get("laplacian_wall"), 1),
                         fmt_round(r.get("fft_moire_score"), 2)])

        agg_row = [f"{setup} M ± SD", "", ""]
        for key, d in [("BRISQUE", 1), ("NIQE", 1), ("MUSIQ", 1), ("CLIP-IQA", 2),
                       ("laplacian_motiv", 1), ("laplacian_wall", 1), ("fft_moire_score", 2)]:
            m, s = aggregate_ok_takes(rows, key)
            agg_row.append(fmt_msd(m, s, d))
        ws_s.append(agg_row)
        for col in range(1, len(agg_row) + 1):
            cell = ws_s.cell(row=ws_s.max_row, column=col)
            cell.font = bold
            cell.fill = agg_fill

    for col in range(1, len(header_stat) + 1):
        ws_s.cell(row=1, column=col).font = bold
    for i, w in enumerate([8, 6, 8, 12, 11, 11, 13, 18, 18, 14], 1):
        ws_s.column_dimensions[chr(64 + i)].width = w

    # === Sheet "Dynamisch" ===
    ws_d = wb.create_sheet("Dynamisch")
    header_dyn = ["Setup", "Take", "Status",
                  "BRISQUE ↓", "NIQE ↓", "MUSIQ ↑", "CLIP-IQA ↑",
                  "Laplacian Motiv ↑", "Laplacian Wand ↓", "FFT-Moiré ↓",
                  "Wand-Flow", "Wand-Konsistenz ↑",
                  "Zeitliche Varianz der Flow-Streuung ↓"]
    ws_d.append(header_dyn)

    setups_d = sorted({r["bedingung"] for r in dynamisch}, key=setup_sort_key)
    for setup in setups_d:
        rows = [r for r in dynamisch if r["bedingung"] == setup]
        rows.sort(key=lambda r: (r["_ng"], r["take"]))
        for r in rows:
            ws_d.append([setup, r["take"], "NG" if r["_ng"] else "OK",
                         fmt_round(r.get("BRISQUE"), 1),
                         fmt_round(r.get("NIQE"), 1),
                         fmt_round(r.get("MUSIQ"), 1),
                         fmt_round(r.get("CLIP-IQA"), 2),
                         fmt_round(r.get("laplacian_motiv"), 1),
                         fmt_round(r.get("laplacian_wall"), 1),
                         fmt_round(r.get("fft_moire_score"), 2),
                         fmt_round(r.get("wall_flow"), 2),
                         fmt_round(r.get("wall_consistency"), 2),
                         fmt_round(r.get("temporal_variance_flow"), 2)])

        agg_row = [f"{setup} M ± SD", "", ""]
        for key, d in [("BRISQUE", 1), ("NIQE", 1), ("MUSIQ", 1), ("CLIP-IQA", 2),
                       ("laplacian_motiv", 1), ("laplacian_wall", 1), ("fft_moire_score", 2),
                       ("wall_flow", 2), ("wall_consistency", 2), ("temporal_variance_flow", 2)]:
            m, s = aggregate_ok_takes(rows, key)
            agg_row.append(fmt_msd(m, s, d))
        ws_d.append(agg_row)
        for col in range(1, len(agg_row) + 1):
            cell = ws_d.cell(row=ws_d.max_row, column=col)
            cell.font = bold
            cell.fill = agg_fill

    for col in range(1, len(header_dyn) + 1):
        ws_d.cell(row=1, column=col).font = bold
    for i, w in enumerate([8, 6, 8, 12, 11, 11, 13, 18, 18, 14, 12, 18, 36], 1):
        ws_d.column_dimensions[chr(64 + i)].width = w

    wb.save(output_path)


# ============================================================
# MAIN
# ============================================================

def main():
    ap = argparse.ArgumentParser(
        description="ICVFX-Aufnahmen evaluieren — Abschluss-Version."
    )
    ap.add_argument("--takelog", required=True, help="Pfad zur Take-Log Excel")
    ap.add_argument("--videos", required=True, help="Verzeichnis mit den .mov-Aufnahmen")
    ap.add_argument("--output", required=True, help="Pfad zur Ausgabe-Excel")
    ap.add_argument("--bbox-config", required=True, help="Pfad zur Bbox-Konfigurationsdatei (JSON)")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps"],
                    help="Berechnungs-Geraet fuer pyiqa")
    args = ap.parse_args()

    takelog_path = Path(args.takelog)
    video_dir = Path(args.videos)
    output_path = Path(args.output)
    bbox_config_path = Path(args.bbox_config)

    for p, label in [(takelog_path, "Take-Log"), (video_dir, "Video-Verzeichnis"),
                     (bbox_config_path, "Bbox-Config")]:
        if not p.exists():
            raise SystemExit(f"{label} nicht gefunden: {p}")

    print(f"Take-Log:    {takelog_path}")
    print(f"Videos:      {video_dir}")
    print(f"Bbox-Config: {bbox_config_path}")
    print(f"Output:      {output_path}")
    print(f"Device:      {args.device}")
    print()

    print("Pre-Check Take-Log und Videos...")
    df, skipped = validate_takelog_and_videos(takelog_path, video_dir)
    print(f"  {len(df)} verarbeitbare Takes, {len(skipped)} uebersprungen")
    if len(df) == 0:
        raise SystemExit("Keine verarbeitbaren Takes. Abbruch.")

    bbox_config = load_bbox_config(bbox_config_path)
    print(f"  {len(bbox_config)} Bbox-Eintraege geladen")
    print()

    iqa_metrics = init_iqa_metrics(device=args.device)
    print()

    print("Verarbeite Takes...")
    results = []
    for _, row in df.iterrows():
        take_nr = row["Take-Nr."]
        condition = row["Bedingung"]
        filename = row.get("Dateiname")
        bbox_id = row.get("BboxID", "") if "BboxID" in df.columns else ""

        if pd.isna(filename) or not str(filename).strip():
            continue
        video_path = video_dir / str(filename).strip()
        if not video_path.exists():
            continue

        is_ng = "_NG" in str(filename)
        print(f"  Take {take_nr} ({condition}{', NG' if is_ng else ''}): {filename}")

        metrics = process_take(video_path, condition, iqa_metrics, bbox_config, bbox_id)
        if metrics is None:
            continue

        results.append({
            "take_nr": take_nr,
            "bedingung": condition,
            "take": row.get("Take", ""),
            "dateiname": filename,
            "_ng": is_ng,
            **metrics,
        })

    if not results:
        raise SystemExit("Keine Takes erfolgreich verarbeitet.")

    print()
    print(f"Schreibe Ergebnisse: {output_path}")
    write_results_xlsx(results, output_path)

    print()
    print(f"Fertig. {len(results)} Takes verarbeitet.")
    print()
    print("Hinweise zur Interpretation:")
    print("  BRISQUE / NIQE: niedriger Wert = bessere Qualitaet (Naturbild-Referenz)")
    print("  MUSIQ / CLIP-IQA: hoeherer Wert = bessere Qualitaet (Naturbild-Referenz)")
    print("  Laplacian Motiv: hoeher = schaerferes Motiv")
    print("  Laplacian Wand: niedriger = weniger LED-Pixelstruktur sichtbar")
    print("  FFT-Moire: hoeher = staerkere periodische Strukturen")
    print("  Wand-Flow: Magnitude der Bewegung in der Wand-Region (kontextabhaengig)")
    print("  Wand-Konsistenz: hoeher = raeumlich homogenere Wand-Bewegung")
    print("  Zeitliche Varianz der Flow-Streuung: niedriger = stabiler ueber Zeit")
    print()
    print("Aggregat-Zeilen (M ± SD) im Sheet werden ueber OK-Takes berechnet,")
    print("NG-Takes sind in den Take-Zeilen sichtbar aber aus dem Aggregat ausgeschlossen.")


if __name__ == "__main__":
    main()
