"""Python Plotter v1.0.40

Browser-based Python Plotter, developed by Richard Li.

Streamlit conversion of the original PYRL V9.2.

Supported presets in v1.0:
- UV-VIS
- UV-VIS (eV)
- Thickness
- XRD
- CD
- gCD
- PL
- CP-PL
- gCPPL
- CV
- EL
- EL Time
- EIS
- CIE
- EL Spectrum
- EL Spectrum Comparison
- FTIR
- CP-EL
- gEL
- TR CP-EL
- TRPL
- TAS Heatmap
- TAS Kinetics
- Polarization-Resolved TAS

The original Tkinter PYRL V9.2 file is not modified.
"""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
import hashlib
import re
from typing import Dict, Optional, Tuple

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.path import Path as MplPath
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import EngFormatter, FuncFormatter, MultipleLocator, ScalarFormatter, NullLocator
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from scipy.optimize import curve_fit
from scipy.signal import savgol_filter, find_peaks
import streamlit as st


# =============================================================================
# Constants copied from / aligned with PYRL V9.2
# =============================================================================

PRESET_COLORS = [
    "#000000", "#C42238", "#066190", "#7DA494", "#f79059", "#9F8DB8",
    "#A8DDE1", "#75B5DC", "#478ECC", "#326DB6", "#2C4CA0", "#313772",
    "#FEE3CE", "#EABAA1", "#DC917B", "#D16D5B", "#C44438", "#B7282E",
    "#CFEADF", "#A4CBB7", "#81B095", "#669877", "#4D7E54", "#376439",
    "#EBCCE2", "#DDA1BE", "#C87D98", "#B25F79", "#9B3F5C", "#832440",
]

# Human-readable names for the exact V9.2 colors.  These labels are only UI
# helpers; the underlying hex values remain unchanged.
PALETTE_CHOICES = [
    ("Core — Black", "#000000"),
    ("Core — Red", "#C42238"),
    ("Core — Blue", "#066190"),
    ("Core — Sage", "#7DA494"),
    ("Core — Orange", "#f79059"),
    ("Core — Purple", "#9F8DB8"),
    ("Blue 1 — lightest", "#A8DDE1"),
    ("Blue 2", "#75B5DC"),
    ("Blue 3", "#478ECC"),
    ("Blue 4", "#326DB6"),
    ("Blue 5", "#2C4CA0"),
    ("Blue 6 — darkest", "#313772"),
    ("Warm 1 — lightest", "#FEE3CE"),
    ("Warm 2", "#EABAA1"),
    ("Warm 3", "#DC917B"),
    ("Warm 4", "#D16D5B"),
    ("Warm 5", "#C44438"),
    ("Warm 6 — darkest", "#B7282E"),
    ("Green 1 — lightest", "#CFEADF"),
    ("Green 2", "#A4CBB7"),
    ("Green 3", "#81B095"),
    ("Green 4", "#669877"),
    ("Green 5", "#4D7E54"),
    ("Green 6 — darkest", "#376439"),
    ("Magenta 1 — lightest", "#EBCCE2"),
    ("Magenta 2", "#DDA1BE"),
    ("Magenta 3", "#C87D98"),
    ("Magenta 4", "#B25F79"),
    ("Magenta 5", "#9B3F5C"),
    ("Magenta 6 — darkest", "#832440"),
]

MANUSCRIPT_COLORS = [
    ("Manuscript — Pristine QDs", "#DE6963"),
    ("Manuscript — 0.5 mg/mL", "#CEBBDD"),
    ("Manuscript — 1.0 mg/mL", "#AC90C6"),
    ("Manuscript — 1.5 mg/mL", "#8965AC"),
    ("Manuscript — 2.0 mg/mL", "#60417F"),
    ("Manuscript — TFE control", "#808080"),
    ("Manuscript — Electron side", "#3569A8"),
    ("Manuscript — Hole side", "#C65353"),
]
PALETTE_CHOICES += MANUSCRIPT_COLORS
PALETTE_NAME_TO_HEX = dict(PALETTE_CHOICES)
PALETTE_HEX_TO_NAME = {hex_value.lower(): name for name, hex_value in PALETTE_CHOICES}

EL_SPECTRUM_AUTO_PALETTES = {
    "Warm": [name for name, _ in PALETTE_CHOICES[12:18]],
    "Blue": [name for name, _ in PALETTE_CHOICES[6:12]],
    "Green": [name for name, _ in PALETTE_CHOICES[18:24]],
    "Magenta": [name for name, _ in PALETTE_CHOICES[24:30]],
}

EL_LABELS = [
    "Voltage (V)", "Current (mA)", "J (mA/cm²)", "cd", "L (cd/m²)",
    "Current Efficiency (cd/A)", "Luminous Flux (lm)", "Pₑ𝒻𝒻 (lm/W)",
    "x", "y", "u′", "v′", "Color Temp",
    "Dominant Wavelength (nm)", "Purity", "Peak Wavelength (nm)", "FWHM",
    "QE (%)", "Output Power (µW)", "Input Power (µW)", "Efficiency (%)",
    "Peak Counts", "Radiance (W/sr/m²)",
]

EL_TIME_LABELS = [
    "Time (s)", "Voltage (V)", "Current (mA)", "J (mA/cm²)", "cd", "L (cd/m²)",
    "Current Efficiency (cd/A)", "Luminous Flux (lm)", "Pₑ𝒻𝒻 (lm/W)",
    "x", "y", "u′", "v′", "Color Temp",
    "Dominant Wavelength (nm)", "Purity", "Peak Wavelength (nm)", "FWHM",
    "QE (%)", "Output Power (µW)", "Input Power (µW)", "Efficiency (%)",
    "Peak Counts",
]

EIS_LABELS = [
    "Index", "Frequency (Hz)", "Z' (Ω)", "-Z'' (Ω)",
    "Z (Ω)", "-Phase (°)", "Time (s)",
]

SIMPLE_PRESETS = {"UV-VIS", "UV-VIS (eV)", "Thickness", "XRD", "PL", "CV", "FTIR", "CP-EL", "gEL", "TR CP-PL", "TRPL"}
TABLE_PRESETS = {"EL", "EL Time", "EIS"}
ALL_PRESETS = [
    "UV-VIS", "UV-VIS (eV)", "Thickness", "XRD", "CD", "gCD",
    "PL", "CP-PL", "gCPPL", "CV",
    "EL", "EL Time", "EIS", "EL Spectrum", "EL Spectrum Comparison", "CIE", "FTIR",
    "CP-EL", "gEL", "TR CP-EL", "TR CP-PL", "TRPL",
    "TAS Heatmap", "TAS Kinetics", "Polarization-Resolved TAS",
]

# Native Streamlit selectboxes accept plain text rather than LaTeX/HTML.
# Use Unicode where a true subscript glyph exists; for CD/CPPL Unicode does not
# provide a complete subscript alphabet, so subscript parentheses make the intent
# visually explicit while internal preset keys remain unchanged.
PRESET_DISPLAY = {
    "UV-VIS": "UV–VIS",
    "UV-VIS (eV)": "UV–VIS (eV)",
    "Thickness": "Thickness",
    "XRD": "XRD",
    "CD": "CD",
    "gCD": "gCD",
    "PL": "PL",
    "CP-PL": "CP–PL",
    "gCPPL": "gCPPL",
    "CV": "CV",
    "EL": "EL",
    "EL Time": "EL Time",
    "EIS": "EIS",
    "EL Spectrum": "EL Spectrum",
    "EL Spectrum Comparison": "EL Spectrum Comparison",
    "CIE": "CIE",
    "FTIR": "FTIR",
    "CP-EL": "CP–EL",
    "gEL": "gEL",
    "TR CP-EL": "TR CP–EL",
    "TR CP-PL": "TR CP–PL",
    "TRPL": "TRPL",
}


# =============================================================================
# Page setup
# =============================================================================

st.set_page_config(
    page_title="Python Plotter",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("Python Plotter")
st.caption("Scientific data plotting and processing · Developed by Richard Li · v1.0.40")


# =============================================================================
# General data helpers
# =============================================================================

def _safe_name(value, fallback: str) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return fallback
    text = str(value).strip()
    return text if text and text.lower() != "nan" else fallback


def clean_dataset_filename(filename: str) -> str:
    """Return the human-readable sample/device name from an instrument export.

    Examples
    --------
    B16LED1 CH1_251121134425_Table.txt -> B16LED1 CH1
    B16LED1 CH1_Table.txt              -> B16LED1 CH1

    The timestamp pattern is intentionally conservative so meaningful
    underscores elsewhere in a sample name are preserved.
    """
    stem = Path(filename).stem.strip()

    # Typical EL-system export: <name>_<long numeric timestamp>_Table
    cleaned = re.sub(r"_\d{8,20}_Table$", "", stem, flags=re.IGNORECASE)

    # Also tolerate exports that contain _Table without a timestamp.
    cleaned = re.sub(r"_Table$", "", cleaned, flags=re.IGNORECASE)

    return cleaned.strip() or stem


def sanitize_export_filename(name: str, fallback: str = "exported_plot") -> str:
    """Make a graph title safe to use as a downloaded filename."""
    text = str(name or "").strip()
    if not text:
        text = fallback
    # Replace path separators and characters that commonly cause filesystem issues.
    text = re.sub(r'[\\/:*?"<>|]+', "_", text)
    text = re.sub(r"\s+", " ", text).strip(" .")
    return text or fallback


def _unique_name(name: str, existing: dict) -> str:
    if name not in existing:
        return name
    original = name
    suffix = 2
    while f"{original} ({suffix})" in existing:
        suffix += 1
    return f"{original} ({suffix})"


def optional_float(text: str):
    text = str(text).strip()
    return None if text == "" else float(text)


def to_numeric_pair(df: pd.DataFrame, x_label: str, y_label: str) -> Tuple[np.ndarray, np.ndarray]:
    x = pd.to_numeric(df[x_label], errors="coerce").to_numpy(dtype=float)
    y = pd.to_numeric(df[y_label], errors="coerce").to_numpy(dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    return x[mask], y[mask]


def to_decay_ratio_percent(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=float)
    mask = np.isfinite(arr)
    if not mask.any():
        return arr
    y0 = arr[mask][0]
    if y0 == 0:
        return arr
    return (arr / y0) * 100.0


def decay_axis_label(label: str) -> str:
    label_map = {
        "L (cd/m²)": "Luminance Decay Ratio (%)",
        "cd": "Luminance Decay Ratio (%)",
        "Current (mA)": "Current Decay Ratio (%)",
        "J (mA/cm²)": "Current Density Decay Ratio (%)",
    }
    return label_map.get(label, f"{label} Decay Ratio (%)")


# =============================================================================
# Parsers — preserve V9.2 file conventions
# =============================================================================

def parse_uvvis(file_bytes: bytes, energy: bool = False) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    raw = pd.read_csv(BytesIO(file_bytes), header=None, dtype=str)
    if raw.empty or raw.shape[1] < 2:
        raise ValueError("UV-Vis file must contain at least two columns.")

    sample_names = list(raw.iloc[0, ::2].values)
    data = raw.iloc[2:].reset_index(drop=True)
    x = pd.to_numeric(data.iloc[:, 0].astype(str).str.strip(), errors="coerce")

    result: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for i, raw_name in enumerate(sample_names):
        y_col = i * 2 + 1
        if y_col >= data.shape[1]:
            continue
        y = pd.to_numeric(data.iloc[:, y_col], errors="coerce")
        mask = x.notna() & y.notna() & (x > 200)
        if not mask.any():
            continue
        x_vals = x[mask].to_numpy(dtype=float)
        if energy:
            x_vals = 1240.0 / x_vals
        y_vals = y[mask].to_numpy(dtype=float)
        name = _unique_name(_safe_name(raw_name, f"Sample {i + 1}"), result)
        result[name] = (x_vals, y_vals)

    if not result:
        raise ValueError("No valid UV-Vis datasets were found in the uploaded file.")
    return result



def parse_thickness(file_bytes: bytes, filename: str) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Read a generic two-column profilometry/AFM line profile CSV.

    The first column is treated as lateral position x and the second as height z.
    Header rows are tolerated because non-numeric entries are coerced to NaN and
    removed. Dataset names are the filename stem (the .csv extension is removed).
    """
    df = pd.read_csv(BytesIO(file_bytes), header=None)
    if df.shape[1] < 2:
        raise ValueError(f"{filename}: Thickness CSV must contain at least two columns.")
    x = pd.to_numeric(df.iloc[:, 0], errors="coerce")
    z = pd.to_numeric(df.iloc[:, 1], errors="coerce")
    mask = x.notna() & z.notna()
    if not mask.any():
        raise ValueError(f"{filename}: no valid numeric x/z data found in the first two columns.")
    name = clean_dataset_filename(filename)
    return {
        name: (
            x[mask].to_numpy(dtype=float),
            z[mask].to_numpy(dtype=float),
        )
    }


def _valid_savgol_window(n_points: int, requested_window: int, polyorder: int) -> tuple[int, int]:
    """Return a valid odd Savitzky-Golay window and polynomial order."""
    if n_points < 3:
        return 1, 1
    w = int(max(1, requested_window))
    if w % 2 == 0:
        w += 1
    max_odd = n_points if n_points % 2 == 1 else n_points - 1
    w = min(w, max_odd)
    if w < 3:
        return 1, 1
    p = int(max(1, polyorder))
    p = min(p, w - 1)
    return w, p


def process_uvvis_spectrum(
    x: np.ndarray,
    y: np.ndarray,
    *,
    energy: bool = False,
    smooth: bool = False,
    smooth_window: int = 11,
    smooth_poly: int = 2,
    zero_at_reference: bool = False,
    reference_wavelength_nm: float | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply UV-Vis display/analysis processing in wavelength space.

    Processing order is smoothing first, then a vertical baseline shift so the
    processed absorbance at `reference_wavelength_nm` is exactly zero.  For the
    eV preset, the input/output x-axis remains energy, but processing is carried
    out after converting x back to wavelength so the smoothing follows the
    original spectral sampling.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    if x.size < 2:
        return x, y

    wavelength = 1240.0 / x if energy else x.copy()
    valid = np.isfinite(wavelength) & (wavelength > 0)
    wavelength = wavelength[valid]
    y = y[valid]
    if wavelength.size < 2:
        return x[valid], y

    # Work in monotonically increasing wavelength for smoothing/interpolation.
    order_wl = np.argsort(wavelength)
    wavelength = wavelength[order_wl]
    y_processed = y[order_wl].astype(float, copy=True)

    if smooth:
        w, p = _valid_savgol_window(len(y_processed), smooth_window, smooth_poly)
        if w >= 3:
            y_processed = savgol_filter(y_processed, window_length=w, polyorder=p, mode="interp")

    if zero_at_reference:
        if reference_wavelength_nm is None or not np.isfinite(reference_wavelength_nm):
            raise ValueError("A valid UV-Vis reference wavelength is required for zero shifting.")
        ref = float(reference_wavelength_nm)
        wl_min = float(np.nanmin(wavelength))
        wl_max = float(np.nanmax(wavelength))
        if ref < wl_min or ref > wl_max:
            raise ValueError(
                f"Reference wavelength {ref:g} nm is outside this dataset's range "
                f"({wl_min:g}–{wl_max:g} nm)."
            )
        baseline = float(np.interp(ref, wavelength, y_processed))
        y_processed = y_processed - baseline

    x_processed = 1240.0 / wavelength if energy else wavelength.copy()
    # Return with increasing displayed x for clean line plotting.
    order_x = np.argsort(x_processed)
    return x_processed[order_x], y_processed[order_x]


def uvvis_common_wavelength_range(
    datasets: Dict[str, Tuple[np.ndarray, np.ndarray]], energy: bool = False
) -> tuple[float, float] | None:
    """Return the wavelength interval shared by every UV-Vis dataset."""
    mins = []
    maxs = []
    for x, _y in datasets.values():
        arr = np.asarray(x, dtype=float)
        arr = arr[np.isfinite(arr) & (arr > 0)]
        if not arr.size:
            continue
        wl = 1240.0 / arr if energy else arr
        mins.append(float(np.nanmin(wl)))
        maxs.append(float(np.nanmax(wl)))
    if not mins:
        return None
    lo = max(mins)
    hi = min(maxs)
    if hi < lo:
        return None
    return lo, hi


def parse_xrd(file_bytes: bytes, filename: str) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    df = pd.read_csv(
        BytesIO(file_bytes), sep=r"\s+", skiprows=3, header=None, engine="python"
    )
    if df.shape[1] < 2:
        raise ValueError(f"{filename}: expected at least two columns after the 3-line header.")
    x = pd.to_numeric(df.iloc[:, 0], errors="coerce")
    y = pd.to_numeric(df.iloc[:, 1], errors="coerce")
    mask = x.notna() & y.notna()
    if not mask.any():
        raise ValueError(f"{filename}: no valid XRD data found.")
    return {
        clean_dataset_filename(filename): (
            x[mask].to_numpy(dtype=float),
            y[mask].to_numpy(dtype=float),
        )
    }


def parse_pl(file_bytes: bytes, filename: str) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    df = pd.read_csv(BytesIO(file_bytes), header=None)
    if df.shape[1] < 2:
        raise ValueError(f"{filename}: PL file must contain at least two columns.")
    x = pd.to_numeric(df.iloc[:, 0], errors="coerce")
    y = pd.to_numeric(df.iloc[:, 1], errors="coerce")
    mask = x.notna() & y.notna()
    x_vals = x[mask].to_numpy(dtype=float)
    y_vals = y[mask].to_numpy(dtype=float)
    integer_mask = np.isclose(np.mod(x_vals, 1.0), 0.0)
    x_vals = x_vals[integer_mask]
    y_vals = y_vals[integer_mask]
    if x_vals.size == 0:
        raise ValueError(f"{filename}: no valid integer-wavelength PL points found.")
    return {clean_dataset_filename(filename): (x_vals, y_vals)}


def parse_pl_uvvis_overlay(file_bytes: bytes, filename: str) -> Tuple[np.ndarray, np.ndarray]:
    """Read the UV-Vis trace used specifically as an optional PL overlay.

    The Cary-style file is treated as paired columns. Columns 1-2 (1-indexed)
    are the baseline/reference pair and are ignored; columns 3-4 are the
    wavelength/absorbance pair used for the overlay. The first two rows are
    treated as header/sample-name rows, matching the normal UV-Vis parser.
    """
    raw = pd.read_csv(BytesIO(file_bytes), header=None, dtype=str)
    if raw.shape[1] < 4:
        raise ValueError(
            f"{filename}: PL UV-Vis overlay requires at least four columns; "
            "columns 3 and 4 must be wavelength and absorbance."
        )
    data = raw.iloc[2:].reset_index(drop=True)
    x = pd.to_numeric(data.iloc[:, 2].astype(str).str.strip(), errors="coerce")
    y = pd.to_numeric(data.iloc[:, 3], errors="coerce")
    mask = x.notna() & y.notna() & (x > 200)
    if not mask.any():
        raise ValueError(f"{filename}: no valid UV-Vis data found in columns 3 and 4.")
    x_vals = x[mask].to_numpy(dtype=float)
    y_vals = y[mask].to_numpy(dtype=float)
    order = np.argsort(x_vals)
    return x_vals[order], y_vals[order]


def _linear_crossing_x(x0: float, y0: float, x1: float, y1: float, target: float) -> float:
    """Return the x position where the line segment crosses target y."""
    if not all(np.isfinite(v) for v in (x0, y0, x1, y1, target)):
        return np.nan
    if np.isclose(y1, y0):
        return float((x0 + x1) / 2.0)
    frac = (target - y0) / (y1 - y0)
    return float(x0 + frac * (x1 - x0))


def analyze_pl_spectrum(x: np.ndarray, y: np.ndarray) -> dict:
    """Peak/FWHM metrics using the crossings nearest the global PL maximum."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    if x.size < 3:
        raise ValueError("Need at least three valid PL points for peak/FWHM analysis.")

    order = np.argsort(x)
    x = x[order]
    y = y[order]
    peak_idx = int(np.nanargmax(y))
    peak_x = float(x[peak_idx])
    peak_y = float(y[peak_idx])
    half_y = peak_y / 2.0

    left_x = np.nan
    if peak_idx > 0:
        left_candidates = []
        for j in range(peak_idx):
            a = y[j] - half_y
            b = y[j + 1] - half_y
            if a == 0 or b == 0 or a * b < 0:
                left_candidates.append(j)
        if left_candidates:
            j = left_candidates[-1]  # crossing closest to peak
            left_x = _linear_crossing_x(x[j], y[j], x[j + 1], y[j + 1], half_y)

    right_x = np.nan
    if peak_idx < len(x) - 1:
        for j in range(peak_idx, len(x) - 1):
            a = y[j] - half_y
            b = y[j + 1] - half_y
            if a == 0 or b == 0 or a * b < 0:
                right_x = _linear_crossing_x(x[j], y[j], x[j + 1], y[j + 1], half_y)
                break  # crossing closest to peak

    left_hwhm = peak_x - left_x if np.isfinite(left_x) else np.nan
    right_hwhm = right_x - peak_x if np.isfinite(right_x) else np.nan
    fwhm = right_x - left_x if np.isfinite(left_x) and np.isfinite(right_x) else np.nan

    return {
        "Peak wavelength (nm)": peak_x,
        "Peak intensity": peak_y,
        "Half-max intensity": half_y,
        "Left half-max λ (nm)": left_x,
        "Right half-max λ (nm)": right_x,
        "Left HWHM (nm)": left_hwhm,
        "Right HWHM (nm)": right_hwhm,
        "FWHM (nm)": fwhm,
    }


def analyze_uvvis_peaks(
    x: np.ndarray,
    y: np.ndarray,
    energy: bool = False,
    prominence: float = 0.0,
    min_separation_x: float = 0.0,
    smooth_window: int = 1,
    search_min_x: float | None = None,
    search_max_x: float | None = None,
) -> list[dict]:
    """Detect all local UV-Vis absorbance maxima and return one row per peak.

    Peak finding operates on the spectrum supplied to this function.  The caller
    may therefore pass raw or already processed (smoothed/baseline-shifted) data.
    An optional extra detection-only smoothing window is retained for reuse by
    older workflows, but the UV-Vis UI now passes the processed spectrum directly.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    if x.size < 3:
        raise ValueError("Need at least three valid UV-Vis points for peak analysis.")

    # Sort in increasing x so peak separation has a consistent physical meaning.
    order = np.argsort(x)
    x = x[order]
    y = y[order]

    # Restrict peak detection to the requested search region. The full spectrum
    # is still plotted elsewhere; this mask affects only the peak-summary table.
    if search_min_x is not None or search_max_x is not None:
        lo = -np.inf if search_min_x is None else float(search_min_x)
        hi = np.inf if search_max_x is None else float(search_max_x)
        if hi < lo:
            lo, hi = hi, lo
        region = (x >= lo) & (x <= hi)
        x = x[region]
        y = y[region]
        if x.size < 3:
            raise ValueError("Peak-search range contains fewer than three valid UV-Vis points.")

    y_detect = y.copy()
    w = int(max(1, smooth_window))
    if w > 1 and y_detect.size >= 5:
        if w % 2 == 0:
            w += 1
        w = min(w, y_detect.size if y_detect.size % 2 == 1 else y_detect.size - 1)
        if w >= 3:
            # A low-order Savitzky-Golay filter preserves peak locations better
            # than a moving average. It is used only for detection.
            poly = min(2, w - 1)
            y_detect = savgol_filter(y_detect, window_length=w, polyorder=poly, mode="interp")

    # Convert the requested separation in x-units into a point distance using
    # the median sampling interval. find_peaks requires an integer distance.
    distance_pts = None
    if min_separation_x > 0 and x.size > 1:
        dx = np.diff(x)
        dx = np.abs(dx[np.isfinite(dx) & (dx != 0)])
        if dx.size:
            median_dx = float(np.median(dx))
            distance_pts = max(1, int(np.ceil(float(min_separation_x) / median_dx)))

    kwargs = {}
    if prominence > 0:
        kwargs["prominence"] = float(prominence)
    if distance_pts is not None:
        kwargs["distance"] = distance_pts

    peak_indices, props = find_peaks(y_detect, **kwargs)
    if peak_indices.size == 0:
        return []

    position_label = "Peak energy (eV)" if energy else "Peak wavelength (nm)"
    rows = []
    for n, idx in enumerate(peak_indices, 1):
        row = {
            "Peak #": n,
            position_label: float(x[idx]),
            "Absorbance at peak": float(y[idx]),
        }
        # Prominence is useful for judging whether a detected local maximum is
        # meaningful. If the user did not request a prominence threshold, ask
        # scipy to calculate it after detection for reporting only.
        rows.append(row)

    # Report prominences without changing which peaks were found.
    try:
        from scipy.signal import peak_prominences
        prominences = peak_prominences(y_detect, peak_indices)[0]
        for row, p in zip(rows, prominences):
            row["Prominence"] = float(p)
    except Exception:
        pass

    return rows


def parse_cv(file_bytes: bytes, filename: str) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Parse the CV convention used by V9.2: col 1 = x, col 3 = current ×1000."""
    suffix = Path(filename).suffix.lower()
    if suffix in {".xls", ".xlsx"}:
        df = pd.read_excel(BytesIO(file_bytes), header=None)
    elif suffix == ".csv":
        df = pd.read_csv(BytesIO(file_bytes), header=None)
    else:
        raise ValueError(f"{filename}: unsupported CV format '{suffix}'.")
    if df.shape[1] < 3:
        raise ValueError(f"{filename}: CV file must contain at least three columns.")
    x = pd.to_numeric(df.iloc[1:, 0], errors="coerce")
    y = pd.to_numeric(df.iloc[1:, 2], errors="coerce") * 1000.0
    mask = x.notna() & y.notna()
    if not mask.any():
        raise ValueError(f"{filename}: no valid CV data found.")
    return {
        clean_dataset_filename(filename): (
            x[mask].to_numpy(dtype=float),
            y[mask].to_numpy(dtype=float),
        )
    }


def parse_ftir(file_bytes: bytes, filename: str) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Read V9.2 two-column FTIR .dpt files (wavenumber, absorbance)."""
    try:
        df = pd.read_csv(
            BytesIO(file_bytes), header=None, comment="#", sep=r"[,\s]+", engine="python"
        )
    except Exception:
        df = pd.read_csv(BytesIO(file_bytes), header=None, comment="#", sep=r"\s+", engine="python")
    if df.shape[1] < 2:
        raise ValueError(f"{filename}: FTIR file must contain at least two columns.")
    x = pd.to_numeric(df.iloc[:, 0], errors="coerce")
    y = pd.to_numeric(df.iloc[:, 1], errors="coerce")
    mask = x.notna() & y.notna()
    if not mask.any():
        raise ValueError(f"{filename}: no valid FTIR numeric data found.")
    stem = Path(filename).stem
    name = stem.split("_", 1)[1] if "_" in stem else stem
    return {
        name: (
            x[mask].to_numpy(dtype=float),
            y[mask].to_numpy(dtype=float),
        )
    }


def read_cd_xydata(file_bytes: bytes, filename: str) -> Tuple[np.ndarray, np.ndarray]:
    """Read the XYDATA section of the CD CSV export used by V9.2."""
    df = pd.read_csv(BytesIO(file_bytes), header=None, usecols=[0, 1], on_bad_lines="skip")
    starts = df.index[df.iloc[:, 0].astype(str).str.strip().eq("XYDATA")]
    if len(starts) == 0:
        raise ValueError(f"{filename}: XYDATA row not found.")
    start = int(starts[0]) + 1
    end_candidates = df.index[(df.index > start) & df.iloc[:, 0].isna()]
    end = int(end_candidates.min()) if len(end_candidates) else len(df)
    data = df.iloc[start:end].copy()
    data.columns = ["X", "Y"]
    data["X"] = pd.to_numeric(data["X"], errors="coerce")
    data["Y"] = pd.to_numeric(data["Y"], errors="coerce")
    data = data.dropna(subset=["X", "Y"])
    if data.empty:
        raise ValueError(f"{filename}: no valid numeric CD data found after XYDATA.")
    return data["X"].to_numpy(dtype=float), data["Y"].to_numpy(dtype=float)


def is_cd_background(filename: str) -> bool:
    stem = Path(filename).stem.replace("-1", "")
    return stem.lower() == "bkg"


def parse_cd_raw_files(files) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Expose individual raw CD traces before V9.2 pair/background processing."""
    result: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for f in files:
        if Path(f.name).suffix.lower() != ".csv" or is_cd_background(f.name):
            continue
        try:
            x, y = read_cd_xydata(f.getvalue(), f.name)
        except Exception:
            # gCD uploads may also contain a UV-VIS CSV; ignore non-CD CSVs here.
            continue
        raw_name = re.sub(r"-1$", "", clean_dataset_filename(f.name))
        name = _unique_name(raw_name, result)
        result[name] = (x, y)
    return result


def process_cd_files(files, identifier_mode: bool = False) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Replicate V9.2 CD processing: mean of a two-file pair minus bkg.csv."""
    bkg_file = next((f for f in files if is_cd_background(f.name)), None)
    if bkg_file is None:
        raise ValueError("bkg.csv not found in uploaded files.")
    x_bkg, y_bkg = read_cd_xydata(bkg_file.getvalue(), bkg_file.name)

    sample_pairs: Dict[str, list] = {}
    for f in files:
        if is_cd_background(f.name):
            continue
        stem = Path(f.name).stem
        if stem.endswith("-1"):
            stem = stem[:-2]
        if not stem:
            continue
        sample_name = stem[:-1]  # exact V9.2 pairing convention
        sample_pairs.setdefault(sample_name, []).append(f)

    result: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    skipped: list[str] = []
    for sample_name, pair in sample_pairs.items():
        if len(pair) != 2:
            continue
        try:
            x1, y1 = read_cd_xydata(pair[0].getvalue(), pair[0].name)
            x2, y2 = read_cd_xydata(pair[1].getvalue(), pair[1].name)
        except Exception:
            continue
        if not np.array_equal(x1, x2):
            skipped.append(f"{pair[0].name} / {pair[1].name}: X-values mismatch")
            continue
        if not np.array_equal(x_bkg, x1):
            skipped.append(f"{sample_name}: background X-values do not match sample")
            continue
        y_processed = ((y1 + y2) / 2.0) - y_bkg
        out_name = sample_name
        if identifier_mode:
            match = re.search(r"B\d+F\d+", sample_name)
            if not match:
                continue
            out_name = match.group(0)
        result[out_name] = (x_bkg.copy(), y_processed)

    if not result:
        detail = f" ({'; '.join(skipped[:3])})" if skipped else ""
        raise ValueError("No valid two-file CD pairs could be processed." + detail)
    return result


def process_gcd_files(files, abs_threshold: float = 0.0) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Replicate V9.2 gCD = processed CD / (32980 × absorbance)."""
    cd_data = process_cd_files(files, identifier_mode=True)
    uvvis_file = next((f for f in files if "uv-vis" in f.name.lower()), None)
    if uvvis_file is None:
        raise ValueError("No UV-VIS file found; its filename must include 'UV-VIS'.")

    df = pd.read_csv(BytesIO(uvvis_file.getvalue()), header=None, dtype=str)
    sample_names = [df.iloc[0, i] for i in range(0, len(df.columns), 2)]
    data = df.iloc[2:].reset_index(drop=True)
    uv_x_series = pd.to_numeric(data.iloc[:, 0], errors="coerce")
    valid_x = uv_x_series.notna() & (uv_x_series > 200)
    uv_x = uv_x_series[valid_x].to_numpy(dtype=float)

    result: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for idx, raw_name in enumerate(sample_names):
        if not isinstance(raw_name, str) or not raw_name.strip():
            continue
        identifier = raw_name.strip().split()[-1]
        if identifier not in cd_data:
            continue
        y_index = idx * 2 + 1
        if y_index >= data.shape[1]:
            continue
        y_uv_series = pd.to_numeric(data.iloc[:, y_index], errors="coerce")
        y_uv = y_uv_series[valid_x].to_numpy(dtype=float)
        if len(uv_x) != len(y_uv):
            continue

        cd_x, y_cd = cd_data[identifier]
        rounded_cd_x = np.round(cd_x, 1)
        rounded_uv_x = np.round(uv_x, 1)
        mask_cd = np.isin(rounded_cd_x, rounded_uv_x)
        mask_uv = np.isin(rounded_uv_x, rounded_cd_x)
        x_common = cd_x[mask_cd]
        aligned_cd_y = y_cd[mask_cd]
        aligned_uv_y = y_uv[mask_uv]
        if len(aligned_cd_y) != len(aligned_uv_y) or len(aligned_cd_y) == 0:
            continue
        with np.errstate(divide="ignore", invalid="ignore"):
            gcd_y = np.where(
                aligned_uv_y >= float(abs_threshold),
                aligned_cd_y / (32980.0 * aligned_uv_y),
                0.0,
            )
        result[raw_name] = (x_common, gcd_y)
    if not result:
        raise ValueError("No UV-VIS samples could be matched to processed CD identifiers for gCD.")
    return result


def parse_cppl_file(
    file_bytes: bytes, filename: str, x_column: int = 1, y_column: int = 2
) -> Tuple[np.ndarray, np.ndarray]:
    """Read user-selected 1-based X/Y columns exactly like V9.2 CP-PL."""
    if x_column < 1 or y_column < 1:
        raise ValueError(f"{filename}: CP-PL column numbers must be ≥ 1.")
    df = pd.read_csv(BytesIO(file_bytes), header=None)
    xi, yi = x_column - 1, y_column - 1
    if xi >= df.shape[1] or yi >= df.shape[1]:
        raise ValueError(
            f"{filename}: selected columns exceed file width ({df.shape[1]} columns)."
        )
    x = pd.to_numeric(df.iloc[:, xi], errors="coerce")
    y = pd.to_numeric(df.iloc[:, yi], errors="coerce")
    mask = x.notna() & y.notna()
    if not mask.any():
        raise ValueError(f"{filename}: no valid numeric CP-PL data found in selected columns.")
    return x[mask].to_numpy(dtype=float), y[mask].to_numpy(dtype=float)


def cppl_group_pairs(files) -> Dict[str, Dict[str, object]]:
    groups: Dict[str, Dict[str, object]] = {}
    for f in files:
        stem = Path(f.name).stem
        pre = stem.split("_")[0]
        hand = None
        if re.search(r"RCP", pre, re.IGNORECASE):
            hand = "RCP"
        if re.search(r"LCP", pre, re.IGNORECASE) and hand is None:
            hand = "LCP"
        if hand is None:
            continue
        root = re.sub(r"(RCP|LCP)$", "", pre, flags=re.IGNORECASE).strip() or pre
        groups.setdefault(root, {})[hand] = f
    return groups


def process_gcppl_files(files, column_settings: dict) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Pair LCP/RCP CP-PL scans and calculate 2(IL-IR)/(IL+IR), as in V9.2."""
    groups = cppl_group_pairs(files)
    result: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for root, pair in groups.items():
        if "RCP" not in pair or "LCP" not in pair:
            continue
        fr_file = pair["RCP"]
        fl_file = pair["LCP"]
        xr_col, yr_col = column_settings.get(fr_file.name, (1, 2))
        xl_col, yl_col = column_settings.get(fl_file.name, (1, 2))
        try:
            x_r, y_r = parse_cppl_file(fr_file.getvalue(), fr_file.name, xr_col, yr_col)
            x_l, y_l = parse_cppl_file(fl_file.getvalue(), fl_file.name, xl_col, yl_col)
        except Exception:
            continue
        if len(x_r) < 2 or len(x_l) < 2:
            continue
        order_r = np.argsort(x_r)
        order_l = np.argsort(x_l)
        x_r, y_r = x_r[order_r], y_r[order_r]
        x_l, y_l = x_l[order_l], y_l[order_l]
        xmin = max(np.min(x_r), np.min(x_l))
        xmax = min(np.max(x_r), np.max(x_l))
        if xmax <= xmin:
            continue
        npts = max(len(x_r), len(x_l))
        x_common = np.linspace(xmin, xmax, npts)
        fr = interp1d(x_r, y_r, kind="linear", bounds_error=False, fill_value=np.nan)
        fl = interp1d(x_l, y_l, kind="linear", bounds_error=False, fill_value=np.nan)
        y_rcp = fr(x_common)
        y_lcp = fl(x_common)
        denom = y_lcp + y_rcp
        valid = np.isfinite(y_lcp) & np.isfinite(y_rcp) & (denom != 0)
        if not np.any(valid):
            continue
        result[root] = (
            x_common[valid],
            2.0 * (y_lcp[valid] - y_rcp[valid]) / denom[valid],
        )
    if not result:
        raise ValueError(
            "No valid LCP/RCP CP-PL pairs found. Filenames must contain LCP/RCP "
            "in the first underscore-separated block."
        )
    return result


def smooth_gcppl_curve(
    x: np.ndarray, y: np.ndarray, enabled: bool, window: int = 11, poly: int = 2
) -> Tuple[np.ndarray, np.ndarray]:
    if not enabled:
        return np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if len(y) < 5:
        return x, y
    window = max(int(window), int(poly) + 2)
    if window % 2 == 0:
        window += 1
    if window > len(y):
        window = len(y) if len(y) % 2 == 1 else len(y) - 1
    if window <= poly or window < 3:
        return x, y
    try:
        return x, savgol_filter(y, window_length=window, polyorder=int(poly))
    except Exception:
        return x, y



# =============================================================================
# Polarized EL / time-resolved parsers — migrated from V9.2
# =============================================================================

def parse_cpel_file(file_bytes: bytes, filename: str) -> Tuple[str, np.ndarray, np.ndarray]:
    """Read V9.2 CP-EL tab-delimited spectra.

    The first row is treated as a header/settings row; columns 1 and 2 are
    wavelength and intensity. Dataset naming follows the desktop convention:
    the first underscore-separated filename block.
    """
    df = pd.read_csv(BytesIO(file_bytes), header=None, delimiter="\t", dtype=str)
    if df.shape[1] < 2:
        raise ValueError(f"{filename}: CP-EL file must contain at least two columns.")
    data = df.iloc[1:].copy().reset_index(drop=True)
    x = pd.to_numeric(data.iloc[:, 0], errors="coerce")
    y = pd.to_numeric(data.iloc[:, 1], errors="coerce")
    mask = x.notna() & y.notna()
    if not mask.any():
        raise ValueError(f"{filename}: no valid CP-EL numeric data found.")
    name = Path(filename).stem.split("_")[0].strip() or clean_dataset_filename(filename)
    return name, x[mask].to_numpy(dtype=float), y[mask].to_numpy(dtype=float)


def process_gel_files(files) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Pair RCP/LCP CP-EL scans and calculate 2(IL-IR)/(IL+IR), as V9.2."""
    groups: Dict[str, Dict[str, object]] = {}
    for f in files:
        pre = Path(f.name).stem.split("_")[0]
        hand = None
        if re.search(r"RCP", pre, re.IGNORECASE):
            hand = "RCP"
        if re.search(r"LCP", pre, re.IGNORECASE) and hand is None:
            hand = "LCP"
        if hand is None:
            continue
        root = re.sub(r"(RCP|LCP)$", "", pre, flags=re.IGNORECASE).strip() or pre
        groups.setdefault(root, {})[hand] = f

    result: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for root, pair in groups.items():
        if "RCP" not in pair or "LCP" not in pair:
            continue
        try:
            _, x_r, y_r = parse_cpel_file(pair["RCP"].getvalue(), pair["RCP"].name)
            _, x_l, y_l = parse_cpel_file(pair["LCP"].getvalue(), pair["LCP"].name)
            if len(x_r) < 2 or len(x_l) < 2:
                continue

            # np.interp requires an increasing xp grid. V9.2 assumes this from
            # the instrument export; sort here without changing the calculation.
            order_r = np.argsort(x_r)
            order_l = np.argsort(x_l)
            x_r, y_r = x_r[order_r], y_r[order_r]
            x_l, y_l = x_l[order_l], y_l[order_l]

            xmin = max(x_l.min(), x_r.min())
            xmax = min(x_l.max(), x_r.max())
            mask_l = (x_l >= xmin) & (x_l <= xmax)
            if not np.any(mask_l):
                continue
            x_common = x_l[mask_l]
            y_l_common = y_l[mask_l]
            y_r_interp = np.interp(x_common, x_r, y_r)
            denom = y_l_common + y_r_interp
            valid = np.isfinite(denom) & (denom != 0)
            if not np.any(valid):
                continue
            result[root] = (
                x_common[valid],
                2.0 * (y_l_common[valid] - y_r_interp[valid]) / denom[valid],
            )
        except Exception:
            continue

    if not result:
        raise ValueError(
            "No valid RCP/LCP CP-EL pairs found. The first underscore-separated "
            "filename block must end in RCP/LCP (for example B6LED4RCP_...)."
        )
    return result


_TRCPPL_ORDER_RE = re.compile(r"^\S+\s+(\d+)(?:\s|$)")


def trcppl_filename_metadata(filename: str):
    """Return (first token, scan order) from names like '45 1.csv' or '315 2.csv'."""
    stem = Path(filename).stem.strip()
    match = _TRCPPL_ORDER_RE.search(stem)
    if not match:
        return None, None
    first_token = stem.split(None, 1)[0] if stem.split() else ""
    return first_token, int(match.group(1))


def trcppl_load_csv(file_bytes: bytes, filename: str) -> Tuple[np.ndarray, np.ndarray]:
    """TR CP-PL input: first column wavelength, second column intensity counts."""
    df = pd.read_csv(BytesIO(file_bytes), header=None)
    if df.shape[1] < 2:
        raise ValueError(f"{filename}: expected at least two columns (wavelength, intensity).")
    wavelength = pd.to_numeric(df.iloc[:, 0], errors="coerce")
    intensity = pd.to_numeric(df.iloc[:, 1], errors="coerce")
    mask = wavelength.notna() & intensity.notna()
    if not mask.any():
        raise ValueError(f"{filename}: no valid numeric TR CP-PL data in the first two columns.")
    return (
        wavelength[mask].to_numpy(dtype=float),
        intensity[mask].to_numpy(dtype=float),
    )


def process_trcppl_files(files, wavelength_min: float, wavelength_max: float):
    """Sort TR CP-PL scans by filename order and sum counts inside a wavelength window."""
    if wavelength_max < wavelength_min:
        wavelength_min, wavelength_max = wavelength_max, wavelength_min

    records = []
    seen_orders = set()
    for f in files:
        analyzer, order_num = trcppl_filename_metadata(f.name)
        if order_num is None:
            raise ValueError(
                f"{f.name}: could not find the scan number after the first space. "
                "Expected names such as '45 1.csv', '315 2.csv', '45 3.csv'."
            )
        if order_num in seen_orders:
            raise ValueError(f"Duplicate TR CP-PL scan/order number {order_num} found (including {f.name}).")
        seen_orders.add(order_num)

        wavelength, intensity = trcppl_load_csv(f.getvalue(), f.name)
        in_window = (
            np.isfinite(wavelength) & np.isfinite(intensity)
            & (wavelength >= wavelength_min) & (wavelength <= wavelength_max)
        )
        if not np.any(in_window):
            raise ValueError(
                f"{f.name}: no wavelength entries fall inside "
                f"{wavelength_min:g}–{wavelength_max:g} nm."
            )
        summed_counts = float(np.nansum(intensity[in_window]))
        records.append({
            "Scan number": int(order_num),
            "Analyzer": analyzer,
            "Filename": Path(f.name).stem,
            "Points summed": int(np.count_nonzero(in_window)),
            "Summed counts": summed_counts,
        })

    if not records:
        raise ValueError("No TR CP-PL files were uploaded.")

    summary = pd.DataFrame(records).sort_values("Scan number").reset_index(drop=True)
    x = summary["Scan number"].to_numpy(dtype=float)
    y = summary["Summed counts"].to_numpy(dtype=float)
    label = f"TR CP-PL {wavelength_min:g}–{wavelength_max:g} nm"
    return {label: (x, y)}, summary


_TRPEL_TAG_RE = re.compile(r"_P(\d+)\b", re.IGNORECASE)


def trcpel_split_prefix_and_order(filename: str):
    stem = Path(filename).stem
    if "_" not in stem:
        return None, None
    prefix, rest = stem.split("_", 1)
    match = _TRPEL_TAG_RE.search("_" + rest)
    order_num = int(match.group(1)) if match else None
    return prefix.strip(), order_num


def trcpel_load_txt(file_bytes: bytes, filename: str) -> pd.DataFrame:
    raw = pd.read_csv(BytesIO(file_bytes), sep=None, engine="python", header=None)
    if raw.shape[1] < 2:
        raise ValueError(f"{filename}: expected at least two columns.")
    data = raw.iloc[1:].copy()
    x = pd.to_numeric(data.iloc[:, 0], errors="coerce")
    y = pd.to_numeric(data.iloc[:, 1], errors="coerce")
    mask = x.notna() & y.notna()
    if not mask.any():
        raise ValueError(f"{filename}: no valid TR CP-EL numeric data found.")
    return pd.DataFrame({
        "wavelength_nm": x[mask].to_numpy(dtype=float),
        "intensity": y[mask].to_numpy(dtype=float),
    }).sort_values("wavelength_nm", ascending=True).reset_index(drop=True)


def process_trcpel_files(files) -> Dict[str, pd.DataFrame]:
    grouped: Dict[str, list] = {}
    for f in files:
        prefix, order_num = trcpel_split_prefix_and_order(f.name)
        if prefix is None or order_num is None:
            continue
        grouped.setdefault(prefix, []).append((order_num, f))

    result: Dict[str, pd.DataFrame] = {}
    for prefix, items in grouped.items():
        items.sort(key=lambda t: t[0])
        first_num, first_file = items[0]
        base = trcpel_load_txt(first_file.getvalue(), first_file.name)
        wl = base["wavelength_nm"].to_numpy(dtype=float)
        merged = pd.DataFrame({"wavelength_nm": wl})
        for order_num, f in items:
            df = trcpel_load_txt(f.getvalue(), f.name)
            current_wl = df["wavelength_nm"].to_numpy(dtype=float)
            if len(df) != len(merged) or not np.allclose(current_wl, wl, rtol=0, atol=1e-6):
                raise ValueError(
                    f"Wavelength mismatch between {first_file.name} and {f.name}."
                )
            merged[str(order_num)] = df["intensity"].to_numpy(dtype=float)
        scan_cols = sorted([c for c in merged.columns if c.isdigit()], key=lambda c: int(c))
        result[prefix] = merged[["wavelength_nm"] + scan_cols]

    if not result:
        raise ValueError(
            "No TR CP-EL groups were recognized. Files need a prefix before the first "
            "underscore and an _P<number> tag, matching the V9.2 convention."
        )
    return result


def trpl_read_csv(file_bytes: bytes, filename: str) -> Tuple[np.ndarray, np.ndarray]:
    """V9.2 TRPL reader: skip 10 settings rows, then use first two columns."""
    df = pd.read_csv(
        BytesIO(file_bytes), skiprows=10, header=None, usecols=[0, 1], on_bad_lines="skip"
    )
    t = pd.to_numeric(df.iloc[:, 0], errors="coerce").to_numpy(dtype=float)
    intensity = pd.to_numeric(df.iloc[:, 1], errors="coerce").to_numpy(dtype=float)
    mask = np.isfinite(t) & np.isfinite(intensity)
    if not np.any(mask):
        raise ValueError(f"{filename}: no valid TRPL data after the 10-row header.")
    return t[mask], intensity[mask]


def trpl_mono(t, A1, tau1, C):
    return A1 * np.exp(-t / tau1) + C


def trpl_bi(t, A1, tau1, A2, tau2, C):
    return A1 * np.exp(-t / tau1) + A2 * np.exp(-t / tau2) + C


def trpl_tri(t, A1, tau1, A2, tau2, A3, tau3, C):
    return (
        A1 * np.exp(-t / tau1)
        + A2 * np.exp(-t / tau2)
        + A3 * np.exp(-t / tau3)
        + C
    )


def _trpl_order_components(components):
    """Return (A, tau) components sorted from the shortest to longest lifetime."""
    return sorted([(float(A), float(tau)) for A, tau in components], key=lambda p: p[1])


def trpl_fit(t: np.ndarray, intensity: np.ndarray, model: str = "bi") -> dict:
    """Fit one explicitly selected TRPL model: mono, bi, or tri exponential."""
    if model not in {"mono", "bi", "tri"}:
        raise ValueError(f"Unknown TRPL fit model: {model}")

    fit_t = np.linspace(t.min(), t.max(), 800)
    span = max(float(t.max() - t.min()), 1e-9)

    tail_n = max(5, intensity.size // 10)
    g_C = float(np.clip(np.median(intensity[-tail_n:]), 0.0, 0.2))
    I_corr = np.clip(intensity - g_C, 1e-12, None)
    I0 = float(I_corr[0])

    def guess_tau(level, default):
        idx = np.where(I_corr <= level * I0)[0]
        if idx.size:
            return max(float(t[idx[0]]), 1e-3)
        return default

    # Characteristic guesses spanning fast/intermediate/slow portions of the decay.
    g_fast = guess_tau(0.55, max(0.02 * span, 0.1))
    g_mid = guess_tau(0.20, max(0.12 * span, 0.5))
    g_slow = guess_tau(0.05, max(0.40 * span, 1.0))
    if g_mid <= g_fast:
        g_mid = max(3.0 * g_fast, g_fast + 0.5)
    if g_slow <= g_mid:
        g_slow = max(3.0 * g_mid, g_mid + 1.0)

    sigma = np.sqrt(np.clip(I_corr, 1e-4, None))

    if model == "mono":
        g_tau = guess_tau(np.exp(-1), max(0.15 * span, 0.5))
        p0 = [I0, g_tau, g_C]
        bounds = ([0, 1e-4, -0.05], [2.0, span * 20.0, 0.3])
        popt, _ = curve_fit(
            trpl_mono, t, intensity, p0=p0, bounds=bounds,
            sigma=sigma, absolute_sigma=False, maxfev=100000,
        )
        A1, tau1, C = map(float, popt)
        fit_I = trpl_mono(fit_t, A1, tau1, C)
        tau_avg_fit = tau1
        params = {"model": "mono", "A1": A1, "tau1": tau1, "C": C}

    elif model == "bi":
        p0 = [0.70 * I0, g_fast, 0.30 * I0, g_slow, g_C]
        bounds = (
            [0, 1e-4, 0, 1e-4, -0.05],
            [2.0, span * 20.0, 2.0, span * 20.0, 0.3],
        )
        popt, _ = curve_fit(
            trpl_bi, t, intensity, p0=p0, bounds=bounds,
            sigma=sigma, absolute_sigma=False, maxfev=120000,
        )
        A1, tau1, A2, tau2, C = map(float, popt)
        (A1, tau1), (A2, tau2) = _trpl_order_components([(A1, tau1), (A2, tau2)])
        fit_I = trpl_bi(fit_t, A1, tau1, A2, tau2, C)
        denom = max(A1 * tau1 + A2 * tau2, 1e-12)
        tau_avg_fit = (A1 * tau1**2 + A2 * tau2**2) / denom
        params = {
            "model": "bi", "A1": A1, "tau1": tau1,
            "A2": A2, "tau2": tau2, "C": C,
        }

    else:  # tri
        p0 = [0.50 * I0, g_fast, 0.30 * I0, g_mid, 0.20 * I0, g_slow, g_C]
        bounds = (
            [0, 1e-4, 0, 1e-4, 0, 1e-4, -0.05],
            [2.0, span * 20.0, 2.0, span * 20.0, 2.0, span * 20.0, 0.3],
        )
        popt, _ = curve_fit(
            trpl_tri, t, intensity, p0=p0, bounds=bounds,
            sigma=sigma, absolute_sigma=False, maxfev=180000,
        )
        A1, tau1, A2, tau2, A3, tau3, C = map(float, popt)
        comps = _trpl_order_components([(A1, tau1), (A2, tau2), (A3, tau3)])
        (A1, tau1), (A2, tau2), (A3, tau3) = comps
        fit_I = trpl_tri(fit_t, A1, tau1, A2, tau2, A3, tau3, C)
        denom = max(A1 * tau1 + A2 * tau2 + A3 * tau3, 1e-12)
        tau_avg_fit = (
            A1 * tau1**2 + A2 * tau2**2 + A3 * tau3**2
        ) / denom
        params = {
            "model": "tri", "A1": A1, "tau1": tau1,
            "A2": A2, "tau2": tau2, "A3": A3, "tau3": tau3, "C": C,
        }

    C = float(params.get("C", 0.0))
    I0_eff = max(float(intensity[0] - C), 1e-12)
    # NumPy compatibility: np.trapz was removed in newer NumPy releases.
    integrate_trapezoid = getattr(np, "trapezoid", None)
    if integrate_trapezoid is None:
        integrate_trapezoid = np.trapz
    area = integrate_trapezoid(np.clip(intensity - C, 0.0, None), t)
    tau_avg_int = float(area / I0_eff)
    return {
        "fit_t": fit_t, "fit_I": fit_I, "params": params,
        "tau_avg_fit": float(tau_avg_fit), "tau_avg_int": tau_avg_int,
    }


def trpl_process_single(
    t_in: np.ndarray, intensity_in: np.ndarray, model: str = "bi"
) -> Optional[dict]:
    t = np.asarray(t_in, dtype=float)
    intensity = np.asarray(intensity_in, dtype=float)
    if t.size == 0 or intensity.size == 0:
        return None
    k = int(np.argmax(intensity))
    t = t[k:]
    intensity = intensity[k:]
    t = t - t[0]
    maxI = float(np.max(intensity)) if intensity.size else 1.0
    intensity = intensity / max(maxI, 1e-12)
    fitted = trpl_fit(t, intensity, model=model)
    fitted.update({"t": t, "I": intensity})
    return fitted


def process_trpl_files(files, model: str = "bi") -> Dict[str, dict]:
    result: Dict[str, dict] = {}
    errors = []
    for f in files:
        try:
            t, intensity = trpl_read_csv(f.getvalue(), f.name)
            out = trpl_process_single(t, intensity, model=model)
            if out is not None:
                name = _unique_name(clean_dataset_filename(f.name), result)
                result[name] = out
        except Exception as exc:
            errors.append(f"{f.name}: {exc}")
    if not result:
        detail = "\n".join(errors[:5])
        raise ValueError("No valid TRPL datasets after processing." + (f"\n{detail}" if detail else ""))
    return result

def read_tabular_el(file_bytes: bytes, labels: list[str]) -> pd.DataFrame:
    """Read the EL/EL-Time table format used by V9.2.

    V9.2 ignores the first column and applies the fixed label list to the
    following columns.
    """
    df = pd.read_csv(BytesIO(file_bytes), delimiter="\t", skiprows=0)
    expected_cols = len(labels)
    if df.shape[1] < expected_cols + 1:
        raise ValueError(
            f"Expected at least {expected_cols + 1} columns including the leading index column; "
            f"found {df.shape[1]}."
        )
    out = df.iloc[:, 1:1 + expected_cols].copy()
    out.columns = labels
    return out


def parse_el_tables(files, time_mode: bool = False) -> Dict[str, pd.DataFrame]:
    labels = EL_TIME_LABELS if time_mode else EL_LABELS
    result: Dict[str, pd.DataFrame] = {}
    for f in files:
        name = _unique_name(clean_dataset_filename(f.name), result)
        result[name] = read_tabular_el(f.getvalue(), labels)
    return result


def parse_eis_file(file_bytes: bytes, filename: str) -> pd.DataFrame:
    suffix = Path(filename).suffix.lower()
    if suffix in {".xlsx", ".xls"}:
        df = pd.read_excel(BytesIO(file_bytes))
    else:
        df = pd.read_csv(BytesIO(file_bytes), sep=None, engine="python")
    if df.shape[1] < len(EIS_LABELS):
        raise ValueError(
            f"{filename}: expected at least {len(EIS_LABELS)} EIS columns; found {df.shape[1]}."
        )
    out = df.iloc[:, :len(EIS_LABELS)].copy()
    out.columns = EIS_LABELS
    return out


def parse_eis_files(files) -> Dict[str, pd.DataFrame]:
    result: Dict[str, pd.DataFrame] = {}
    for f in files:
        name = _unique_name(clean_dataset_filename(f.name), result)
        result[name] = parse_eis_file(f.getvalue(), f.name)
    return result


def parse_el_spectrum(file_bytes: bytes) -> Tuple[Dict[str, Tuple[np.ndarray, np.ndarray]], list[str]]:
    raw = pd.read_csv(BytesIO(file_bytes), header=None, delimiter="\t", dtype=str)
    if raw.empty or raw.shape[1] < 2:
        raise ValueError("EL Spectrum file must contain wavelength plus at least one spectrum column.")

    # Preserve original column positions and recognize instrument voltage headers.
    headers = [(i, str(v).strip()) for i, v in enumerate(raw.iloc[0]) if i > 0 and pd.notna(v)]
    explicit = [(i, name) for i, name in headers if re.fullmatch(r"(?:V\s*=\s*)?[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?\s*(?:\(\s*V\s*\)|V)", name, re.IGNORECASE)]
    # When explicit voltage headers exist, bare numeric metadata is not a spectrum.
    labels = explicit if explicit else headers
    data = raw.iloc[1:].reset_index(drop=True)
    x = pd.to_numeric(data.iloc[:, 0], errors="coerce")

    result: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for i, name in labels:
        y = pd.to_numeric(data.iloc[:, i], errors="coerce")
        mask = x.notna() & y.notna()
        if not mask.any():
            continue
        unique = _unique_name(name, result)
        result[unique] = (
            x[mask].to_numpy(dtype=float),
            y[mask].to_numpy(dtype=float),
        )

    if not result:
        raise ValueError("No valid EL spectra were found.")
    return result, list(result.keys())


def build_el_spectrum_metadata(table_bytes: bytes, spectrum_labels: list[str]) -> Dict[str, dict]:
    df = read_tabular_el(table_bytes, EL_LABELS)
    df = df.copy()
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["Voltage (V)"])
    if df.empty:
        raise ValueError("No valid voltage rows found in the EL table file.")

    voltages = df["Voltage (V)"].to_numpy(dtype=float)
    meta: Dict[str, dict] = {}
    for name in spectrum_labels:
        match = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", str(name))
        if not match:
            continue
        v_label = float(match.group(0))
        idx = int(np.argmin(np.abs(voltages - v_label)))
        row = df.iloc[idx]
        meta[name] = {col: row[col] for col in df.columns}
    return meta


def format_el_spectrum_legend(dataset_label: str, metric_name: str, metadata: Dict[str, dict]) -> str:
    if not metadata:
        return dataset_label

    key = dataset_label if dataset_label in metadata else None
    if key is None:
        m = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", str(dataset_label))
        if m:
            v_label = float(m.group(0))
            best_key = None
            best_diff = float("inf")
            for candidate in metadata:
                mc = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", str(candidate))
                if not mc:
                    continue
                diff = abs(float(mc.group(0)) - v_label)
                if diff < best_diff:
                    best_diff = diff
                    best_key = candidate
            key = best_key

    if key is None or metric_name not in metadata.get(key, {}):
        return dataset_label

    value = metadata[key][metric_name]
    try:
        value_float = float(value)
        text_val = f"{value_float:.3f}".rstrip("0").rstrip(".")
    except Exception:
        text_val = str(value)

    unit_match = re.search(r"\(([^)]+)\)", metric_name)
    if unit_match:
        return f"{text_val} {unit_match.group(1)}"
    return f"{metric_name} = {text_val}"


# =============================================================================
# CIE 1931 background / plotting
# =============================================================================

@st.cache_data(show_spinner=False)
def generate_cie_background(extent=(0.0, 0.8, 0.0, 0.9), res=650):
    """Generate the same true-CIE style background used by V9.2.

    Requires the `colour-science` package. If unavailable, the caller simply
    plots the CIE points without the background.
    """
    import colour

    xmin, xmax, ymin, ymax = extent
    xs = np.linspace(xmin, xmax, res)
    ys = np.linspace(ymin, ymax, int(res * (ymax - ymin) / (xmax - xmin)))
    xg, yg = np.meshgrid(xs, ys)

    eps = 1e-8
    valid = (yg > eps) & (xg >= 0) & (yg >= 0) & ((xg + yg) <= 1.0)

    X = np.zeros_like(xg)
    Y = np.ones_like(yg)
    Z = np.zeros_like(xg)
    X[valid] = xg[valid] / yg[valid]
    Z[valid] = (1.0 - xg[valid] - yg[valid]) / yg[valid]
    XYZ = np.stack([X, Y, Z], axis=-1)

    cs = colour.models.RGB_COLOURSPACES["sRGB"]
    RGB_lin = XYZ @ cs.matrix_XYZ_to_RGB.T
    RGB_lin = np.maximum(RGB_lin, 0.0)
    mx = np.max(RGB_lin, axis=-1, keepdims=True)
    scale = np.where(mx > 1.0, 1.0 / mx, 1.0)
    RGB_lin = RGB_lin * scale
    RGB = colour.models.eotf_inverse_sRGB(RGB_lin)
    RGB = np.clip(RGB, 0, 1)
    RGB[~valid] = 1.0

    cmfs = colour.MSDS_CMFS["CIE 1931 2 Degree Standard Observer"].copy().align(
        colour.SpectralShape(380, 780, 1)
    )
    xy_locus = colour.XYZ_to_xy(cmfs.values)
    poly_x = np.concatenate([xy_locus[:, 0], [xy_locus[0, 0]]])
    poly_y = np.concatenate([xy_locus[:, 1], [xy_locus[0, 1]]])

    p = MplPath(np.column_stack([poly_x, poly_y]))
    inside = p.contains_points(np.column_stack([xg.ravel(), yg.ravel()])).reshape(xg.shape)
    RGB[~inside] = 1.0
    return RGB, extent


def _parse_numeric_voltage_from_label(label: str) -> Optional[float]:
    match = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", str(label))
    if not match:
        return None
    try:
        return float(match.group(0))
    except Exception:
        return None


def parse_el_spectrum_comparison(files):
    """Return each sample's measured spectra indexed by numeric voltage."""
    samples = {}
    errors = []
    for f in files:
        try:
            spectra, labels = parse_el_spectrum(f.getvalue())
            stem = Path(f.name).stem.strip()
            stem = re.sub(r"(?:_\d{8,20})?[_ ](?:Spectrum|Spectra)$", "", stem, flags=re.IGNORECASE).strip()
            name = _unique_name(stem or Path(f.name).stem, samples)
            by_voltage = {}
            for label in labels:
                voltage = _parse_numeric_voltage_from_label(label)
                if voltage is None or not np.isfinite(voltage):
                    continue
                voltage = round(voltage, 8)
                if voltage in by_voltage:
                    raise ValueError(f"Duplicate spectra at {voltage:g} V; cannot select unambiguously.")
                by_voltage[voltage] = spectra[label]
            if not by_voltage:
                raise ValueError("No numeric voltage labels found.")
            samples[name] = by_voltage
        except Exception as exc:
            errors.append(f"{f.name}: {exc}")
    common = sorted(set.intersection(*(set(v) for v in samples.values()))) if samples else []
    return samples, common, errors


def pick_el_spectrum_auto_selection(
    names: list[str],
    start_voltage: float,
    step_voltage: float,
    count: int = 6,
) -> list[str]:
    parsed = []
    for name in names:
        v = _parse_numeric_voltage_from_label(name)
        if v is not None:
            parsed.append((name, v))
    if not parsed:
        return []

    remaining = parsed.copy()
    chosen: list[str] = []
    for i in range(count):
        target = start_voltage + i * step_voltage
        if not remaining:
            break
        best_idx = min(range(len(remaining)), key=lambda j: (abs(remaining[j][1] - target), remaining[j][1]))
        chosen.append(remaining.pop(best_idx)[0])

    chosen_sorted = sorted(chosen, key=lambda nm: (_parse_numeric_voltage_from_label(nm) if _parse_numeric_voltage_from_label(nm) is not None else float("inf")))
    return chosen_sorted


def draw_cie_background(ax):
    try:
        bg, extent = generate_cie_background()
        ax.imshow(bg, extent=extent, origin="lower", aspect="auto", zorder=0)
    except Exception:
        # Keep the CIE plot usable even if colour-science failed to import.
        pass
    ax.set_xlim(0.0, 0.8)
    ax.set_ylim(0.001, 0.9)
    ax.xaxis.set_major_locator(MultipleLocator(0.1))
    ax.yaxis.set_major_locator(MultipleLocator(0.1))
    ax.grid(True, alpha=0.25)


def plot_cie_dataset(ax, df: pd.DataFrame, name: str, color: str, display_label: Optional[str] = None):
    x = pd.to_numeric(df["x"], errors="coerce").to_numpy(dtype=float)
    y = pd.to_numeric(df["y"], errors="coerce").to_numpy(dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    if x.size == 0:
        raise ValueError(f"{name}: no valid CIE x/y values found.")

    ax.scatter(
        x, y, s=40, c=color, edgecolors="black", linewidths=0.5,
        label=(display_label if display_label is not None else name), zorder=10,
    )

    if "L (cd/m²)" in df.columns:
        L = pd.to_numeric(df["L (cd/m²)"], errors="coerce").to_numpy(dtype=float)
        L = L[mask]
        if np.isfinite(L).any():
            idx = int(np.nanargmax(L))
            ax.scatter([x[idx]], [y[idx]], marker="s", s=60, color=color, zorder=11)


# =============================================================================
# Plot utilities
# =============================================================================

def apply_formatter(axis, fmt_name: str, scale_name: str):
    if fmt_name == "scientific":
        if scale_name != "log":
            fmt = ScalarFormatter(useMathText=True)
            fmt.set_scientific(True)
            fmt.set_powerlimits((-3, 3))
            axis.set_major_formatter(fmt)
    elif fmt_name == "engineering":
        axis.set_major_formatter(EngFormatter())
    elif fmt_name == "percent":
        axis.set_major_formatter(FuncFormatter(lambda value, _: f"{value * 100:.0f}%"))


def apply_manuscript_axes(fig, settings, *, preserve_cie_grid=False):
    """Apply optional 2D formatting without modifying plotted data or log locators."""
    for ax in fig.axes:
        if getattr(ax, "name", "") == "3d":
            continue
        twin = ax.yaxis.get_label_position() == "right"
        for axis_name, axis, scale, limits in (
            ("x", ax.xaxis, ax.get_xscale(), ax.get_xlim()),
            ("y2" if twin else "y", ax.yaxis, ax.get_yscale(), ax.get_ylim()),
        ):
            major, minor, show_minor, show_labels = settings[axis_name]
            for spacing, kind in ((major, "major"), (minor, "minor")):
                if spacing > 0 and scale == "linear" and (kind != "minor" or show_minor):
                    if not np.isfinite(spacing) or abs(limits[1]-limits[0])/spacing > 500:
                        raise ValueError(f"{axis_name.upper()} {kind} tick interval would create too many ticks; increase it.")
                    getattr(axis, f"set_{kind}_locator")(MultipleLocator(spacing))
            if not show_minor:
                axis.set_minor_locator(NullLocator())
            if axis_name == "x" and not twin:
                ax.tick_params(axis="x", which="both", direction=settings["direction"], top=settings["top"])
                if not show_labels:
                    ax.tick_params(axis="x", which="both", labelbottom=False)
            elif axis_name != "x":
                ax.tick_params(axis="y", which="both", direction=settings["direction"], right=True if twin else settings["right"])
                if not show_labels:
                    ax.tick_params(axis="y", which="both", labelright=False, labelleft=False)
        for side in ("left", "right", "top", "bottom"):
            ax.spines[side].set_visible(settings["borders"] or side in ("bottom", "right" if twin else "left"))
        if not preserve_cie_grid or settings["grid"]:
            ax.grid(True, which="major", alpha=0.25) if settings["grid"] else ax.grid(False, which="major")
        if settings["hide_legend"] and ax.get_legend() is not None:
            ax.get_legend().remove()
        if settings["tick_font"] > 0:
            ax.tick_params(axis="both", which="major", labelsize=settings["tick_font"])
        if settings["hide_y_ticks"] and not twin:
            ax.tick_params(axis="y", which="both", left=False, right=False, labelleft=False)
        if settings["hide_x_ticks"]:
            ax.tick_params(axis="x", which="both", bottom=False, top=False, labelbottom=False)


def default_axis_labels(preset: str):
    if preset == "UV-VIS":
        return "Wavelength (nm)", "Absorbance"
    if preset == "UV-VIS (eV)":
        return "Energy (eV)", "Absorbance"
    if preset == "Thickness":
        return "X (nm)", "Z (nm)"
    if preset == "XRD":
        return r"2θ (Degrees)", "Intensity (Counts)"
    if preset == "CD":
        return "Wavelength (nm)", "CD (mdeg)"
    if preset == "gCD":
        return "Wavelength (nm)", r"$g_{\mathrm{CD}}$"
    if preset == "PL":
        return "Wavelength (nm)", "Counts"
    if preset == "CP-PL":
        return "Wavelength (nm)", "Intensity (Counts)"
    if preset == "gCPPL":
        return "Wavelength (nm)", r"$g_{\mathrm{CPPL}}$"
    if preset == "CV":
        return "Potential (V)", "Current (mA)"
    if preset == "FTIR":
        return r"Wavenumber (cm$^{-1}$)", "Absorbance"
    if preset == "CP-EL":
        return "Wavelength (nm)", "EL Intensity (Counts)"
    if preset == "gEL":
        return "Wavelength (nm)", r"$g_{\mathrm{EL}}$"
    if preset == "TR CP-PL":
        return "Scan number", "Summed PL intensity (counts)"
    if preset == "TRPL":
        return "Time (ns)", "Normalized Intensity (a.u.)"
    if preset == "CIE":
        return "CIE x", "CIE y"
    if preset in {"EL Spectrum", "EL Spectrum Comparison"}:
        return "Wavelength (nm)", "Light Intensity (Counts)"
    return "X", "Y"



TRCPEL_2D_HALF_WINDOW_NM = 5.0


def clip_spectral_line(wavelength, intensity, lower, upper):
    """Clip piecewise-linear display segments to the visible Z interval.

    Boundary intersections are for rendering only; original data are unchanged.
    NaN separators prevent connections across hidden parts of a spectrum.
    """
    x, z = np.asarray(wavelength, float), np.asarray(intensity, float)
    if lower is None and upper is None:
        return x, z
    lo = -np.inf if lower is None else float(lower)
    hi = np.inf if upper is None else float(upper)
    xx, zz = [], []
    for i in range(len(x)-1):
        a,b,c,d = x[i],x[i+1],z[i],z[i+1]
        if not np.all(np.isfinite([a,b,c,d])):
            continue
        delta = d-c
        if delta == 0:
            if not lo <= c <= hi:
                continue
            t0,t1 = 0.,1.
        else:
            t0 = max(0., min((lo-c)/delta,(hi-c)/delta))
            t1 = min(1., max((lo-c)/delta,(hi-c)/delta))
            if t0 > t1:
                continue
        xa,xb = a+t0*(b-a),a+t1*(b-a)
        za,zb = np.clip(c+t0*delta,lo,hi),np.clip(c+t1*delta,lo,hi)
        if not xx or not (np.isclose(xx[-1],xa,rtol=0,atol=1e-10) and np.isclose(zz[-1],za,rtol=0,atol=1e-8)):
            if xx:
                xx.append(np.nan); zz.append(np.nan)
            xx.append(xa); zz.append(za)
        xx.append(xb); zz.append(zb)
    if len(x)==1 and np.isfinite(z[0]) and lo <= z[0] <= hi:
        return x,z
    return np.array(xx),np.array(zz)


def trcpel_polarization_group(scan, first_scan, repeats):
    """Use original scan numbers, so restricting the scan range never resets the sequence."""
    return ((int(scan)-int(first_scan)) // max(1,int(repeats))) % 2


def build_trcpel_figure(
    *,
    selected: list[str],
    trcpel_data: Dict[str, pd.DataFrame],
    styles: dict,
    mode: str,
    target_wavelength: float,
    normalize_2d: bool,
    title: str,
    fig_width: float,
    fig_height: float,
    x_min,
    x_max,
    y_min,
    y_max,
    z_min,
    z_max,
    x_scale: str,
    y_scale: str,
    x_format: str,
    y_format: str,
    border_thickness: float,
    line_thickness: float,
    marker_size: float,
    marker_edge_width: float,
    major_tick_length: float,
    major_tick_width: float,
    x_minor_tick_length: float,
    x_minor_tick_width: float,
    y_minor_tick_length: float,
    y_minor_tick_width: float,
    axis_fontsize: int,
    title_fontsize: int,
    legend_fontsize: int,
    legend_position: str,
    backgrounds: list[dict],
    style_3d: str = "Surface",
    normalize_3d: bool = False,
    elevation: float = 25,
    azimuth: float = -60,
    repeats_per_angle: int = 1,
    first_polarization: str = "Unassigned",
    first_scan_override: Optional[int] = None,
    first_color: str = "#8965AC",
    second_color: str = "#C5B1DE",
    show_polarization_legend: bool = True,
    zoom_3d: float = 0.92,
    orientation: str = "Scan number first",
    scan_aspect: float = 1.0, wavelength_aspect: float = 1.0, intensity_aspect: float = 1.0,
    reverse_scan: bool = False, reverse_wavelength: bool = False,
    surface_color: str = "Polarization blocks", show_block_labels: bool = False,
    surface_opacity: float = 0.85, surface_softness: float = 0.15,
):
    """Build the TR CP-EL 2D integrated-intensity view or 3D surface view.

    In 2D mode, each plotted point is the sum of all spectral intensities within
    ±TRCPEL_2D_HALF_WINDOW_NM of target_wavelength. 3D preserves measured scan intensities without filtering.
    """
    if not selected:
        raise ValueError("Select at least one TR CP-EL dataset.")

    if mode == "2D":
        fig, ax = plt.subplots(figsize=(fig_width, fig_height))
        window_low = float(target_wavelength) - TRCPEL_2D_HALF_WINDOW_NM
        window_high = float(target_wavelength) + TRCPEL_2D_HALF_WINDOW_NM

        for name in selected:
            if name not in trcpel_data:
                continue
            df = trcpel_data[name]
            wl = df["wavelength_nm"].to_numpy(dtype=float)
            scan_cols = sorted([c for c in df.columns if c.isdigit()], key=lambda c: int(c))
            if not scan_cols:
                continue

            wl_mask = np.isfinite(wl) & (wl >= window_low) & (wl <= window_high)
            if not np.any(wl_mask):
                raise ValueError(
                    f"{name}: no wavelength points found from {window_low:g} to {window_high:g} nm."
                )

            x = np.array([int(c) for c in scan_cols], dtype=int)
            # Sum every measured spectral intensity within the fixed ±5 nm window for each scan.
            y = (
                df.loc[wl_mask, scan_cols]
                .apply(pd.to_numeric, errors="coerce")
                .sum(axis=0, skipna=True)
                .to_numpy(dtype=float)
            )

            if normalize_2d:
                finite_y = y[np.isfinite(y)]
                if finite_y.size:
                    trace_max = float(np.nanmax(finite_y))
                    if trace_max != 0:
                        y = y / trace_max

            style = styles[name]
            marker = None if style["marker"] == "None" else style["marker"]
            display_label = style.get("legend_label", name)
            ax.plot(
                x, y,
                label=display_label,
                color=style["line_color"],
                linestyle=style["line_style"],
                linewidth=line_thickness,
                marker=marker,
                markersize=marker_size,
                markeredgewidth=marker_edge_width,
                markerfacecolor=style["marker_color"],
                markeredgecolor=style["marker_color"],
            )

        for bg in backgrounds:
            if bg["enabled"]:
                ax.axvspan(bg["xmin"], bg["xmax"], color=bg["color"], alpha=bg["alpha"], zorder=0)
        for spine in ax.spines.values():
            spine.set_linewidth(border_thickness)
            spine.set_visible(True)
        ax.set_xlabel("Scan number", fontsize=axis_fontsize)
        ax.set_ylabel("Normalized EL intensity (a.u.)" if normalize_2d else "Summed EL intensity (counts)", fontsize=axis_fontsize)
        ax.set_xscale(x_scale)
        ax.set_yscale(y_scale)
        if x_min is not None or x_max is not None:
            ax.set_xlim(left=x_min, right=x_max)
        if y_min is not None or y_max is not None:
            ax.set_ylim(bottom=y_min, top=y_max)
        apply_formatter(ax.xaxis, x_format, x_scale)
        apply_formatter(ax.yaxis, y_format, y_scale)
        ax.minorticks_on()
        ax.tick_params(axis="both", which="major", direction="in", length=major_tick_length, width=major_tick_width,
                       labelsize=axis_fontsize, top=False, right=False)
        ax.tick_params(axis="x", which="minor", direction="in", length=x_minor_tick_length,
                       width=x_minor_tick_width, top=False)
        ax.tick_params(axis="y", which="minor", direction="in", length=y_minor_tick_length,
                       width=y_minor_tick_width, right=False)
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(loc=legend_position, frameon=False, fontsize=legend_fontsize)
        if title:
            ax.set_title(title, fontsize=title_fontsize, fontweight="bold", pad=10)
        fig.tight_layout()
        return fig

    # Publication 3D: preserve every measured point and scan order.
    name = selected[0]
    df = trcpel_data[name]
    wl = df["wavelength_nm"].to_numpy(dtype=float)
    scan_cols = sorted([c for c in df.columns if str(c).isdigit()], key=lambda c: int(c))
    if not scan_cols:
        raise ValueError(f"{name}: no scan columns found.")
    scans = np.array([int(c) for c in scan_cols])
    Z = df[scan_cols].to_numpy(dtype=float).copy()
    # Common normalization across all scans, never per-scan normalization.
    if normalize_3d:
        finite = Z[np.isfinite(Z)]
        if not finite.size or finite.max() <= 0:
            raise ValueError("Cannot normalize: no positive finite intensity.")
        Z /= finite.max()
    # Preserve existing limit semantics: X=scan, Y=wavelength.
    wm = np.isfinite(wl)
    sm = np.ones(len(scans), dtype=bool)
    if x_min is not None: sm &= scans >= x_min
    if x_max is not None: sm &= scans <= x_max
    if y_min is not None: wm &= wl >= y_min
    if y_max is not None: wm &= wl <= y_max
    if not wm.any() or not sm.any():
        raise ValueError("Chosen X/Y limits exclude all TR CP-EL data.")
    w, n, z = wl[wm], scans[sm], Z[np.ix_(wm, sm)]
    order = np.argsort(w)
    w, z = w[order], z[order, :]
    if not np.isfinite(z).any():
        raise ValueError("No finite intensities in selected range.")
    fig = plt.figure(figsize=(fig_width, fig_height))
    ax = fig.add_subplot(111, projection="3d", proj_type="ortho")
    scan_first = orientation == "Scan number first"
    def coords(wavelength, scan):
        return (scan, wavelength) if scan_first else (wavelength, scan)
    if z_min is not None and z_max is not None and z_min >= z_max:
        raise ValueError("Z Min must be smaller than Z Max.")
    first_scan = int(scans[0]) if first_scan_override is None else int(first_scan_override)
    if first_scan > scans[0]:
        raise ValueError("First polarization-block scan must be no later than the first uploaded scan.")
    group_colors = [first_color, second_color]
    group_labels = {"LCP": ["LCP", "RCP"], "RCP": ["RCP", "LCP"]}.get(first_polarization, ["Angle 1", "Angle 2"])
    from matplotlib.colors import to_rgba
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator
    # Softness blends toward white without modifying spectral geometry.
    softness = float(np.clip(surface_softness, 0, 1))
    opacity = float(np.clip(surface_opacity, 0, 1))
    def soften(color):
        rgba = np.array(to_rgba(color), dtype=float)
        rgba[:3] = rgba[:3] * (1-softness) + softness
        return tuple(rgba)
    visible = np.isfinite(z)
    if z_min is not None: visible &= z >= z_min
    if z_max is not None: visible &= z <= z_max
    if not visible.any(): raise ValueError("Z limits exclude all spectral data.")
    groups = np.array([trcpel_polarization_group(scan, first_scan, repeats_per_angle) for scan in n])
    if style_3d == "Surface" and len(w) > 1 and len(n) > 1:
        # Split display facets exactly at half-scan polarization boundaries.
        # Insert only linearly interpolated geometry; acquired values are unchanged.
        ns, zs = n.astype(float), z
        if surface_color == "Polarization blocks":
            ns_list, zs_list = [float(n[0])], [z[:, 0]]
            repeat = max(1, int(repeats_per_angle))
            for j in range(len(n)-1):
                a, b = float(n[j]), float(n[j+1])
                k = int(np.floor((a-first_scan+0.5)/repeat))+1
                boundary = first_scan + k*repeat - 0.5
                while boundary < b:
                    if boundary > a:
                        t = (boundary-a)/(b-a)
                        ns_list.append(boundary)
                        zs_list.append((1-t)*z[:,j]+t*z[:,j+1])
                    boundary += repeat
                ns_list.append(b)
                zs_list.append(z[:,j+1])
            ns, zs = np.asarray(ns_list), np.column_stack(zs_list)
        surface_visible = np.isfinite(zs)
        if z_min is not None: surface_visible &= zs >= z_min
        if z_max is not None: surface_visible &= zs <= z_max
        W, N = np.meshgrid(w, ns, indexing="ij")
        X, Y = coords(W, N)
        cmap = LinearSegmentedColormap.from_list("manuscript_intensity", [soften(c) for c in ["#F2EDF7", "#C5B1DE", "#8965AC", "#60417F"]])
        options = dict(linewidth=0, antialiased=False, rstride=1, cstride=1, shade=False)
        if surface_color == "Polarization blocks":
            mid = (ns[:-1]+ns[1:])/2
            face_groups = (np.floor((mid-first_scan+0.5)/max(1,repeats_per_angle)).astype(int)%2)
            colors = np.array([soften(group_colors[g]) for g in np.r_[face_groups,face_groups[-1]]])
            options["facecolors"] = np.broadcast_to(colors[None,:,:], (len(w),len(ns),4)).copy()
        elif surface_color == "Scan progression":
            ramp = LinearSegmentedColormap.from_list("scan_progression", [soften("#D9C8EA"), soften("#60417F")])
            colors = ramp((n-n.min()) / max(1, n.max()-n.min()))
            options["facecolors"] = np.broadcast_to(colors[None,:,:], (len(w),len(n),4)).copy()
        else:
            options.update(cmap=cmap, vmin=z_min, vmax=z_max)
        surface = ax.plot_surface(X, Y, np.where(surface_visible,zs,np.nan), **options)
        surface.set_edgecolor("none")
        surface.set_linewidth(0)
        surface.set_antialiased(False)
        # Rasterize only the surface to eliminate PDF polygon stitching artifacts.
        surface.set_rasterized(True)
        surface.set_alpha(opacity)
    else:
        for j, scan in enumerate(n):
            wc, zc = clip_spectral_line(w,z[:,j],z_min,z_max)
            if not np.isfinite(zc).any(): continue
            xc,yc = coords(wc, np.full(len(wc), scan))
            ax.plot(xc,yc,zc,color=group_colors[groups[j]], linewidth=max(0.7,min(1.8,line_thickness*.65)))
    if show_polarization_legend and (style_3d != "Surface" or surface_color == "Polarization blocks" or len(n)==1 or len(w)==1):
        handles = [Line2D([0],[0],color=soften(group_colors[g]) if style_3d == "Surface" and len(n)>1 and len(w)>1 else group_colors[g],alpha=opacity if style_3d == "Surface" and len(n)>1 and len(w)>1 else 1.0,lw=3,label=group_labels[g]) for g in sorted(set(groups))]
        ax.legend(handles=handles,loc="upper left",bbox_to_anchor=(0,1.02),frameon=False,fontsize=max(8,legend_fontsize-2),ncol=2)
    if show_block_labels:
        blocks = (n-first_scan)//max(1,repeats_per_angle)
        span = (z_max if z_max is not None else np.nanmax(z[visible])) - (z_min if z_min is not None else np.nanmin(z[visible]))
        for block in np.unique(blocks):
            js = np.flatnonzero(blocks==block)
            j = js[len(js)//2]
            v = np.where(visible[:,j],z[:,j],np.nan)
            if not np.isfinite(v).any(): continue
            i = np.nanargmax(v)
            xx,yy=coords(w[i],n[j])
            # Labels placed just above the measured peak, no artificial intensity shift.
            ax.text(xx,yy,v[i]+.035*span,group_labels[groups[j]],ha="center",va="bottom",fontsize=max(8,axis_fontsize-4),color="#222222")
    scan_lim = (x_min if x_min is not None else n.min(), x_max if x_max is not None else n.max())
    wave_lim = (y_min if y_min is not None else w.min(), y_max if y_max is not None else w.max())
    if scan_lim[0]==scan_lim[1]: scan_lim=(scan_lim[0]-.5,scan_lim[1]+.5)
    if wave_lim[0]==wave_lim[1]: wave_lim=(wave_lim[0]-.5,wave_lim[1]+.5)
    if reverse_scan: scan_lim=scan_lim[::-1]
    if reverse_wavelength: wave_lim=wave_lim[::-1]
    ax.set_xlabel("Scan number" if scan_first else "Wavelength (nm)",fontsize=max(9,axis_fontsize-2),labelpad=10)
    ax.set_ylabel("Wavelength (nm)" if scan_first else "Scan number",fontsize=max(9,axis_fontsize-2),labelpad=7)
    ax.set_zlabel("Normalized EL intensity" if normalize_3d else "EL intensity (counts)", fontsize=max(9,axis_fontsize-2), labelpad=10)
    ax.zaxis.set_rotate_label(True)
    ax.set_xlim(*(scan_lim if scan_first else wave_lim))
    ax.set_ylim(*(wave_lim if scan_first else scan_lim))
    ax.tick_params(labelsize=max(8,axis_fontsize-5),pad=2)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4,integer=scan_first, prune="both"))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4,integer=not scan_first, prune="both"))
    ax.zaxis.set_major_locator(MaxNLocator(nbins=4))
    for axis in (ax.xaxis,ax.yaxis,ax.zaxis):
        axis.pane.set_facecolor((1,1,1,0))
        axis.pane.set_edgecolor((1,1,1,0))
        axis.line.set_color("#333333")
        axis.line.set_linewidth(1.0)
    ax.grid(False)
    ax.view_init(elev=elevation,azim=azimuth)
    aspect = (scan_aspect,wavelength_aspect,intensity_aspect) if scan_first else (wavelength_aspect,scan_aspect,intensity_aspect)
    try: ax.set_box_aspect(aspect,zoom=zoom_3d)
    except TypeError: ax.set_box_aspect(aspect)
    if z_min is not None or z_max is not None: ax.set_zlim(bottom=z_min,top=z_max)
    if title:
        ax.set_title(title, fontsize=title_fontsize, fontweight="bold", pad=10)
    fig.subplots_adjust(left=.035, right=.91, bottom=.12, top=.94)
    return fig

def build_figure(
    *,
    preset: str,
    selected: list[str],
    primary_datasets: Dict[str, Tuple[np.ndarray, np.ndarray]],
    secondary_datasets: Optional[Dict[str, Tuple[np.ndarray, np.ndarray]]],
    cie_frames: Optional[Dict[str, pd.DataFrame]],
    trpl_processed: Optional[Dict[str, dict]],
    trpl_lifetime_display: str,
    styles: dict,
    plot_mode: str,
    title: str,
    fig_width: float,
    fig_height: float,
    x_min,
    x_max,
    y_min,
    y_max,
    y2_min,
    y2_max,
    x_scale: str,
    y_scale: str,
    y2_scale: str,
    x_format: str,
    y_format: str,
    y2_format: str,
    border_thickness: float,
    line_thickness: float,
    marker_size: float,
    marker_edge_width: float,
    major_tick_length: float,
    major_tick_width: float,
    x_minor_tick_length: float,
    x_minor_tick_width: float,
    y_minor_tick_length: float,
    y_minor_tick_width: float,
    axis_fontsize: int,
    title_fontsize: int,
    legend_fontsize: int,
    legend_position: str,
    custom_text: str,
    text_fontsize: int,
    text_x: float,
    text_y: float,
    backgrounds: list[dict],
    x_label_override: Optional[str] = None,
    y_label_override: Optional[str] = None,
    y2_label_override: Optional[str] = None,
    el_spectrum_metadata: Optional[Dict[str, dict]] = None,
    el_spectrum_legend_metric: str = "Voltage (V)",
    el_spectrum_normalized: bool = False,
    el_spectrum_x_mode: str = "Wavelength (nm)",
    pl_uvvis_overlay: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    pl_uvvis_overlay_label: str = "UV-Vis",
    pl_uvvis_overlay_color: str = "#000000",
    pl_uvvis_overlay_linestyle: str = "--",
    pl_uvvis_normalize: bool = False,
    pl_normalized: bool = False,
    hide_y_tick_labels: bool = False,
):
    if plot_mode == "Stacked":
        fig, axs = plt.subplots(
            len(selected), 1, sharex=True,
            figsize=(fig_width, fig_height), squeeze=False,
        )
        axes = list(axs[:, 0])
        targets = list(zip(axes, selected))
    else:
        fig, ax = plt.subplots(figsize=(fig_width, fig_height))
        axes = [ax]
        targets = [(ax, name) for name in selected]

    xlabel, ylabel = default_axis_labels(preset)
    if x_label_override:
        xlabel = x_label_override
    if y_label_override:
        ylabel = y_label_override

    if preset in {"EL Spectrum", "EL Spectrum Comparison"}:
        xlabel = "Energy (eV)" if el_spectrum_x_mode == "Energy (eV)" else "Wavelength (nm)"
        if el_spectrum_normalized:
            ylabel = "Normalized EL Intensity (a.u.)"

    if preset == "PL":
        if pl_uvvis_overlay is not None and pl_uvvis_normalize:
            ylabel = "Normalized intensity / absorbance (a.u.)"
        elif pl_normalized:
            ylabel = "Normalized PL Intensity (a.u.)"

    secondary_axes = []
    secondary_by_primary = {}
    uv_overlay_drawn = set()

    for ax, name in targets:
        style = styles[name]
        color = style["line_color"]
        marker = None if style["marker"] == "None" else style["marker"]
        custom_legend_label = style.get("legend_label", name)

        if preset == "TRPL":
            if not trpl_processed or name not in trpl_processed:
                continue
            d = trpl_processed[name]
            ax.plot(
                d["t"], d["I"],
                linestyle="None", marker="o", markersize=marker_size, markeredgewidth=marker_edge_width,
                color=color, label=custom_legend_label,
            )
            ax.plot(
                d["fit_t"], d["fit_I"],
                color=color, linestyle=style["line_style"],
                linewidth=line_thickness, label="_nolegend_",
            )
        elif preset == "CIE":
            draw_cie_background(ax)
            plot_cie_dataset(ax, cie_frames[name], name, color, custom_legend_label)
        else:
            x, y = primary_datasets[name]
            if preset in {"EL Spectrum", "EL Spectrum Comparison"} and el_spectrum_x_mode == "Energy (eV)":
                x = 1240.0 / np.asarray(x, dtype=float)
            if preset in {"EL Spectrum", "EL Spectrum Comparison"} and el_spectrum_normalized:
                y = np.asarray(y, dtype=float)
                m = np.nanmax(y) if y.size else np.nan
                if np.isfinite(m) and m != 0:
                    y = y / m

            if preset == "PL" and (pl_normalized or (pl_uvvis_overlay is not None and pl_uvvis_normalize)):
                y = np.asarray(y, dtype=float)
                m = np.nanmax(np.abs(y)) if y.size else np.nan
                if np.isfinite(m) and m != 0:
                    y = y / m

            display_label = custom_legend_label
            if preset == "EL Spectrum" and custom_legend_label == name:
                # Preserve the existing automatic Voltage/Current/J/L legend conversion
                # until the user explicitly edits this dataset's legend name.
                display_label = format_el_spectrum_legend(
                    name, el_spectrum_legend_metric, el_spectrum_metadata or {}
                )

            ax.plot(
                x, y,
                color=color,
                linestyle=style["line_style"],
                linewidth=line_thickness,
                marker=marker,
                markersize=marker_size,
                markeredgewidth=marker_edge_width,
                markerfacecolor=style["marker_color"],
                markeredgecolor=style["marker_color"],
                label=display_label,
            )

            if secondary_datasets and name in secondary_datasets:
                x2, y2 = secondary_datasets[name]
                if ax not in secondary_by_primary:
                    secondary_by_primary[ax] = ax.twinx()
                    secondary_axes.append(secondary_by_primary[ax])
                ax2 = secondary_by_primary[ax]
                ax2.plot(
                    x2, y2,
                    color=color,
                    linestyle="--",
                    linewidth=line_thickness,
                    marker=marker,
                    markersize=marker_size,
                    markeredgewidth=marker_edge_width,
                    markerfacecolor=style["marker_color"],
                    markeredgecolor=style["marker_color"],
                    label=f"{display_label} ({y2_label_override or 'Y2'})",
                )
                ax2.set_ylabel(y2_label_override or "Y2", fontsize=axis_fontsize)
                ax2.set_yscale(y2_scale)
                if y2_min is not None or y2_max is not None:
                    ax2.set_ylim(bottom=y2_min, top=y2_max)
                apply_formatter(ax2.yaxis, y2_format, y2_scale)
                ax2.minorticks_on()
                ax2.tick_params(
                    axis="y", which="major", direction="in", length=major_tick_length, width=major_tick_width,
                    labelsize=axis_fontsize, right=True,
                )
                ax2.tick_params(
                    axis="y", which="minor", direction="in",
                    length=y_minor_tick_length, width=y_minor_tick_width, right=True,
                )
                for spine in ax2.spines.values():
                    spine.set_linewidth(border_thickness)

        # Optional Cary UV-Vis overlay for the PL preset. The overlay is a single
        # trace read from 1-indexed columns 3/4 of the separately uploaded file.
        if preset == "PL" and pl_uvvis_overlay is not None and ax not in uv_overlay_drawn:
            uv_overlay_drawn.add(ax)
            uv_x, uv_y = pl_uvvis_overlay
            uv_x = np.asarray(uv_x, dtype=float)
            uv_y = np.asarray(uv_y, dtype=float)
            if pl_uvvis_normalize:
                uv_plot = uv_y.copy()
                uv_max = np.nanmax(np.abs(uv_plot)) if uv_plot.size else np.nan
                if np.isfinite(uv_max) and uv_max != 0:
                    uv_plot = uv_plot / uv_max
                ax.plot(
                    uv_x, uv_plot,
                    color=pl_uvvis_overlay_color,
                    linestyle=pl_uvvis_overlay_linestyle,
                    linewidth=line_thickness,
                    label=pl_uvvis_overlay_label,
                )
            else:
                uv_ax = ax.twinx()
                uv_ax.plot(
                    uv_x, uv_y,
                    color=pl_uvvis_overlay_color,
                    linestyle=pl_uvvis_overlay_linestyle,
                    linewidth=line_thickness,
                    label=pl_uvvis_overlay_label,
                )
                uv_ax.set_ylabel("Absorbance", fontsize=axis_fontsize)
                uv_ax.set_yscale(y2_scale)
                if y2_min is not None or y2_max is not None:
                    uv_ax.set_ylim(bottom=y2_min, top=y2_max)
                apply_formatter(uv_ax.yaxis, y2_format, y2_scale)
                uv_ax.minorticks_on()
                uv_ax.tick_params(
                    axis="y", which="major", direction="in", length=major_tick_length, width=major_tick_width,
                    labelsize=axis_fontsize, right=True,
                )
                uv_ax.tick_params(
                    axis="y", which="minor", direction="in",
                    length=y_minor_tick_length, width=y_minor_tick_width, right=True,
                )
                for spine in uv_ax.spines.values():
                    spine.set_linewidth(border_thickness)
                secondary_axes.append(uv_ax)

        for spine in ax.spines.values():
            spine.set_linewidth(border_thickness)
            spine.set_visible(True)

        if preset != "CIE":
            for bg in backgrounds:
                if bg["enabled"]:
                    ax.axvspan(
                        bg["xmin"], bg["xmax"], color=bg["color"],
                        alpha=bg["alpha"], zorder=0,
                    )

        ax.set_xscale(x_scale)
        ax.set_yscale(y_scale)
        if x_min is not None or x_max is not None:
            ax.set_xlim(left=x_min, right=x_max)
        if y_min is not None or y_max is not None:
            ax.set_ylim(bottom=y_min, top=y_max)

        apply_formatter(ax.xaxis, x_format, x_scale)
        apply_formatter(ax.yaxis, y_format, y_scale)

        ax.minorticks_on()
        ax.tick_params(
            axis="both", which="major", direction="in",
            length=major_tick_length, width=major_tick_width, labelsize=axis_fontsize,
            top=False, right=False,
        )
        ax.tick_params(
            axis="x", which="minor", direction="in",
            length=x_minor_tick_length, width=x_minor_tick_width, top=False,
        )
        ax.tick_params(
            axis="y", which="minor", direction="in",
            length=y_minor_tick_length, width=y_minor_tick_width, right=False,
        )

        ax.set_ylabel(ylabel, fontsize=axis_fontsize)
        if hide_y_tick_labels:
            ax.tick_params(axis="y", which="both", labelleft=False)
        if plot_mode == "Stacked":
            ax.legend(loc=legend_position, frameon=False, fontsize=legend_fontsize)

    axes[-1].set_xlabel(xlabel, fontsize=axis_fontsize)

    if plot_mode == "Single":
        handles, labels = axes[0].get_legend_handles_labels()
        for sec_ax in secondary_axes:
            h2, l2 = sec_ax.get_legend_handles_labels()
            handles.extend(h2)
            labels.extend(l2)
        if handles:
            axes[0].legend(
                handles, labels, loc=legend_position,
                frameon=False, fontsize=legend_fontsize,
            )
    else:
        for ax in axes:
            ax.set_ylabel("")
        fig.text(0.015, 0.5, ylabel, va="center", rotation="vertical", fontsize=axis_fontsize)

    if title:
        axes[0].set_title(title, fontsize=title_fontsize, fontweight="bold", pad=10)

    if custom_text.strip():
        fig.text(
            text_x, 1.0 - text_y, custom_text.strip(), fontsize=text_fontsize,
            ha="center", va="center",
        )

    fig.tight_layout(rect=[0.03 if plot_mode == "Stacked" else 0, 0, 1, 1])
    return fig


EXPORT_FORMAT_OPTIONS = ["PNG (300 dpi)", "PNG (600 dpi)", "PNG (1200 dpi)", "PDF (vector)", "SVG (vector)"]
FONT_FAMILY_OPTIONS = ["Arial", "Helvetica", "Sans-serif", "Times New Roman"]


def figure_to_bytes(fig, export_format: str):
    buffer = BytesIO()
    if export_format == "PNG (300 dpi)":
        fig.savefig(buffer, format="png", dpi=300, transparent=False)
        ext, mime = "png", "image/png"
    elif export_format == "PNG (600 dpi)":
        fig.savefig(buffer, format="png", dpi=600, transparent=False)
        ext, mime = "png", "image/png"
    elif export_format == "PNG (1200 dpi)":
        fig.savefig(buffer, format="png", dpi=1200, transparent=False)
        ext, mime = "png", "image/png"
    elif export_format == "PDF (vector)":
        fig.savefig(buffer, format="pdf", dpi=600, transparent=False)
        ext, mime = "pdf", "application/pdf"
    elif export_format == "SVG (vector)":
        fig.savefig(buffer, format="svg", dpi=600, transparent=False)
        ext, mime = "svg", "image/svg+xml"
    else:
        fig.savefig(buffer, format="png", dpi=300, transparent=False)
        ext, mime = "png", "image/png"
    buffer.seek(0)
    return buffer.getvalue(), ext, mime


def apply_plot_font_preferences(font_family_choice: str):
    # Use TrueType/Type 42 embedding for publication-quality vector output.
    # This avoids Matplotlib's legacy Type 3 PDF/PS fonts while keeping text
    # editable/searchable in vector graphics.
    matplotlib.rcParams["pdf.fonttype"] = 42
    matplotlib.rcParams["ps.fonttype"] = 42
    matplotlib.rcParams["svg.fonttype"] = "none"

    if font_family_choice == "Arial":
        matplotlib.rcParams["font.family"] = "sans-serif"
        matplotlib.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"]
    elif font_family_choice == "Helvetica":
        matplotlib.rcParams["font.family"] = "sans-serif"
        matplotlib.rcParams["font.sans-serif"] = ["Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"]
    elif font_family_choice == "Times New Roman":
        matplotlib.rcParams["font.family"] = "serif"
        matplotlib.rcParams["font.serif"] = ["Times New Roman", "Times", "DejaVu Serif"]
    else:
        matplotlib.rcParams["font.family"] = "sans-serif"
        matplotlib.rcParams["font.sans-serif"] = ["DejaVu Sans", "Liberation Sans", "Arial", "Helvetica"]


DEFAULT_STYLE_SCALE = 1.0
ACS_STYLE_SCALE = 0.375  # 6.40×4.80 in -> 2.40×1.80 in

# Manuscript master is the startup/default style. Preserve the original ACS scale.
LEGACY_STYLE = {
    "fig_width": 6.40,
    "fig_height": 4.80,
    "axis_fontsize": 14.6666666667,
    "legend_fontsize": 14.6666666667,
    "title_fontsize": 16.0,
    "sci_multiplier_fontsize": 9.3333333333,
    "line_thickness": 1.8666666667,
    "border_thickness": 1.4666666667,
    "marker_size": 6.6666666667,
    "marker_edge_width": 1.0,
    "major_tick_length": 5.3333333333,
    "major_tick_width": 1.3333333333,
    "minor_tick_length": 2.0,
    "minor_tick_width": 0.6,
}

DEFAULT_STYLE = {
    "fig_width": 6.7,
    "fig_height": 5.5,
    "axis_fontsize": 18.0,
    "legend_fontsize": 16.0,
    "title_fontsize": 18.0,
    "sci_multiplier_fontsize": 11.0,
    "line_thickness": 2.3,
    "border_thickness": 1.8,
    "marker_size": 8.0,
    "marker_edge_width": 1.2,
    "major_tick_length": 7.0,
    "major_tick_width": 1.8,
    "minor_tick_length": 3.5,
    "minor_tick_width": 1.2,
}


def _scaled_style(scale: float, base=None) -> dict:
    return {key: float(value) * float(scale) for key, value in (DEFAULT_STYLE if base is None else base).items()}


def manuscript_publication_defaults():
    defaults = {"pub_direction": "out", "pub_borders": True, "pub_grid": False,
                "pub_top": False, "pub_right": False, "pub_hide_title": True,
                "pub_hide_legend": False, "pub_tick_font": 0.0,
                "pub_hide_x_ticks": False, "pub_hide_y_ticks": False,
                "custom_text_fontsize": 16}
    for axis_key in ("x", "y", "y2"):
        defaults.update({f"pub_{axis_key}_major": 0.0, f"pub_{axis_key}_minor": 0.0,
                         f"pub_{axis_key}_minor_on": True, f"pub_{axis_key}_labels": True})
    return defaults


def apply_default_plot_style():
    st.session_state.update(manuscript_publication_defaults())
    style = _scaled_style(DEFAULT_STYLE_SCALE)
    st.session_state["misc_x_scale"] = "linear"
    st.session_state["misc_x_format"] = "number"
    st.session_state["misc_x_minor_tick_length"] = style["minor_tick_length"]
    st.session_state["misc_x_minor_tick_width"] = style["minor_tick_width"]
    st.session_state["misc_border_thickness"] = style["border_thickness"]
    st.session_state["misc_y_scale"] = "linear"
    st.session_state["misc_y_format"] = "number"
    st.session_state["misc_y_minor_tick_length"] = style["minor_tick_length"]
    st.session_state["misc_y_minor_tick_width"] = style["minor_tick_width"]
    st.session_state["misc_line_thickness"] = style["line_thickness"]
    st.session_state["misc_y2_scale"] = "linear"
    st.session_state["misc_y2_format"] = "number"
    st.session_state["misc_axis_fontsize"] = style["axis_fontsize"]
    st.session_state["misc_title_fontsize"] = style["title_fontsize"]
    st.session_state["misc_fig_width"] = style["fig_width"]
    st.session_state["misc_fig_height"] = style["fig_height"]
    st.session_state["misc_legend_fontsize"] = style["legend_fontsize"]
    st.session_state["misc_legend_position"] = "upper right"
    st.session_state["misc_export_format"] = "PDF (vector)"
    st.session_state["misc_font_family"] = "Arial"
    st.session_state["misc_sci_multiplier_fontsize"] = style["sci_multiplier_fontsize"]
    st.session_state["misc_marker_size"] = style["marker_size"]
    st.session_state["misc_marker_edge_width"] = style["marker_edge_width"]
    st.session_state["misc_major_tick_length"] = style["major_tick_length"]
    st.session_state["misc_major_tick_width"] = style["major_tick_width"]


def apply_narrow_manuscript_style():
    apply_default_plot_style()
    st.session_state["misc_fig_width"] = 3.5


def apply_acs_multipanel_preset():
    style = _scaled_style(ACS_STYLE_SCALE, LEGACY_STYLE)
    st.session_state["misc_x_scale"] = "linear"
    st.session_state["misc_x_format"] = "number"
    st.session_state["misc_x_minor_tick_length"] = style["minor_tick_length"]
    st.session_state["misc_x_minor_tick_width"] = style["minor_tick_width"]
    st.session_state["misc_border_thickness"] = style["border_thickness"]
    st.session_state["misc_y_scale"] = "linear"
    st.session_state["misc_y_format"] = "number"
    st.session_state["misc_y_minor_tick_length"] = style["minor_tick_length"]
    st.session_state["misc_y_minor_tick_width"] = style["minor_tick_width"]
    st.session_state["misc_line_thickness"] = style["line_thickness"]
    st.session_state["misc_y2_scale"] = "linear"
    st.session_state["misc_y2_format"] = "number"
    st.session_state["misc_axis_fontsize"] = style["axis_fontsize"]
    st.session_state["misc_title_fontsize"] = style["title_fontsize"]
    st.session_state["misc_fig_width"] = style["fig_width"]
    st.session_state["misc_fig_height"] = style["fig_height"]
    st.session_state["misc_legend_fontsize"] = style["legend_fontsize"]
    st.session_state["misc_legend_position"] = "upper right"
    st.session_state["misc_export_format"] = "PDF (vector)"
    st.session_state["misc_font_family"] = "Arial"
    st.session_state["misc_sci_multiplier_fontsize"] = style["sci_multiplier_fontsize"]
    st.session_state["misc_marker_size"] = style["marker_size"]
    st.session_state["misc_marker_edge_width"] = style["marker_edge_width"]
    st.session_state["misc_major_tick_length"] = style["major_tick_length"]
    st.session_state["misc_major_tick_width"] = style["major_tick_width"]


def ensure_misc_defaults():
    # New sessions begin in the large/default style. Existing sessions keep any manual edits.
    style = _scaled_style(DEFAULT_STYLE_SCALE)
    defaults = {
        "misc_x_scale": "linear",
        "misc_x_format": "number",
        "misc_x_minor_tick_length": style["minor_tick_length"],
        "misc_x_minor_tick_width": style["minor_tick_width"],
        "misc_border_thickness": style["border_thickness"],
        "misc_y_scale": "linear",
        "misc_y_format": "number",
        "misc_y_minor_tick_length": style["minor_tick_length"],
        "misc_y_minor_tick_width": style["minor_tick_width"],
        "misc_line_thickness": style["line_thickness"],
        "misc_y2_scale": "linear",
        "misc_y2_format": "number",
        "misc_axis_fontsize": style["axis_fontsize"],
        "misc_title_fontsize": style["title_fontsize"],
        "misc_fig_width": style["fig_width"],
        "misc_fig_height": style["fig_height"],
        "misc_legend_fontsize": style["legend_fontsize"],
        "misc_legend_position": "upper right",
        "misc_export_format": "PDF (vector)",
        "misc_font_family": "Arial",
        "misc_sci_multiplier_fontsize": style["sci_multiplier_fontsize"],
        "misc_marker_size": style["marker_size"],
        "misc_marker_edge_width": style["marker_edge_width"],
        "misc_major_tick_length": style["major_tick_length"],
        "misc_major_tick_width": style["major_tick_width"],
    }
    defaults.update(manuscript_publication_defaults())
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


# =============================================================================
# TAS presets (v1.0.40) — isolated from the legacy plotting pipeline
# =============================================================================

TAS_PRESETS = {"TAS Heatmap", "TAS Kinetics", "Polarization-Resolved TAS"}
TAS_COLORS = ["#8965AC", "#DE6963", "#3569A8", "#808080"]
TAS_HEAT_COLORS = ["#60417F", "#AC90C6", "#FFFFFF", "#F1B4B0", "#DE6963"]
# Diverging manuscript palettes; zero is the neutral/mauve midpoint when
# the color limits span zero (TwoSlopeNorm).
TAS_HEAT_PALETTES = {
    "Manuscript purple–white–red": TAS_HEAT_COLORS,
    "Manuscript light mauve": ["#503169", "#D3C0CE", "#C65353"],
    "Manuscript muted mauve": ["#503169", "#BEA1B8", "#C65353"],
    "Manuscript dark dusty rose": ["#503169", "#B47F99", "#C65353"],
}

TAS_MODELS = ["None", "Monoexponential decay", "Biexponential decay",
              "Triexponential decay", "Rise to plateau", "Rise–decay"]
TAS_KINETIC_MODELS = TAS_MODELS + ["Prompt + rise–decay"]


@st.cache_data(show_spinner=False)
def tas_read_matrix(file_bytes: bytes):
    """Instrument matrix: row 1 = delays (ps), col 1 = wavelength (nm).

    Read only the numeric matrix, never the appended instrument metadata.
    All non-finite data remain missing; no zero-filling or interpolation.
    """
    import csv
    import io
    decoded = file_bytes.decode("utf-8-sig", errors="replace")
    rows = csv.reader(io.StringIO(decoded))
    try:
        header = next(rows)
        time = np.asarray([float(v.strip()) for v in header[1:]], dtype=float)
    except (StopIteration, ValueError) as exc:
        raise ValueError("Expected numeric delay values across the first CSV row.") from exc
    if len(time) < 2 or not np.all(np.isfinite(time)) or len(np.unique(time)) != len(time):
        raise ValueError("Delay header must contain at least two unique, finite delays.")
    wl, vals = [], []
    for row in rows:
        if not row or not row[0].strip():
            continue
        try:
            w = float(row[0])
        except ValueError:
            if wl:
                break  # instrument metadata begins
            continue
        if not np.isfinite(w):
            raise ValueError("Nonfinite wavelength in numeric matrix.")
        if len(row) != len(time) + 1:
            raise ValueError(f"Wavelength {w:g} nm: expected {len(time)} data values, found {len(row)-1}.")
        try:
            values = [float(v.strip()) if v.strip() else np.nan for v in row[1:]]
        except ValueError as exc:
            raise ValueError(f"Invalid numeric value at {w:g} nm.") from exc
        wl.append(w)
        vals.append(values)
    if len(wl) < 2:
        raise ValueError("No valid wavelength–delay matrix found.")
    wl = np.asarray(wl)
    z = np.asarray(vals, dtype=float)
    z[~np.isfinite(z)] = np.nan
    if len(np.unique(wl)) != len(wl):
        raise ValueError("Duplicate wavelength channels found; please resolve before analysis.")
    wi, ti = np.argsort(wl), np.argsort(time)
    wl, time, z = wl[wi], time[ti], z[np.ix_(wi, ti)]
    valid = np.flatnonzero(np.isfinite(z).any(axis=1))
    if len(valid) < 2:
        raise ValueError("No usable wavelength channels with finite TAS data.")
    # Trim only empty outer wavelength channels; retain internal missing channels.
    sl = slice(valid[0], valid[-1]+1)
    return wl[sl], time, z[sl]


def tas_baseline_matrix(time, z, cutoff=0.0):
    """Remove the mean of finite t < cutoff measurements for each wavelength."""
    pre = time < cutoff
    if not pre.any():
        raise ValueError("No delays before the baseline cutoff.")
    block = z[:, pre]
    count = np.isfinite(block).sum(axis=1)
    base = np.divide(np.nansum(block, axis=1), count,
                     out=np.full(len(z), np.nan), where=count > 0)
    return z - base[:, None]


def tas_extract(wl, time, z, target, halfwidth=0.0):
    """Nearest detector channel, or finite-channel mean in ±halfwidth nm."""
    if target < wl[0] or target > wl[-1]:
        raise ValueError(f"{target:g} nm is outside the measured wavelength range.")
    # Nearest physically measured channel; don't choose an all-NaN channel.
    if halfwidth == 0:
        sel = np.zeros(len(wl), dtype=bool)
        i = int(np.argmin(np.abs(wl-target)))
        sel[i] = True
    else:
        sel = np.abs(wl-target) <= halfwidth
    if not sel.any():
        raise ValueError(f"No detector channels within {target:g} ± {halfwidth:g} nm.")
    block = z[sel]
    valid_rows = np.isfinite(block).any(axis=1)
    if not valid_rows.any():
        raise ValueError(f"No usable data at {target:g} nm in the selected wavelength window.")
    measured = wl[sel][valid_rows]
    count = np.isfinite(block).sum(axis=0)
    value = np.divide(np.nansum(block, axis=0), count,
                      out=np.full(len(time), np.nan), where=count > 0)
    return value, measured


def tas_normalize(time, y, mode, ref_start, ref_end=None):
    """Return normalized values and the actual signed normalization factor/time."""
    if mode == "Peak in selected window":
        mask = (time >= ref_start) & (time <= ref_end) & np.isfinite(y)
        if not mask.any():
            raise ValueError("No valid points in the normalization window.")
        inds = np.flatnonzero(mask)
        ix = inds[int(np.argmax(np.abs(y[inds])))]
    else:
        if not time[0] <= ref_start <= time[-1]:
            raise ValueError("Reference delay is outside the data range.")
        ix = int(np.argmin(np.abs(time-ref_start)))
        if not np.isfinite(y[ix]):
            raise ValueError("No finite value at the nearest reference delay.")
    scale = float(y[ix])
    if not np.isfinite(scale) or abs(scale) <= np.finfo(float).tiny:
        raise ValueError("Cannot normalize by a zero/missing signal.")
    return y/scale, float(time[ix]), scale


def tas_align(tl, l, tr, r, mode):
    """Difference on exact common measured delays, or interpolate R onto L only
    within overlap, without bridging non-finite neighbors or extrapolating."""
    if mode == "Common measured delays":
        t, il, ir = np.intersect1d(tl, tr, return_indices=True)
        a, b = l[il], r[ir]
    else:
        t = tl[(tl >= tr[0]) & (tl <= tr[-1])]
        a = l[(tl >= tr[0]) & (tl <= tr[-1])]
        b = np.full(len(t), np.nan)
        for j, x in enumerate(t):
            k = np.searchsorted(tr, x)
            if k < len(tr) and tr[k] == x:
                b[j] = r[k]
            elif 0 < k < len(tr) and np.isfinite(r[k-1:k+1]).all():
                b[j] = np.interp(x, tr[k-1:k+1], r[k-1:k+1])
    if np.sum(np.isfinite(a) & np.isfinite(b)) < 2:
        raise ValueError("Insufficient common finite delays. Check the time grids or select overlap interpolation.")
    return t, a, b


def tas_interpolate_finite(time, signal, target):
    """Piecewise-linear interpolation at bounded times, without extrapolation or
    bridging NaN detector values. Exact measured finite samples are preserved."""
    t=np.asarray(time,dtype=float)
    y=np.asarray(signal,dtype=float)
    q=np.asarray(target,dtype=float)
    if t.ndim!=1 or y.shape!=t.shape or len(t)<2 or np.any(np.diff(t)<=0):
        raise ValueError("Delay grid must be sorted, unique, and match the signal.")
    out=np.full(q.shape,np.nan,dtype=float)
    for i,x in enumerate(q):
        k=int(np.searchsorted(t,x))
        if k<len(t) and t[k]==x:
            out[i]=y[k]
        elif 0<k<len(t) and np.isfinite(y[k-1:k+1]).all():
            out[i]=y[k-1]+(y[k]-y[k-1])*(x-t[k-1])/(t[k]-t[k-1])
    return out


def tas_measured_window(tl, l, tr, r, start, end, checkpoints=()):
    """Model-independent kinetic persistence of both measured signals.

    Interpolate only within adjacent acquired samples, on the union of the two
    measured delay grids plus exact endpoints. No smoothing, extrapolation or
    fit-function extension. Normalize each trace by its own signed signal at
    exactly the shared reference time. Refuse incomplete windows rather than
    silently fill missing signal values or give incomparable integrals.
    """
    tl,tr=np.asarray(tl,dtype=float),np.asarray(tr,dtype=float)
    l,r=np.asarray(l,dtype=float),np.asarray(r,dtype=float)
    if not np.isfinite([start,end]).all() or start>=end:
        raise ValueError("Measured-window start must be less than end.")
    if start<max(tl[0],tr[0]) or end>min(tl[-1],tr[-1]):
        raise ValueError("Select reference and end delays within both measured grids; extrapolation is not permitted.")
    grid=np.unique(np.r_[start,tl[(tl>start)&(tl<end)],tr[(tr>start)&(tr<end)],end])
    if len(grid)<3:
        raise ValueError("Choose a broader window containing at least three combined delay coordinates.")
    left=tas_interpolate_finite(tl,l,grid)
    right=tas_interpolate_finite(tr,r,grid)
    if not (np.isfinite(left).all() and np.isfinite(right).all()):
        raise ValueError("At least one trace has missing data inside this window or lacks finite endpoint neighbors. Narrow the window or average nearby wavelength channels; missing data are not bridged.")
    for name,arr in (("LCP",left),("RCP",right)):
        peak=float(np.max(np.abs(arr)))
        if not peak or abs(arr[0])<=max(np.finfo(float).tiny,peak*1e-8):
            raise ValueError(f"{name}: reference signal is zero or too close to zero to normalize.")
    nl=left/left[0]; nr=right/right[0]
    notes=[]
    if not np.any(tl==start) or not np.any(tr==start):
        notes.append("Reference value is interpolated between adjacent measured delays where necessary.")
    if not np.any(tl==end) or not np.any(tr==end):
        notes.append("End value is interpolated between adjacent measured delays where necessary.")
    if abs(left[0])<.1*np.max(np.abs(left)) or abs(right[0])<.1*np.max(np.abs(right)):
        notes.append("At least one reference signal is small relative to its subsequent signal. Choose a post-rise reference on the bleach plateau.")
    if left[0]*right[0]<0:
        notes.append("Reference signals have opposite signs; verify that the same spectral feature is being compared.")
    if np.any(nl<0) or np.any(nr<0):
        notes.append("A normalized signal changes sign within the selected window. Signed integration is retained, so positive/negative contributions may cancel; interpret cautiously.")
    if np.max(nl)>1.15 or np.max(nr)>1.15:
        notes.append("Signal increases substantially after the reference; the window may include continued rise, not only decay.")
    # Linear interpolation between measured points implies the trapezoidal rule.
    # Integrate each trace over the identical time interval, not sample index.
    dt=np.diff(grid)
    area_l=float(np.sum(dt*(nl[:-1]+nl[1:])/2))
    area_r=float(np.sum(dt*(nr[:-1]+nr[1:])/2))
    duration=float(end-start)
    requested=np.asarray(list(checkpoints),dtype=float)
    usable=requested[np.isfinite(requested)&(requested>=start)&(requested<=end)]
    if len(usable)!=len(requested): notes.append("Requested checkpoints outside the selected window were omitted.")
    pts=np.unique(np.r_[start,usable,end])
    lp=tas_interpolate_finite(tl,l,pts)/left[0]
    rp=tas_interpolate_finite(tr,r,pts)/right[0]
    details=pd.DataFrame({"Delay (ps)":pts,"LCP remaining (%)":100*lp,"RCP remaining (%)":100*rp,
                          "RCP − LCP (percentage points)":100*(rp-lp)})
    summary=pd.DataFrame([
        {"Metric":"Integrated normalized bleach","Unit":"ps","LCP":area_l,"RCP":area_r,
         "RCP − LCP":area_r-area_l,"RCP vs LCP (%)":100*(area_r-area_l)/area_l if area_l>1e-12 else np.nan},
        {"Metric":"Mean remaining bleach","Unit":"%","LCP":100*area_l/duration,"RCP":100*area_r/duration,
         "RCP − LCP":100*(area_r-area_l)/duration,"RCP vs LCP (%)":100*(area_r-area_l)/area_l if area_l>1e-12 else np.nan},
        {"Metric":"Remaining bleach at end","Unit":"%","LCP":100*nl[-1],"RCP":100*nr[-1],
         "RCP − LCP":100*(nr[-1]-nl[-1]),"RCP vs LCP (%)":100*(nr[-1]-nl[-1])/nl[-1] if nl[-1]>1e-8 else np.nan},
    ])
    for table in (summary,details):
        table["Reference delay (ps)"]=float(start)
        table["Window end (ps)"]=float(end)
    curve=pd.DataFrame({"Delay (ps)":grid,"LCP processed signal":left,"RCP processed signal":right,
                        "LCP normalized bleach":nl,"RCP normalized bleach":nr,
                        "RCP − LCP normalized bleach":nr-nl,
                        "Delay measured in LCP":np.isin(grid,tl),"Delay measured in RCP":np.isin(grid,tr)})
    return summary,details,curve,notes


def render_tas_measured_window(traces,key,tlo,thi,unit,baseline,cutoff,invert,halfwidth,meta):
    """Independent of chosen display normalization, smoothing, or fit model."""
    with st.expander("Model-independent measured-window comparison",expanded=True):
        enabled=st.checkbox("Calculate measured-window bleach persistence",value=True,key=key+"_window_on")
        if not enabled: return
        st.caption("Uses the original extracted unsmoothed LCP/RCP signals (after selected wavelength averaging and optional baseline/sign processing). Each is divided by its own signed value at the same reference delay; no fitted lifetime or extrapolation is used.")
        default_start=float(np.clip(10.,tlo,thi))
        if default_start>=thi: default_start=float(tlo+.25*(thi-tlo))
        c1,c2=st.columns(2)
        start=c1.number_input("Window reference delay (ps)",min_value=float(tlo),max_value=float(thi),
                              value=default_start,key=key+"_window_start")
        end=c2.number_input("Window end delay (ps)",min_value=float(tlo),max_value=float(thi),
                            value=float(thi),key=key+"_window_end")
        cp=st.text_input("Comparison delays (ps; comma separated)",value="100, 200, 300, 400, 495",
                         key=key+"_window_checkpoints")
        try:
            checkpoints=[float(x.strip()) for x in cp.replace(";",",").split(",") if x.strip()]
            a,b=traces
            summary,details,curve,notes=tas_measured_window(a["t"],a["raw"],b["t"],b["raw"],
                                                            start,end,checkpoints)
        except (ValueError,TypeError,IndexError) as exc:
            st.warning("Measured-window comparison unavailable: "+str(exc))
            return
        if start<=0:
            st.warning("The reference is at or before time zero. For decay persistence, choose a reference after the rising edge.")
        if not baseline:
            st.caption("Pre-pump baseline correction is off. A nonzero baseline can bias normalized area; check it before using the values quantitatively.")
        for note in notes: st.warning(note)
        st.caption(f"Identical physical interval: {start:g}–{end:g} ps. Integration uses the trapezoidal rule on the union of the measured grids and endpoints; interpolation is linear between adjacent finite samples only. No extrapolation.")
        st.dataframe(summary[["Metric","Unit","LCP","RCP","RCP − LCP","RCP vs LCP (%)"]],hide_index=True,use_container_width=True)
        al,ar=summary.iloc[0][["LCP","RCP"]]
        if np.isfinite([al,ar]).all():
            direction="RCP" if ar>al else "LCP" if al>ar else "Neither"
            st.caption(f"{direction} has the larger measured-window integral." if direction!="Neither" else "Both measured-window integrals are equal.")
        st.dataframe(details[["Delay (ps)","LCP remaining (%)","RCP remaining (%)","RCP − LCP (percentage points)"]],
                     hide_index=True,use_container_width=True)
        # Appended verification plot makes the exact independent normalization clear.
        if st.checkbox("Show normalized window curves (preview)",value=False,key=key+"_window_preview"):
            st.line_chart(curve.set_index("Delay (ps)")[["LCP normalized bleach","RCP normalized bleach"]])
        st.caption("The integral has units of ps, but is a finite-window persistence metric, not a fitted lifetime, spin-relaxation time, or significance test. Positive RCP − LCP indicates greater RCP persistence.")
        # Keep analysis settings in exported tables, so metrics are reproducible.
        provenance={"Signal unit":unit,"Baseline corrected":baseline,"Baseline cutoff (ps)":cutoff if baseline else np.nan,
                    "Inverted sign":invert,"Wavelength averaging halfwidth (nm)":halfwidth,
                    "Target wavelength (nm)":meta[0]["Requested (nm)"],"LCP source":meta[0]["Source file"],
                    "RCP source":meta[1]["Source file"],"LCP actual wavelength min (nm)":meta[0]["Actual min (nm)"],
                    "LCP actual wavelength max (nm)":meta[0]["Actual max (nm)"],
                    "RCP actual wavelength min (nm)":meta[1]["Actual min (nm)"],
                    "RCP actual wavelength max (nm)":meta[1]["Actual max (nm)"],
                    "Reference delay (ps)":start,"Window end (ps)":end,
                    "LCP reference signal":curve.iloc[0]["LCP processed signal"],
                    "RCP reference signal":curve.iloc[0]["RCP processed signal"],
                    "Integration method":"Trapezoid, union grid, linear adjacent finite interpolation",
                    "Warnings":" | ".join(notes)}
        for table in (summary,details,curve):
            for name,value in provenance.items(): table[name]=value
        a,b,c=st.columns(3)
        a.download_button("Download window summary (CSV)",summary.to_csv(index=False).encode(),
                          file_name="TAS_measured_window_summary.csv",mime="text/csv",key=key+"_window_summary_download")
        b.download_button("Download delay comparison (CSV)",details.to_csv(index=False).encode(),
                          file_name="TAS_measured_window_checkpoints.csv",mime="text/csv",key=key+"_window_points_download")
        c.download_button("Download normalized window curves (CSV)",curve.to_csv(index=False).encode(),
                          file_name="TAS_measured_window_curves.csv",mime="text/csv",key=key+"_window_curve_download")


def tas_smooth_display(time, y, window=5, coordinate="Signed logarithmic delay", start=0.0):
    """Local quadratic least-squares smoothing at measured coordinates.
    No interpolation, resampling, gap filling, or smoothing across time zero.
    Use on display data only; all fitting consumes the unsmoothed trace.
    """
    t=np.asarray(time,dtype=float)
    y=np.asarray(y,dtype=float)
    out=y.copy()
    window=max(5,int(window))
    if window%2==0: window+=1
    x=np.arcsinh(t/1.0) if coordinate=="Signed logarithmic delay" else t
    good=np.isfinite(y)&np.isfinite(t)&(t>=start)
    # A missing point or the pump time separates independent segments.
    inds=np.flatnonzero(good)
    if len(inds)==0: return out
    boundaries=np.flatnonzero((np.diff(inds)>1)|((t[inds[:-1]]<0)&(t[inds[1:]]>=0)))+1
    for part in np.split(inds,boundaries):
        if len(part)<4: continue
        width=min(window,len(part))
        if width%2==0: width-=1
        if width<5: continue
        for j,i in enumerate(part):
            left=int(np.clip(j-width//2,0,len(part)-width))
            use=part[left:left+width]
            dx=x[use]-x[i]
            radius=max(np.max(np.abs(dx)),np.finfo(float).eps)
            q=dx/radius
            design=np.column_stack([np.ones(len(q)),q,q*q])
            # Gentle local fit; use actual delay coordinates rather than pixel indices.
            try:
                beta,_,rank,_=np.linalg.lstsq(design,y[use],rcond=None)
                if rank==3 and np.isfinite(beta[0]): out[i]=beta[0]
            except np.linalg.LinAlgError:
                pass
    return out


def tas_estimate_decay_start(time,y,lo,hi):
    """Heuristic peak/plateau estimate using the early-time absolute signal.
    Only this detector uses light local smoothing; fits remain unsmoothed.
    A peak at the search endpoint is flagged (rise may not have finished).
    """
    time=np.asarray(time,dtype=float); y=np.asarray(y,dtype=float)
    good=np.isfinite(y)&np.isfinite(time)&(time>=lo)&(time<=hi)
    ids=np.flatnonzero(good)
    if len(ids)<3:
        raise ValueError("Peak search requires at least three measured finite points. Expand the window or select Manual start.")
    baseline=float(np.median(y[(time<0)&np.isfinite(y)])) if np.any((time<0)&np.isfinite(y)) else 0.
    # Use a very mild three-channel median only for ranking candidate peak times.
    mag=np.abs(y[ids]-baseline)
    robust=mag.copy()
    if len(mag)>=5:
        robust[1:-1]=np.median(np.stack([mag[:-2],mag[1:-1],mag[2:]]),axis=0)
        # Do not let an isolated boundary outlier pick the plateau.
        robust[0]=np.median(mag[:3]); robust[-1]=np.median(mag[-3:])
    # Choose the earliest point on a near-maximum plateau, then choose the
    # true local maximum across it. This reduces late noisy-plateau selections.
    top=float(np.nanmax(robust))
    if top<=np.finfo(float).tiny:
        raise ValueError("No nonzero signal in the peak-search interval.")
    eligible=np.flatnonzero(robust>=.97*top)
    k=int(eligible[0])
    end=k
    while end+1<len(robust) and robust[end+1]>=.97*top: end+=1
    # Choose the first measured near-peak delay, not the last noisy plateau point.
    # The user may set a later manual fit start for a slowly developing plateau.
    # If the robust estimate was broadened across an adjacent narrow peak, prefer
    # the nearby measured maximum within ±1 sample.
    local=np.arange(max(0,k-1),min(len(mag),k+2))
    j=int(local[np.argmax(mag[local])])
    notes=""
    if j==len(ids)-1 or end==len(ids)-1 and k>=len(ids)-2:
        notes="Peak lies at the end of the search window; rise may not have finished. Extend the window or choose a manual start."
    if j==0:
        notes="Peak lies at the start of the search window. Check that the selected delay is after the rise."
    return float(time[ids[j]]),notes


def tas_fit_trace(time, y, model, lo, hi, fit_offset=False, mixed_amplitudes=False):
    """Unweighted least-squares fit on measured finite points in the window.
    Timescale parameters are strictly positive. Fits never replace the data.
    """
    import warnings
    from scipy.optimize import OptimizeWarning
    ix = (time >= lo) & (time <= hi) & np.isfinite(y)
    t, v = time[ix], y[ix]
    if len(t) < 5 or t[-1] <= t[0]:
        raise ValueError("Too few finite data points in the selected fit interval.")
    x = t-t[0]
    span = float(x[-1])
    # Scale internally for numerical stability for OD, mOD, or normalized units.
    scale = max(float(np.max(np.abs(v))), 1e-15)
    v_scaled = v/scale
    dt = np.min(np.diff(t))
    tau_min = max(dt*1e-3, 1e-8)
    tau_max = max(span*1000, tau_min*10)
    tail = float(np.median(v_scaled[-max(2, len(v_scaled)//8):]))
    c0 = tail if fit_offset else 0.0
    c_lo, c_hi = -np.inf, np.inf
    early=float(np.median(v_scaled[:min(3,len(v_scaled))]))
    sign = float(np.sign(early-c0)) or float(np.sign(v_scaled[0]-c0)) or 1.0
    is_decay = model in ("Monoexponential decay", "Biexponential decay", "Triexponential decay")
    n = {"Monoexponential decay":1, "Biexponential decay":2,
         "Triexponential decay":3}.get(model, 0)
    if not is_decay and model not in ("Rise to plateau", "Rise–decay", "Prompt + rise–decay"):
        raise ValueError("Unknown TAS fitting model.")
    if is_decay:
        def fn(x, *p):
            return sum(p[2*i]*np.exp(-x/p[2*i+1]) for i in range(n)) + (p[-1] if fit_offset else 0)
        estimate = max(abs(early-c0), 0.01)
        upper_amp, lower_amp = (np.inf, -np.inf) if mixed_amplitudes else ((np.inf, 0.) if sign > 0 else (0., -np.inf))
        p0, lower, upper = [], [], []
        for tau in np.geomspace(max(span/100, tau_min*2), max(span/2,tau_min*3), n):
            p0 += [sign*estimate/n, float(tau)]
            lower += [lower_amp,tau_min]
            upper += [upper_amp,tau_max]
        if fit_offset:
            p0 += [c0]; lower += [c_lo]; upper += [c_hi]
        labels = [item for i in range(n) for item in (f"A{i+1}", f"τ{i+1} (ps)")]
    elif model == "Rise to plateau":
        def fn(x, *p):
            return p[0]*(1-np.exp(-x/p[1]))+(p[2] if fit_offset else 0)
        p0 = [float(v_scaled[-1]-v_scaled[0]), max(span/4,tau_min*2)]
        lower, upper = [-np.inf,tau_min], [np.inf,tau_max]
        if fit_offset:
            p0 += [float(v_scaled[0])]; lower += [c_lo]; upper += [c_hi]
        labels = ["A","τ rise (ps)"]
    elif model == "Prompt + rise–decay":
        # Phenomenological direct population and delayed buildup, both subject
        # to one decay envelope. Not an IRF-convolved or mechanistic transfer fit.
        def fn(x, *p):
            return (p[0]+p[1]*(-np.expm1(-x/p[2])))*np.exp(-x/p[3])+(p[4] if fit_offset else 0)
        # Use the sign of the largest excursion, not a noisy point near zero.
        peak=float(v_scaled[np.argmax(np.abs(v_scaled))])
        polarity=float(np.sign(peak)) or 1.
        amp=max(abs(peak-c0),.05*abs(peak),.01)
        prompt=max(polarity*(float(v_scaled[0])-c0),.001*amp)
        delayed=max(amp-prompt,.05*amp)
        # A free offset is optional, but is often poorly identified with a
        # slow decay that does not recover within the experimental window.
        amp_lo,amp_hi=(0.,np.inf) if polarity>0 else (-np.inf,0.)
        p0=[polarity*prompt,polarity*delayed,max(span/100,tau_min*2),max(span/2,tau_min*3)]
        lower=[amp_lo,amp_lo,tau_min,tau_min]; upper=[amp_hi,amp_hi,tau_max,tau_max]
        if fit_offset:
            p0 += [c0]; lower += [c_lo]; upper += [c_hi]
        labels=["A prompt","A delayed","τ rise (ps)","τ decay (ps)"]
    else:
        def fn(x, *p):
            return p[0]*(1-np.exp(-x/p[1]))*np.exp(-x/p[2])+(p[3] if fit_offset else 0)
        p0 = [float(v_scaled[np.argmax(np.abs(v_scaled-v_scaled[0]))]-v_scaled[0]),
              max(span/30,tau_min*2),max(span/2,tau_min*3)]
        lower, upper = [-np.inf,tau_min,tau_min], [np.inf,tau_max,tau_max]
        if fit_offset:
            p0 += [float(v_scaled[0])]; lower += [c_lo]; upper += [c_hi]
        labels = ["A","τ rise (ps)","τ decay (ps)"]
    if fit_offset:
        labels += ["C"]
    if len(t) <= len(p0)+1:
        raise ValueError("Fit interval has too few points for the selected model.")
    notes = []
    seeds=[np.asarray(p0,dtype=float)]
    if is_decay:
        # Vary the initial lifetime scales and amplitude proportions; choose
        # the lowest-residual converged fit, not the largest R² from another model.
        for lo_frac,hi_frac,proportions in [
            (.005,.20,np.ones(n)),(.05,1.,np.ones(n)),
            (.015,2.,np.geomspace(2.,1.,n)),(.10,5.,np.geomspace(1.,2.,n))]:
            guess=seeds[0].copy()
            taus=np.geomspace(max(span*lo_frac,2*tau_min),
                              max(span*hi_frac,3*tau_min),n)
            if n==1: taus=np.array([max(span*hi_frac,2*tau_min)])
            guess[1:2*n:2]=np.clip(taus,tau_min*1.01,tau_max*.99)
            guess[:2*n:2]=sign*estimate*proportions/np.sum(proportions)
            if mixed_amplitudes and n>1: guess[2:2*n:4]*=-1
            seeds.append(guess)
    else:
        for mult in (.3,3.):
            guess=seeds[0].copy()
            for k,label in enumerate(labels):
                if "τ" in label: guess[k]=np.clip(guess[k]*mult,tau_min*1.01,tau_max*.99)
            seeds.append(guess)
        if model in ("Rise–decay","Prompt + rise–decay"):
            ir=labels.index("τ rise (ps)"); idec=labels.index("τ decay (ps)")
            for rf,df in ((.002,1.),(.015,3.),(.08,.6),(.20,5.)):
                guess=seeds[0].copy()
                guess[ir]=np.clip(span*rf,tau_min*1.01,tau_max*.99)
                guess[idec]=np.clip(span*df,tau_min*1.01,tau_max*.99)
                seeds.append(guess)
    best=None; failures=0
    for seed in seeds:
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always",OptimizeWarning)
                pars, covariance=curve_fit(fn,x,v_scaled,p0=seed,bounds=(lower,upper),maxfev=5000)
            score=float(np.sum((v_scaled-fn(x,*pars))**2))
            if np.isfinite(score) and (best is None or score<best[0]):
                best=(score,pars,covariance,bool(caught))
        except (ValueError,RuntimeError,FloatingPointError,OverflowError):
            failures+=1
    if best is None:
        raise ValueError("No fit converged from multiple initial estimates. Try a simpler model or adjust the fit window.")
    _,p,cov,cov_warning=best
    if cov_warning: notes.append("Fit covariance/optimization warning; parameters may be unreliable.")
    if failures: notes.append(f"{failures} of {len(seeds)} initial estimates did not converge.")
    se = np.sqrt(np.maximum(np.diag(cov),0))
    pred = fn(x,*p)*scale
    residual = v-pred
    denom = np.sum((v-np.mean(v))**2)
    r2 = 1-np.sum(residual**2)/denom if denom > 0 else np.nan
    # Sort decay components by lifetime; rescale only signal-valued parameters.
    if is_decay:
        order = np.argsort(p[1:2*n:2])
        idx = [j for i in order for j in (2*i,2*i+1)]
        if fit_offset: idx += [2*n]
        p_report, se_report = p[idx].copy(), se[idx].copy()
    else:
        p_report, se_report = p.copy(), se.copy()
    # AICc compares alternative models on exactly the same measured delays
    # and same signal units/processing; it does not prove a physical mechanism.
    rss=float(np.sum(residual**2))
    k=len(p)
    aicc=float(len(v)*np.log(max(rss/len(v),np.finfo(float).tiny))+2*k+2*k*(k+1)/(len(v)-k-1))
    result = {"Model": model, "Start (ps)":float(t[0]), "End (ps)":float(t[-1]),
              "N":len(t), "R²":float(r2), "RMSE":float(np.sqrt(np.mean(residual**2))),
              "AICc":aicc,"Offset mode":"Free C" if fit_offset else "Fixed C=0",
              "Fit attempts":len(seeds),"Converged attempts":len(seeds)-failures}
    statuses={}
    if is_decay:
        amps_abs=np.abs(p_report[:2*n:2])
        total_amp=float(np.sum(amps_abs))
    for i, label in enumerate(labels):
        factor = 1 if "τ" in label else scale
        result[label] = float(p_report[i]*factor)
        result[label+" SE"] = float(se_report[i]*factor) if np.isfinite(se_report[i]) else np.nan
        if "τ" in label:
            problems=[]
            if p_report[i]>span: problems.append("exceeds fit-window duration")
            if p_report[i]<dt: problems.append("shorter than minimum sampled interval")
            if not np.isfinite(se_report[i]) or se_report[i]>.5*p_report[i]:
                problems.append("large or unavailable fit uncertainty (SE > 50%)")
            if p_report[i]<=tau_min*1.01 or p_report[i]>=tau_max*.99:
                problems.append("near lifetime bound")
            if is_decay:
                component=i//2
                frac=amps_abs[component]/total_amp if total_amp>0 else 0.
                result[f"|A{component+1}| fraction"]=float(frac)
                if frac<.02: problems.append("negligible amplitude (<2%)")
                if n>1 and any(abs(np.log(p_report[i]/q))<np.log(1.25)
                               for k2,q in enumerate(p_report[1:2*n:2]) if k2!=component):
                    problems.append("not well separated from another lifetime")
            if model=="Prompt + rise–decay" and label=="τ rise (ps)":
                total=abs(p_report[0])+abs(p_report[1])
                if total==0 or abs(p_report[1])/total<.02:
                    problems.append("negligible delayed amplitude (<2%)")
            if cov_warning: problems.append("covariance warning")
            status="; ".join(problems) if problems else "OK"
            statuses[label]=status
            result[label+" status"]=status
            if problems: notes.append(f"{label}: {status}.")
    if not fit_offset: result["C"]=0.
    if is_decay and not mixed_amplitudes:
        amps = np.abs(p_report[:2*n:2])
        taus = p_report[1:2*n:2]
        if np.sum(amps)>0:
            # Both fitted averages omit the constant offset (non-decaying C).
            # Use absolute amplitudes only for constrained same-sign decay fits.
            weighted_label="τ amplitude-weighted (ps)"
            intensity_label="τ intensity-weighted (ps)"
            weighted_status=("OK" if all(q=="OK" for q in statuses.values())
                             else "depends on flagged component(s)")
            first=float(np.sum(amps*taus))
            result[weighted_label]=first/float(np.sum(amps))
            result[weighted_label+" status"]=weighted_status
            if first>0:
                result[intensity_label]=float(np.sum(amps*taus**2))/first
                result[intensity_label+" status"]=weighted_status
            for i, a in enumerate(amps):
                result[f"A{i+1} fraction"] = float(a/np.sum(amps))
    result["Fit status"]="OK" if all(q=="OK" for q in statuses.values()) else "Review flagged components"
    result["Notes"] = " ".join(dict.fromkeys(notes))
    # Subdivide each measured interval as well as using a linear mesh.
    # The irregular early-time sampling is preserved for a smooth log-scale fit line.
    dense = np.unique(np.r_[np.linspace(t[0],t[-1],max(400,len(t)*4)),
                            t, (t[:-1,None]+np.diff(t)[:,None]*np.linspace(0,1,12)).ravel()])
    # Suppress any floating-point rounding outside the measured fit interval.
    dense = dense[(dense>=t[0])&(dense<=t[-1])]
    return result,t,pred,residual,dense,fn(dense-t[0],*p)*scale


def tas_coupled_feed(x, td, tq):
    """One first-order donor feeding one first-order acceptor after t0.
    Dimensionless response to a unit integrated source. td is total donor
    depletion time (not necessarily 1/k_ET); stable limit for td == tq.
    """
    if abs(np.log(td/tq)) < 1e-6:
        return (x/td)*np.exp(-x/td)
    return tq/(tq-td)*(np.exp(-x/tq)-np.exp(-x/td))


def tas_fit_coupled(time, donor, acceptor, lo, hi, n, m):
    """Fit a shared post-formation donor/acceptor population model.

    D = sum A_i exp(-x/td_i)
    Q = Q0 exp(-x/tq) + sum B_i F(x,td_i,tq), over fastest m of n donor modes.
    Independent signal scales equal-weight both traces; same-sign amplitudes
    within each trace. B_i are signal-scale feeding coefficients, NOT transfer
    probabilities, pure transfer rates, or identifiable carrier populations.
    Time origin is the first common finite measured delay in the chosen window.
    """
    from scipy.optimize import least_squares
    time=np.asarray(time,dtype=float); donor=np.asarray(donor,dtype=float); acceptor=np.asarray(acceptor,dtype=float)
    if not (1<=m<=n<=3): raise ValueError("Select one to three donor components and at least one feeding component.")
    if time.shape!=donor.shape or time.shape!=acceptor.shape: raise ValueError("Coupled fits need both traces on the same measured delay grid.")
    ix=(time>=lo)&(time<=hi)&np.isfinite(time)&np.isfinite(donor)&np.isfinite(acceptor)
    t=time[ix]; v=np.column_stack([donor[ix],acceptor[ix]])
    k=2*n+m+2
    if len(t)<max(8,k+2) or np.any(np.diff(t)<=0):
        raise ValueError("Too few common finite measured delays for the coupled model; use a wider window or simpler model.")
    x=t-t[0]; span=float(x[-1]); dt=float(np.min(np.diff(t)))
    scale=np.max(np.abs(v),axis=0)
    if np.any(scale<=np.finfo(float).tiny):
        raise ValueError("Both donor and acceptor must contain nonzero signals.")
    sign=np.sign(v[np.argmax(np.abs(v),axis=0),np.arange(2)])
    y=v/(scale*sign)
    if np.any(np.min(y,axis=0)<-.10):
        raise ValueError("This bleach-population model requires predominantly same-sign traces; choose wavelengths/intervals without a substantial sign reversal.")
    taumin=max(dt*.001,1e-8); taumax=max(span*100,taumin*100)
    # Positive increments impose strictly ordered donor times, so selecting
    # only the fastest m feeding components remains meaningful across starts.
    def unpack(p):
        return p[:n],np.cumsum(np.exp(p[n:2*n])),p[2*n:2*n+m],p[-2],np.exp(p[-1])
    def predict(p,xx):
        A,td,B,Q0,tq=unpack(p)
        D=np.exp(-xx[:,None]/td)@A
        Q=Q0*np.exp(-xx/tq)+sum(Bi*tas_coupled_feed(xx,ti,tq) for Bi,ti in zip(B,td[:m]))
        return np.column_stack([D,Q])
    def residual(p):
        return (predict(p,x)-y).ravel()
    lower=np.r_[np.zeros(n),np.full(n,np.log(taumin)),np.zeros(m+1),np.log(taumin)]
    upper=np.r_[np.full(n,np.inf),np.full(n,np.log(taumax)),np.full(m+1,np.inf),np.log(taumax)]
    best=None; count=0
    for j in range(12):
        rng=np.random.default_rng(j)
        if n==1:
            td=np.array([max(span*.10,dt)*np.exp(rng.normal(0,.9))])
        else:
            # Cover sub-ps, intermediate, and long scales.
            td=np.geomspace(max(dt*2,span*.0007),max(span*.45,dt*4),n)*np.exp(rng.normal(0,.7,n))
            td=np.sort(td)
        steps=np.clip(np.diff(np.r_[0.,td]),taumin*1.01,taumax*.99)
        tq=np.clip(span*np.exp(rng.normal(.1,.5)),taumin*1.01,taumax*.99)
        A0=max(float(y[0,0]),.03)*np.ones(n)/n
        if j%3==1: A0=A0*np.geomspace(2.,.5,n)
        if j%3==2: A0=A0*np.geomspace(.5,2.,n)
        B0=max(float(np.max(y[:,1])-y[0,1]),.08)*np.ones(m)/m
        p0=np.r_[A0,np.log(steps),B0,max(float(y[0,1]),.001),np.log(tq)]
        try:
            opt=least_squares(residual,p0,bounds=(lower,upper),x_scale="jac",max_nfev=2500)
            if opt.success and np.isfinite(opt.cost):
                count+=1
                if best is None or opt.cost<best.cost: best=opt
        except (ValueError,RuntimeError,FloatingPointError): pass
    if best is None: raise ValueError("No converged coupled fit. Try a simpler model or adjust the post-peak window.")
    p=best.x; A,td,B,Q0,tq=unpack(p); fitted=predict(p,x); r=y-fitted
    rss=float(np.sum(r*r)); N=r.size
    # Local, approximate covariance in log-increment coordinates, propagated
    # to sorted physical times. Boundary and long-window warnings are explicit.
    rank=np.linalg.matrix_rank(best.jac)
    cov=None
    if rank==k:
        try:
            U,sv,Vt=np.linalg.svd(best.jac,full_matrices=False)
            if sv[-1]>sv[0]*1e-10:
                cov=(Vt.T/(sv**2))@Vt*(rss/(N-k))
        except np.linalg.LinAlgError: pass
    tdse=np.full(n,np.nan); tqse=np.nan
    if cov is not None:
        G=np.zeros((n,k))
        for i in range(n): G[i,n:n+i+1]=np.exp(p[n:n+i+1])
        tdse=np.sqrt(np.maximum(np.diag(G@cov@G.T),0))
        tqse=float(tq*np.sqrt(max(cov[-1,-1],0)))
    notes=[]
    if count<12: notes.append(f"{count}/12 initial estimates converged.")
    if cov is None: notes.append("Rank-deficient or ill-conditioned fit covariance; timescale uncertainties unavailable.")
    result={"Model":f"Coupled {n} donor / {m} feeding",
            "Start (ps)":float(t[0]),"End (ps)":float(t[-1]),"N common delays":len(t),
            "Donor components":n,"Feeding components (fastest)":m,
            "Joint AICc (equal trace scale)":float(N*np.log(max(rss/N,np.finfo(float).tiny))+2*k+2*k*(k+1)/(N-k-1)),
            "Donor relative RMSE":float(np.sqrt(np.mean(r[:,0]**2))),
            "Acceptor relative RMSE":float(np.sqrt(np.mean(r[:,1]**2))),
            "Fit attempts":12,"Converged attempts":count,
            "Donor fit scale":float(scale[0]),"Acceptor fit scale":float(scale[1]),
            "Initial QD signal (display units)":float(Q0*scale[1]*sign[1])}
    flagged=False
    def status(tau,se,more):
        reasons=list(more)
        if tau>span: reasons.append("exceeds measured fit-window duration")
        if tau<dt: reasons.append("shorter than minimum sampled interval")
        if tau>taumax*.98 or tau<taumin*1.02: reasons.append("near internal lifetime bound")
        if not np.isfinite(se) or se>.5*tau: reasons.append("large or unavailable fit uncertainty")
        return "; ".join(reasons) if reasons else "OK"
    for i,(a,ti,sig) in enumerate(zip(A,td,tdse)):
        tag=i+1; reasons=[]
        if a/max(np.sum(A),1e-15)<.02: reasons.append("negligible donor amplitude")
        if any(abs(np.log(ti/other))<np.log(1.25) for j,other in enumerate(td) if j!=i): reasons.append("poorly separated from another donor component")
        stt=status(ti,sig,reasons); flagged|=stt!="OK"
        result[f"Donor A{tag} (display units)"]=float(a*scale[0]*sign[0])
        result[f"Donor τ{tag} (ps)"]=float(ti)
        result[f"Donor τ{tag} SE (ps)"]=float(sig)
        result[f"Donor τ{tag} status"]=stt
        result[f"Donor effective k{tag} (ps⁻¹)"]=float(1/ti)
        result[f"QD feed B{tag} (display units)"]=float(B[i]*scale[1]*sign[1]) if i<m else 0.
        if i<m and B[i]<.02*max(Q0+np.sum(B),1e-15): notes.append(f"Feeding coefficient B{tag} is negligible; consider a simpler feeding model.")
        if i<m and a/max(np.sum(A),1e-15)<.02: notes.append(f"Feeding B{tag} is associated with a negligible donor amplitude; interpretation is unreliable.")
        if stt!="OK": notes.append(f"Donor τ{tag}: {stt}.")
    qstatus=status(tq,tqse,[])
    flagged|=qstatus!="OK"
    result.update({"QD τ decay (ps)":float(tq),"QD τ decay SE (ps)":tqse,"QD τ decay status":qstatus,
                   "QD effective loss k (ps⁻¹)":float(1/tq),"Fit status":"Review flagged components" if flagged else "OK"})
    if qstatus!="OK": notes.append("QD τ decay: "+qstatus+".")
    result["Notes"]=" ".join(dict.fromkeys(notes))
    for j,name in enumerate(("Donor","Acceptor")):
        denom=float(np.sum((y[:,j]-np.mean(y[:,j]))**2))
        result[name+" R²"]=float(1-np.sum(r[:,j]**2)/denom) if denom else np.nan
    dense=np.unique(np.r_[np.linspace(t[0],t[-1],max(400,len(t)*4)),t,
                             (t[:-1,None]+np.diff(t)[:,None]*np.linspace(0,1,12)).ravel()])
    dense=dense[(dense>=t[0])&(dense<=t[-1])]
    fit_display=fitted*(scale*sign)
    return result,t,fit_display,v-fit_display,dense,predict(p,dense-t[0])*(scale*sign)


def tas_fit_donor_linear_rise(time, donor, start, join, anchor, role="Donor"):
    """Empirical zero-baseline linear ramp attached to either fitted trace.
    Only measured pre-join samples determine the ramp slope. The coupled
    post-peak parameters are held fixed; this is not a physical rise/IRF fit.
    role governs parameter labels, not the model.
    """
    t=np.asarray(time,dtype=float); y=np.asarray(donor,dtype=float)
    if t.shape!=y.shape or not np.isfinite([start,join,anchor]).all() or start>=join or abs(anchor)<=np.finfo(float).tiny:
        raise ValueError("Rise requires a finite nonzero fitted trace anchor and a start before the coupled fit.")
    mask=np.isfinite(t)&np.isfinite(y)&(t>=start)&(t<join)
    tr=t[mask]; yr=y[mask]
    if len(tr)<2:
        raise ValueError("Select a rise fit window containing at least two finite pre-peak points.")
    a=abs(anchor); sign=np.sign(anchor); target=yr*sign/a
    delta=join-tr
    # Work in anchor-scaled units: ramp = max(0,1-slope*delta).
    # Minimize exactly over its piecewise-quadratic SSE in slope.
    # Constrain onset to the chosen pre-peak window, not before it.
    min_slope=1/(join-start)
    max_slope=max(min_slope*1.0001,1/np.min(delta)*1000)
    cuts=np.unique(np.r_[min_slope, (1/delta)[(1/delta)>min_slope], max_slope])
    cuts=cuts[(cuts>=min_slope)&(cuts<=max_slope)]
    candidates=list(cuts)
    for L,H in zip(cuts[:-1],cuts[1:]):
        active=(1-(L+H)/2*delta)>0
        if np.any(active):
            q=delta[active]; b=target[active]
            candidate=np.sum(q*(1-b))/np.sum(q*q)
            candidates.append(float(np.clip(candidate,L,H)))
    def error(slope): return float(np.sum((np.maximum(0.,1-slope*delta)-target)**2))
    slope=min(candidates,key=error); onset=join-1/slope
    pred=anchor*np.maximum(0.,1-slope*delta)
    n_active=int(np.count_nonzero((tr>onset)&(tr<join)))
    notes=[]
    if n_active<2: notes.append("Fewer than two measured points on the rising segment; treat this as a visual guide, not a resolved formation time.")
    if slope<=min_slope*1.0001: notes.append("Ramp onset reached the selected window boundary; try an earlier start.")
    if slope>=max_slope*.9999: notes.append("Rise too rapid to resolve with this delay grid.")
    # The zero-baseline portion enters the empirical fit, but only the ramp
    # itself is drawn (the measured pre-pump points remain visible).
    dense=np.linspace(onset,join,160)
    fit_dense=anchor*(dense-onset)/(join-onset)
    fit_dense[-1]=anchor
    result={f"{role} linear rise fit start (ps)":float(tr[0]),f"{role} ramp onset (ps)":float(onset),
            f"{role} ramp join (ps)":float(join),f"{role} ramp extent (ps)":float(join-onset),
            f"{role} ramp slope (display units/ps)":float(anchor*slope),
            f"{role} pre-join points":len(tr),f"{role} points on ramp":n_active,
            f"{role} rise RMSE (display units)":float(np.sqrt(np.mean((yr-pred)**2))),
            f"{role} rise status":" ".join(notes) if notes else "Empirical ramp; not a physical formation lifetime"}
    return result,tr,pred,yr-pred,dense,fit_dense


def tas_edges(values, logarithmic=False):
    """Cell boundaries from actual adjacent coordinates."""
    values = np.asarray(values,dtype=float)
    if len(values)<2:
        raise ValueError("Select a range containing at least two sampled coordinates.")
    transformed = np.log(values) if logarithmic else values
    mid = (transformed[1:]+transformed[:-1])/2
    edges = np.r_[transformed[0]-(mid[0]-transformed[0]), mid,
                  transformed[-1]+(transformed[-1]-mid[-1])]
    return np.exp(edges) if logarithmic else edges


def tas_range(label, limits, defaults, key):
    """Numeric limits allow exact matching across manuscript figures."""
    c1,c2 = st.columns(2)
    lo = c1.number_input(label+" min", value=float(defaults[0]), format="%.4f", key=key+"_min")
    hi = c2.number_input(label+" max", value=float(defaults[1]), format="%.4f", key=key+"_max")
    if lo >= hi:
        raise ValueError(f"{label}: minimum must be smaller than maximum.")
    if hi < limits[0] or lo > limits[1]:
        raise ValueError(f"{label}: selected range is outside the measured data.")
    return float(lo),float(hi)


def tas_style_controls(heatmap, kinetic=False):
    """Use the existing manuscript session style keys and export choices."""
    ensure_misc_defaults()
    with st.sidebar:
        with st.expander("Manuscript style & export",expanded=False):
            a,b,c = st.columns(3)
            a.button("Default",on_click=apply_default_plot_style,key="tas_default")
            b.button("Narrow",on_click=apply_narrow_manuscript_style,key="tas_narrow")
            c.button("ACS",on_click=apply_acs_multipanel_preset,key="tas_acs")
            a,b=st.columns(2)
            a.number_input("Width (in)",min_value=1.,max_value=20.,step=.1,key="misc_fig_width")
            b.number_input("Height (in)",min_value=1.,max_value=20.,step=.1,key="misc_fig_height")
            st.selectbox("Font",FONT_FAMILY_OPTIONS,key="misc_font_family")
            a,b=st.columns(2)
            a.number_input("Axis font (pt)",min_value=4.,max_value=50.,step=1.,key="misc_axis_fontsize")
            b.number_input("Legend / colorbar font (pt)",min_value=4.,max_value=50.,step=1.,key="misc_legend_fontsize")
            a,b=st.columns(2)
            a.number_input("Line width (pt)",min_value=.1,max_value=10.,step=.1,key="misc_line_thickness")
            b.number_input("Border width (pt)",min_value=.1,max_value=10.,step=.1,key="misc_border_thickness")
            a,b=st.columns(2)
            a.number_input("Major tick length",min_value=0.,max_value=25.,step=.5,key="misc_major_tick_length")
            b.number_input("Major tick width",min_value=.1,max_value=10.,step=.1,key="misc_major_tick_width")
            a,b=st.columns(2)
            a.number_input("Minor tick length",min_value=0.,max_value=20.,step=.5,key="misc_x_minor_tick_length")
            b.number_input("Minor tick width",min_value=.1,max_value=10.,step=.1,key="misc_x_minor_tick_width")
            st.radio("Tick direction",["out","in","inout"],key="pub_direction",horizontal=True)
            st.checkbox("Full frame",key="pub_borders")
            time_minor=st.checkbox("Delay-axis minor ticks",value=False,key="tas_time_minor")
            time_major=st.number_input("Delay major interval (ps; 0 = auto for linear)",min_value=0.,value=0.,key="tas_time_major")
            if heatmap:
                other_minor=st.checkbox("Wavelength-axis minor ticks",value=True,key="tas_wl_minor_on")
                a,b=st.columns(2)
                other_major=a.number_input("Wavelength major interval (nm)",min_value=0.,value=100.,step=25.,key="tas_wl_major")
                other_spacing=b.number_input("Wavelength minor interval (nm)",min_value=0.,value=25.,step=5.,key="tas_wl_minor")
            else:
                other_minor=st.checkbox("Signal-axis minor ticks",value=False,key="tas_signal_minor_on")
                a,b=st.columns(2)
                other_major=a.number_input("Signal Y major interval (0 = sparse auto)",min_value=0.,value=0.,step=.1,key="tas_signal_major")
                other_spacing=b.number_input("Signal Y minor interval (0 = auto)",min_value=0.,value=0.,step=.1,key="tas_signal_minor")

            if not heatmap:
                st.checkbox("Show legend",value=True,key="tas_show_legend")
                st.selectbox("Legend position",["upper right","upper left","lower right","lower left","upper center","center right","center left","best"],key="misc_legend_position")
                if not kinetic:
                    a,b=st.columns(2)
                    a.number_input("Marker size",min_value=0.,max_value=20.,step=.5,key="misc_marker_size")
                    b.number_input("Marker edge",min_value=0.,max_value=8.,step=.1,key="misc_marker_edge_width")
                else:
                    st.caption("Kinetic marker size and edge width are in Kinetic display below.")
            st.selectbox("Export format",EXPORT_FORMAT_OPTIONS,key="misc_export_format")
    apply_plot_font_preferences(st.session_state["misc_font_family"])
    return dict(time_minor=time_minor,time_major=time_major,other_minor=other_minor,
                other_major=other_major,other_spacing=other_spacing,heatmap=heatmap)


def tas_style_axes(ax, cfg, time_axis="x", normalized=False, differential=False):
    s=st.session_state
    for spine in ax.spines.values():
        spine.set_linewidth(s["misc_border_thickness"])
    for name in ("top","right"):
        ax.spines[name].set_visible(s["pub_borders"])
    ax.tick_params(which="major",direction=s["pub_direction"],labelsize=s["misc_axis_fontsize"],
                   length=s["misc_major_tick_length"],width=s["misc_major_tick_width"])
    ax.tick_params(which="minor",direction=s["pub_direction"],length=s["misc_x_minor_tick_length"],
                   width=s["misc_x_minor_tick_width"])
    from matplotlib.ticker import AutoMinorLocator,MaxNLocator
    for name,axis,scale,limits in (("x",ax.xaxis,ax.get_xscale(),ax.get_xlim()),
                                  ("y",ax.yaxis,ax.get_yscale(),ax.get_ylim())):
        is_time=name==time_axis
        minor=cfg["time_minor"] if is_time else cfg["other_minor"]
        major=cfg["time_major"] if is_time else cfg["other_major"]
        spacing=0. if is_time else cfg["other_spacing"]
        if scale=="linear":
            if not is_time and not cfg["heatmap"] and major==0:
                if normalized and not differential and abs(limits[1]-limits[0])<=3:
                    major=.5
                else:
                    axis.set_major_locator(MaxNLocator(nbins=4))
            if major>0:
                if abs(limits[1]-limits[0])/major>500: raise ValueError(f"{name.upper()} major ticks too dense.")
                axis.set_major_locator(MultipleLocator(major))
            if minor:
                if spacing>0:
                    if abs(limits[1]-limits[0])/spacing>500: raise ValueError(f"{name.upper()} minor ticks too dense.")
                    axis.set_minor_locator(MultipleLocator(spacing))
                else:
                    axis.set_minor_locator(AutoMinorLocator())
        if not minor: axis.set_minor_locator(NullLocator())
        axis.get_offset_text().set_fontsize(s["misc_sci_multiplier_fontsize"])
    ax.xaxis.label.set_size(s["misc_axis_fontsize"])
    ax.yaxis.label.set_size(s["misc_axis_fontsize"])
    ax.grid(False)


def tas_scale(ax, scale, linthresh, which="x"):
    setter=ax.set_xscale if which=="x" else ax.set_yscale
    if scale=="Symmetric log":
        setter("symlog",linthresh=linthresh)
    elif scale=="Log (positive delays only)":
        setter("log")
    else:
        setter("linear")


def tas_export(fig, filename):
    fmt=st.session_state["misc_export_format"]
    st.pyplot(fig,clear_figure=False,use_container_width=False)
    blob,ext,mime=figure_to_bytes(fig,fmt)
    st.download_button(f"Download Figure ({fmt})",blob,
                       file_name=f"{sanitize_export_filename(filename)}.{ext}",
                       mime=mime,type="primary",key="tas_figure_download")


def render_tas(preset):
    """Dedicated TAS UI. All legacy presets bypass this function."""
    heatmap=preset=="TAS Heatmap"
    polar=preset=="Polarization-Resolved TAS"
    prefix={"TAS Heatmap":"h","TAS Kinetics":"k","Polarization-Resolved TAS":"p"}[preset]
    with st.sidebar:
        if polar:
            f1=st.file_uploader("LCP TAS CSV",type=["csv"],key="tas_LCP")
            f2=st.file_uploader("RCP TAS CSV",type=["csv"],key="tas_RCP")
        else:
            f1=st.file_uploader("TAS matrix CSV",type=["csv"],key="tas_file_"+prefix)
            f2=None
        st.caption("First row: delay (ps); first column: wavelength (nm). Instrument footer is ignored.")
    cfg=tas_style_controls(heatmap,kinetic=(preset=="TAS Kinetics"))
    st.subheader(preset)
    if f1 is None or (polar and f2 is None):
        st.info("Upload "+("matched LCP and RCP matrix CSV files." if polar else "a TAS matrix CSV to begin."))
        return
    files=[f1,f2] if polar else [f1]
    data=[tas_read_matrix(f.getvalue()) for f in files]
    key=prefix+"_"+hashlib.sha1(b"".join(hashlib.sha1(f.getvalue()).digest() for f in files)).hexdigest()[:10]
    if polar and f1.getvalue()==f2.getvalue():
        st.warning("Both uploaded files contain identical bytes. Verify that the LCP and RCP assignments are correct.")
    wl_lo=max(d[0][0] for d in data); wl_hi=min(d[0][-1] for d in data)
    tlo=max(d[1][0] for d in data) if polar else data[0][1][0]
    thi=min(d[1][-1] for d in data) if polar else data[0][1][-1]
    if wl_lo>=wl_hi or tlo>=thi:
        raise ValueError("The uploaded files have no common wavelength or time range.")
    st.caption(" · ".join(f"{f.name}: {len(d[0])} retained wavelength rows, {len(d[1])} delays ({d[1][0]:g} to {d[1][-1]:g} ps)" for f,d in zip(files,data)))
    with st.expander("Signal processing & display",expanded=True):
        a,b,c=st.columns(3)
        unit=a.selectbox("Signal unit (input ΔA in OD)",["mOD","OD"],key=key+"_unit")
        baseline=b.checkbox("Pre-pump baseline correction",value=False,key=key+"_baseline")
        invert=c.checkbox("Plot −ΔA",value=False,key=key+"_invert",disabled=heatmap)
        cutoff=0.0
        if baseline:
            cutoff=st.number_input("Use delays strictly below (ps)",value=0.,key=key+"_baseline_cutoff")
        a,b=st.columns(2)
        time_scale=a.selectbox("Delay axis",["Linear","Log (positive delays only)","Symmetric log"],index=0 if polar else 1,key=key+"_scale")
        linthresh=b.number_input("Linear region ± (ps)",min_value=.0001,value=1.,key=key+"_linthresh",disabled=time_scale!="Symmetric log")
        tdef=(float(tlo),float(thi))
        if time_scale=="Log (positive delays only)":
            positives=[d[1][d[1]>0] for d in data]
            if any(len(p)==0 for p in positives): raise ValueError("No positive delays.")
            tdef=(float(max(p[0] for p in positives)),float(thi))
        trange=tas_range("Delay (ps)",(tlo,thi),tdef,key+"_trange_"+time_scale)
        if time_scale=="Log (positive delays only)" and trange[0]<=0:
            raise ValueError("Log time requires a strictly positive lower limit.")
    factor=1000. if unit=="mOD" else 1.
    original_data=data
    if baseline:
        data=[(w,t,tas_baseline_matrix(t,z,cutoff)) for w,t,z in data]
    data=[(w,t,z*factor*(-1 if invert and not heatmap else 1)) for w,t,z in data]
    s=st.session_state
    if heatmap:
        w,t,z=data[0]
        default_w=(max(float(wl_lo),450.),min(float(wl_hi),700.))
        if default_w[0]>=default_w[1]: default_w=(float(wl_lo),float(wl_hi))
        with st.expander("Heatmap settings",expanded=True):
            wrange=tas_range("Wavelength (nm)",(wl_lo,wl_hi),default_w,key+"_wrange")
            orientation=st.radio("Orientation",["Delay on X","Wavelength on X"],index=1,horizontal=True,key=key+"_orientation")
            a,b,c=st.columns(3)
            scale_mode=a.selectbox("Color limits",["Auto symmetric","Manual"],key=key+"_clim")
            percentile=b.number_input("Auto |ΔA| percentile",min_value=50.,max_value=100.,value=99.,step=.5,key=key+"_percent",disabled=scale_mode=="Manual")
            reverse=c.checkbox("Reverse colormap",key=key+"_reverse")
            colormap=st.selectbox("Colormap",list(TAS_HEAT_PALETTES)+["RdBu_r","coolwarm","viridis"],index=3,key=key+"_cmap")
            show_cbar=st.checkbox("Show colorbar",value=True,key=key+"_cbar")
            raster=st.checkbox("Rasterize heatmap in vector export",value=True,key=key+"_raster",
                                help="Keeps labels/axes vector, embeds the colored cells at high resolution.")
        wm=(w>=wrange[0])&(w<=wrange[1]); tm=(t>=trange[0])&(t<=trange[1])
        if time_scale=="Log (positive delays only)": tm&=t>0
        ww,tt,zz=w[wm],t[tm],z[np.ix_(wm,tm)]
        if len(ww)<2 or len(tt)<2 or not np.isfinite(zz).any():
            raise ValueError("Select a heatmap range containing at least two wavelengths, two delays, and finite data.")
        bound=float(np.nanpercentile(np.abs(zz),percentile))
        if bound<=0: bound=1e-12
        if scale_mode=="Manual":
            a,b=st.columns(2)
            vmin=a.number_input(f"Color min ({unit})",value=-bound,format="%.6g",key=key+"_vmin")
            vmax=b.number_input(f"Color max ({unit})",value=bound,format="%.6g",key=key+"_vmax")
        else:
            vmin,vmax=-bound,bound
        if vmin>=vmax: raise ValueError("Color maximum must exceed color minimum.")
        from matplotlib.colors import TwoSlopeNorm, Normalize
        norm=TwoSlopeNorm(vmin=vmin,vcenter=0,vmax=vmax) if vmin<0<vmax and colormap!="viridis" else Normalize(vmin=vmin,vmax=vmax)
        if colormap in TAS_HEAT_PALETTES:
            # Odd LUT length places the exact new midpoint at normalized 0.5.
            cmap=LinearSegmentedColormap.from_list(
                "tas_manuscript",TAS_HEAT_PALETTES[colormap],
                N=256 if colormap=="Manuscript purple–white–red" else 257)
        else:
            cmap=plt.get_cmap(colormap)
        if reverse: cmap=cmap.reversed()
        cmap=cmap.copy()
        cmap.set_bad("#E7E7E7")
        we,te=tas_edges(ww),tas_edges(tt,time_scale=="Log (positive delays only)")
        fig,ax=plt.subplots(figsize=(s["misc_fig_width"],s["misc_fig_height"]))
        try:
            kwargs=dict(cmap=cmap,norm=norm,shading="flat",rasterized=raster)
            if orientation=="Delay on X":
                mesh=ax.pcolormesh(te,we,zz,**kwargs)
                tas_scale(ax,time_scale,linthresh,"x")
                ax.set(xlabel="Delay time (ps)",ylabel="Wavelength (nm)",xlim=trange,ylim=wrange)
            else:
                mesh=ax.pcolormesh(we,te,zz.T,**kwargs)
                tas_scale(ax,time_scale,linthresh,"y")
                ax.set(xlabel="Wavelength (nm)",ylabel="Delay time (ps)",xlim=wrange,ylim=trange)
            tas_style_axes(ax,cfg,time_axis="x" if orientation=="Delay on X" else "y")
            if show_cbar:
                below=np.nanmin(zz)<vmin; above=np.nanmax(zz)>vmax
                extend="both" if below and above else "min" if below else "max" if above else "neither"
                cb=fig.colorbar(mesh,ax=ax,pad=.035,extend=extend)
                cb.set_label(f"ΔA ({unit})",fontsize=s["misc_axis_fontsize"])
                cb.ax.tick_params(labelsize=s["misc_legend_fontsize"],width=s["misc_major_tick_width"],length=s["misc_major_tick_length"],direction=s["pub_direction"])
                cb.outline.set_linewidth(s["misc_border_thickness"])
            fig.tight_layout()
            st.caption(f"Color limits: {vmin:.5g} to {vmax:.5g} {unit}. Gray = missing data. Values beyond the color limits are clipped in the visualization only.")
            tas_export(fig,Path(f1.name).stem+"_TAS_heatmap")
        finally: plt.close(fig)
        out=pd.DataFrame(zz,index=ww,columns=tt); out.index.name=f"Wavelength (nm); columns delay (ps); ΔA ({unit})"
        st.download_button("Download plotted heatmap matrix (CSV)",out.to_csv().encode(),file_name=Path(f1.name).stem+f"_heatmap_{unit}.csv",mime="text/csv")
        return

    # Kinetics and polarization-resolved comparison.
    with st.expander("Wavelength selection & normalization",expanded=True):
        halfwidth=st.number_input("Wavelength averaging half-width (nm); 0 = nearest channel",
                                  min_value=0.,value=0.,step=.5,key=key+"_halfwidth")
        n=1 if polar else st.number_input("Number of wavelengths",min_value=1,max_value=4,value=2,step=1,key=key+"_n")
        choices=[]
        suggested=[500.,622.,550.,650.]
        for i in range(int(n)):
            a,b,c=st.columns([1,2,1])
            target=a.number_input(f"Wavelength {i+1} (nm)",min_value=float(wl_lo),max_value=float(wl_hi),
                                  value=float(np.clip(622. if polar else suggested[i],wl_lo,wl_hi)),step=1.,format="%.3f",key=key+f"_w{i}")
            name=b.text_input(f"Trace label {i+1}",value=("QD bleach" if polar else "2D bleach" if i==0 else "QD bleach" if i==1 else f"Feature {i+1}"),key=key+f"_name{i}")
            color=c.color_picker(f"Color {i+1}",value=TAS_COLORS[i],key=key+f"_color{i}",disabled=polar)
            choices.append((float(target), name or f"{target:g} nm",color))
        normalize=st.checkbox("Normalize each trace independently",value=False,key=key+"_norm")
        method="Common reference delay"; ref1=ref2=0.
        if normalize:
            method=st.radio("Normalization method",["Common reference delay","Peak in selected window"],horizontal=True,key=key+"_method")
            if method=="Common reference delay":
                ref1=st.number_input("Reference delay (ps; nearest sampled time)",value=float(np.clip(5.,tlo,thi)),key=key+"_ref")
                st.caption("Each trace is divided by its own signed value at the common reference delay. Time axes are not shifted.")
            else:
                ref1,ref2=tas_range("Peak search (ps)",(tlo,thi),(float(max(0.,tlo)),float(min(20.,thi)) if thi>max(0.,tlo) and min(20.,thi)>max(0.,tlo) else float(thi)),key+"_peak")
                st.caption("Each trace is divided by its maximum absolute signal in the selected window. Time axes are not shifted.")
        post_only=st.checkbox("Show post-reference delays only",value=False,key=key+"_post",disabled=not normalize)
    with st.expander("Display-only kinetic smoothing",expanded=False):
        smooth=st.checkbox("Smooth displayed kinetic curves",value=False,key=key+"_smooth")
        a,b,c=st.columns(3)
        smooth_window=a.selectbox("Local window (measured points)",[5,7,9,11,15,21],index=0,key=key+"_smooth_window",disabled=not smooth)
        smooth_coord=b.selectbox("Smoothing coordinate",["Signed logarithmic delay","Physical delay (ps)"],key=key+"_smooth_coord",disabled=not smooth)
        smooth_start=c.number_input("Start smoothing at (ps)",value=0.,step=.25,key=key+"_smooth_start",disabled=not smooth,
                                    help="Set e.g. 1–2 ps to protect an early-time peak. Earlier points stay unsmoothed.")
        st.caption("Local quadratic fit on the actual delay grid. All fits and normalization use unsmoothed data; missing points, pump-time boundary, and excluded early delays are not bridged.")
    if polar:
        with st.expander("Polarization comparison",expanded=True):
            mode=st.radio("Plot",["Direct LCP and RCP comparison","Differential comparison (LCP − RCP)","Both (two panels)"],key=key+"_mode")
            a,b,c=st.columns(3)
            colorL=a.color_picker("LCP color","#8965AC",key=key+"_lc")
            colorR=b.color_picker("RCP color","#4585B5",key=key+"_rc")
            colorD=c.color_picker("Difference color","#60417F",key=key+"_dc")
            align_mode=st.selectbox("Differential time-grid handling",["Common measured delays","Interpolate RCP onto LCP within overlap"],key=key+"_align",disabled=mode.startswith("Direct"))
            st.caption("Sign convention: LCP minus RCP. A normalized difference compares kinetic shapes, not absolute circular dichroism. No spin lifetime is inferred.")
    else:
        mode="Direct"
    traces=[]; meta=[]
    for i,(target,label,color) in enumerate(choices):
        for j,(w,t,z) in enumerate(data if polar else data[:1]):
            y,actual=tas_extract(w,t,z,target,halfwidth)
            # Retain the measured signal before normalization (but after optional baseline/sign/units).
            raw=y.copy()
            original_w,original_t,original_z=original_data[j]
            original,_=tas_extract(original_w,original_t,original_z,target,halfwidth)
            nt=np.nan; ns=np.nan
            if normalize: y,nt,ns=tas_normalize(t,y,method,ref1,ref2)
            if polar:
                trace_name="LCP" if j==0 else "RCP"; trace_color=colorL if j==0 else colorR
            else:
                trace_name=f"{label} ({target:g} nm)"; trace_color=color
            traces.append(dict(name=trace_name,t=t,y=y,raw=raw,original=original,color=trace_color,nt=nt,is_diff=False))
            meta.append({"Trace":trace_name,"Requested (nm)":target,"Actual min (nm)":float(actual.min()),
                         "Actual max (nm)":float(actual.max()),"Channels":len(actual),
                         "Normalization time (ps)":nt,"Normalization divisor":ns,
                         "Signal unit before normalization":unit,"Pre-pump baseline correction":baseline,
                         "Baseline cutoff (ps)":cutoff if baseline else np.nan,"Sign inverted":invert,
                         "Source file":files[j].name})
    diff=None
    diff_table=None
    if polar and not mode.startswith("Direct"):
        a,b=traces
        td,ld,rd=tas_align(a["t"],a["y"],b["t"],b["y"],align_mode)
        _,lr,rr=tas_align(a["t"],a["raw"],b["t"],b["raw"],align_mode)
        _,ol,orr=tas_align(a["t"],a["original"],b["t"],b["original"],align_mode)
        diff=dict(name="LCP − RCP",t=td,y=ld-rd,raw=lr-rr,original=ol-orr,color=colorD,nt=max(a["nt"],b["nt"]) if normalize else np.nan,is_diff=True)
        diff_table=pd.DataFrame({"Time (ps)":td,"Original LCP (OD)":ol,"Original RCP (OD)":orr,
                                 f"Processed LCP ({unit})":lr,f"Processed RCP ({unit})":rr,
                                 f"Processed difference ({unit})":lr-rr,"Unsmoothed LCP analysis signal":ld,"Unsmoothed RCP analysis signal":rd,
                                 "Unsmoothed difference (LCP − RCP)":ld-rd,
                                 "Displayed difference (LCP − RCP)":tas_smooth_display(td,ld-rd,smooth_window,smooth_coord,smooth_start) if smooth else ld-rd,
                                 "Display smoothing":smooth,
                                 "Normalized":normalize,"Time-grid handling":align_mode})
    shown=(traces if not polar or mode.startswith("Direct") else [diff] if mode.startswith("Differential") else traces+[diff])
    fit_specs={}
    coupled_spec=None
    rise_starts={}
    decay_window_mode=False
    guide_before_fit=False
    shade_early=False
    shade_border=False
    shade_color="#AC90C6"
    shade_alpha=.14
    decay_fit_starts=[]
    if polar:
        with st.expander("Kinetic fits",expanded=True):
            model=st.selectbox("Fit model",TAS_MODELS,key=key+"_model")
            fit_offset=st.checkbox("Fit constant offset C (otherwise fixed to zero)",value=False,key=key+"_offset",disabled=model=="None",
                                   help="Fixed zero assumes eventual recovery to the corrected baseline; compare free C where residual population or baseline uncertainty is plausible.")
            common=st.checkbox("Use common fit interval for all traces",value=polar,key=key+"_common",disabled=model=="None")
            fit_intervals={}
            start_method="Manual"
            if model!="None":
                decay_only=model in ("Monoexponential decay","Biexponential decay","Triexponential decay")
                d0=max(float(tlo),0.) if not decay_only else max(float(tlo),5.0)
                d1=min(20.,float(thi)) if model=="Rise to plateau" else float(thi)
                if d1<=d0: d0,d1=float(tlo),float(thi)
                if decay_only:
                    start_method=st.radio("Decay fit start",["Automatic peak/plateau estimate","Manual"],horizontal=True,key=key+"_start_method")
                if decay_only and start_method.startswith("Automatic"):
                    search0=max(0.,float(tlo)); search1=min(20.,float(thi))
                    if search0>=search1: search0,search1=float(tlo),float(thi)
                    search=tas_range("Early peak search (ps)",(tlo,thi),(search0,search1),key+"_fit_peak_search")
                    starts={}
                    for tr in traces:
                        tpeak,notice=tas_estimate_decay_start(tr["t"],tr["y"],*search)
                        starts[tr["name"]]=tpeak
                        if notice: st.warning(tr["name"]+": "+notice)
                    common_start=max(starts.values())
                    st.caption("Estimated peak / plateau delays (ps): "+", ".join(f"{k}: {v:g}" for k,v in starts.items())+". This is a heuristic; switch to Manual for a later stable plateau.")
                    if common:
                        end=st.number_input("Fit end (ps)",value=d1,key=key+"_auto_fit_end")
                        if end<=common_start: raise ValueError("Fit end must follow the detected common peak/plateau.")
                        fit_intervals={j:(common_start,float(end)) for j in range(len(shown))}
                        st.caption(f"Common decay fit starts at {common_start:g} ps (later estimated peak).")
                    else:
                        for j,tr in enumerate(shown):
                            start=common_start if tr["is_diff"] else starts[tr["name"]]
                            end=st.number_input(tr["name"]+" fit end (ps)",value=d1,key=key+"_auto_fit_end_"+str(j))
                            if end<=start: raise ValueError(tr["name"]+": fit end must follow peak/plateau.")
                            fit_intervals[j]=(start,float(end))
                elif common:
                    fi=tas_range("Fit delay (ps)",(tlo,thi),(d0,d1),key+"_fit_"+model)
                    fit_intervals={j:fi for j in range(len(shown))}
                else:
                    for j,tr in enumerate(shown):
                        fit_intervals[j]=tas_range(tr["name"]+" fit delay (ps)",(tlo,thi),(d0,d1),key+"_fit_"+model+str(j))
                st.caption("Fits use only finite unsmoothed measured points in the fit interval (unweighted). The fit origin is the first included delay; rise–decay fits use the full selected interval. Fit uncertainties are local covariance estimates, not replicate confidence intervals. Values beyond the measured window are flagged, not forcibly capped.")
            a,b,c=st.columns(3)
            draw_data=a.checkbox("Show measured curves",value=True,key=key+"_draw_data")
            draw_fit=b.checkbox("Show fitted curves",value=True,key=key+"_draw_fit",disabled=model=="None")
            marker=c.checkbox("Show measured markers",value=False,key=key+"_marker")
            fit_legend=st.checkbox("Include fit entries in legend",value=False,key=key+"_fit_legend",disabled=model=="None")
            fit_diff=st.checkbox("Also fit differential signal (allow mixed-sign components)",value=mode.startswith("Differential"),key=key+"_fit_diff",disabled=diff is None or model=="None")
            if not draw_data and (model=="None" or not draw_fit):
                raise ValueError("Enable measured curves or fitted curves.")
        if model!="None":
            for j,tr in enumerate(shown):
                if not tr["is_diff"] or fit_diff:
                    lo,hi=fit_intervals[j]
                    fit_specs[j]=(model,lo,hi,fit_offset,start_method)
        draw_line=draw_data
        draw_marker=draw_data and marker
        fit_linestyle="--"
        marker_style="Legacy (LCP filled, RCP hollow)"
    else:
        strategy=st.radio("Fitting strategy",["Independent decay-only (selected window)","Independent wavelength models","Coupled donor–acceptor"],
                          horizontal=True,key=key+"_strategy40",
                          help="Decay-only excludes the early transient from each fit. The coupled model requires exactly two wavelengths: first donor, second acceptor.")
        decay_window_mode=strategy=="Independent decay-only (selected window)"
        with st.expander("Kinetic display",expanded=True):
            a,b,c=st.columns(3)
            display=a.selectbox("Measured data display",
                                ["Markers only","Hide measured data"] if decay_window_mode else
                                ["Markers only","Lines only","Lines and markers","Hide measured data"],
                                key=key+("_display40_decay" if decay_window_mode else "_display36"))
            marker_style=b.selectbox("Marker style",["Hollow circles","Filled circles","Hollow squares","Filled squares"],
                                      key=key+"_marker_style36",disabled=display in ("Lines only","Hide measured data"))
            draw_fit=c.checkbox("Show fitted curves",value=True,key=key+"_draw_fit36")
            draw_line=display in ("Lines only","Lines and markers")
            draw_marker=display in ("Markers only","Lines and markers")
            draw_data=draw_line or draw_marker
            if decay_window_mode:
                fit_linestyle="-"
                guide_before_fit=st.checkbox("Dashed connections before fit",value=True,key=key+"_pre_guide40",
                                              disabled=not draw_marker,help="Connect unsmoothed measured points through the first included fit point. This is a visual guide, never a fitted rise or transfer model.")
                shade_early=st.checkbox("Shade common excluded early-time region",value=True,key=key+"_early_shade40",
                                       help="Shade from the visible left limit to the earliest successful fitted delay. For different fit windows, only the region excluded from all successful fits is shaded.")
                a_sh,b_sh,c_sh=st.columns(3)
                shade_color=a_sh.color_picker("Early region color",value="#AC90C6",key=key+"_early_color40",disabled=not shade_early)
                shade_alpha=b_sh.slider("Shading opacity",min_value=0.,max_value=.5,value=.14,step=.01,key=key+"_early_alpha40",disabled=not shade_early)
                shade_border=c_sh.checkbox("Show boundary line",value=True,key=key+"_early_boundary40",disabled=not shade_early)
                st.caption("Measured markers are shown throughout the display range. Only the excluded pre-fit points are connected by dashed lines; the selected decay is fitted with a solid line. No region labels are added to the figure.")
            else:
                fit_linestyle=st.selectbox("Fit line style",["Solid","Dashed"],key=key+"_fit_line36",
                                            disabled=not draw_fit)
                fit_linestyle="-" if fit_linestyle=="Solid" else "--"
            fit_legend=st.checkbox("Include separate fit entries in legend",value=False,
                                   key=key+"_fit_legend36",disabled=not draw_fit)
            a,b=st.columns(2)
            a.number_input("Marker size (pt)",min_value=0.,max_value=20.,step=.25,
                           key="misc_marker_size",disabled=not draw_marker,
                           help="Diameter of measured circles or squares in points.")
            b.number_input("Marker edge width (pt)",min_value=0.,max_value=8.,step=.1,
                           key="misc_marker_edge_width",disabled=not draw_marker,
                           help="Thickness of the hollow marker outline.")
            st.caption("Markers are always unsmoothed measured points. Smoothing is applied only to connected measured lines.")
        with st.expander("Kinetic fits",expanded=True):
            if decay_window_mode:
                st.caption("Select only the late-time bleach recovery interval. All earlier measured points remain visible but are excluded from the fit. Fit parameters describe the selected recovery regime, not an isolated transfer or recombination rate.")
                common_interval=st.checkbox("Use common decay fit interval for all traces",value=True,key=key+"_common_decay40")
                default_lo=max(float(tlo),3.)
                default_hi=float(thi)
                if default_lo>=default_hi:
                    default_lo=float(tlo)+.25*(float(thi)-float(tlo))
                shared=None
                if common_interval:
                    shared=tas_range("Common decay fit delay (ps)",(tlo,thi),(default_lo,default_hi),key+"_common_range40")
                decay_models=["None","Monoexponential decay","Biexponential decay","Triexponential decay"]
                for j,tr in enumerate(shown):
                    st.markdown("**"+tr["name"]+"**")
                    a,b=st.columns([2,1])
                    model_j=a.selectbox("Decay model — "+tr["name"],decay_models,index=1,key=key+f"_decay_model40_{j}")
                    offset_j=b.checkbox("Free constant offset C",value=False,key=key+f"_decay_offset40_{j}",
                                        disabled=model_j=="None",help="When off, C is fixed to zero. Compare free C where residual bleach is plausible; offset and long decay can be correlated.")
                    if model_j=="None":
                        continue
                    lo_j,hi_j=shared if shared is not None else tas_range(tr["name"]+" decay fit delay (ps)",(tlo,thi),(default_lo,default_hi),key+f"_decay_range40_{j}")
                    fit_specs[j]=(model_j,float(lo_j),float(hi_j),offset_j,"Common manual decay window" if common_interval else "Individual manual decay window")
                st.caption("A dashed guide ends at the first measured point actually included in each fit. If the time axis is logarithmic, only positive delays are displayed. The shading ends at the earliest successful fit start without extrapolating a fit into the excluded region.")
            elif strategy=="Coupled donor–acceptor":
                if len(shown)!=2:
                    raise ValueError("Coupled donor–acceptor fitting requires exactly two wavelength traces, donor first and acceptor second.")
                st.caption(f"Donor: {shown[0]['name']} · Acceptor: {shown[1]['name']}. Joint fit begins after donor formation; first included delay is t₀. Optional empirical donor and acceptor ramps extend before t₀.")
                model_choices={"1 donor / 1 feeding":(1,1),"2 donor / fast feeding only":(2,1),
                               "2 donor / both feeding":(2,2),"3 donor / fast + intermediate feeding":(3,2),
                               "3 donor / all feeding":(3,3)}
                selected=st.selectbox("Coupled population model",list(model_choices),index=3,key=key+"_coupled_model37")
                n_d,m_feed=model_choices[selected]
                start_mode=st.radio("Coupled fit start",["Automatic donor peak estimate","Manual"],horizontal=True,key=key+"_coupled_start37")
                auto_lo=max(0.,float(tlo)); auto_hi=min(20.,float(thi))
                if auto_hi<=auto_lo: auto_lo,auto_hi=float(tlo),float(thi)
                if start_mode.startswith("Automatic"):
                    auto_lo,auto_hi=tas_range("Donor peak search (ps)",(tlo,thi),(auto_lo,auto_hi),key+"_coupled_search37")
                try:
                    tpeak,notice=tas_estimate_decay_start(shown[0]["t"],shown[0]["y"],auto_lo,auto_hi)
                    if notice: st.warning("Donor peak: "+notice)
                except ValueError as exc:
                    if start_mode.startswith("Automatic"): raise
                    tpeak=max(float(tlo),0.) if thi>0 else float(tlo)
                    st.warning("Could not estimate donor peak: "+str(exc))
                if start_mode.startswith("Automatic"):
                    lo_j=tpeak
                    hi_j=st.number_input("Coupled fit end (ps)",value=float(thi),format="%.6f",key=key+"_coupled_end37")
                    st.caption(f"Automatic shared fit start: {lo_j:.6g} ps (detected donor peak).")
                else:
                    lo_j,hi_j=tas_range("Coupled fit delay (ps)",(tlo,thi),(tpeak if tpeak<thi else float(tlo),float(thi)),key+"_coupled_manual37")
                if hi_j<=lo_j: raise ValueError("Coupled fit end must be later than fit start.")
                coupled_spec=(float(lo_j),float(hi_j),n_d,m_feed,start_mode)
                a,b=st.columns(2)
                add_rise=a.checkbox("Include empirical linear donor rise",value=True,key=key+"_donor_rise38",
                                     help="Fit a zero-baseline donor ramp to earlier measured points, joined continuously to the coupled fit.")
                add_acceptor_rise=b.checkbox("Include empirical linear acceptor (QD) rise",value=True,key=key+"_acceptor_rise39",
                                              help="Fit a separate zero-baseline QD ramp to earlier measured points, joined continuously to the coupled fit.")
                if add_rise:
                    rise_starts[0]=a.number_input("Donor rise fit start (ps)",value=float(max(tlo,lo_j-.75)),
                                                  format="%.6f",key=key+"_donor_rise_start38")
                if add_acceptor_rise:
                    rise_starts[1]=b.number_input("Acceptor rise fit start (ps)",value=float(max(tlo,lo_j-.75)),
                                                  format="%.6f",key=key+"_acceptor_rise_start39")
                if add_rise or add_acceptor_rise:
                    st.caption("The two early ramps are fitted independently, with a zero baseline, and joined to the corresponding coupled curves at t₀. They do not change any post-peak fitting parameters. They are descriptive visual guides, not formation lifetimes or IRF fits.")
                st.caption("Both traces are jointly fit after independent internal amplitude scaling (equal relative weighting). The fastest selected donor modes feed the acceptor, while the remaining modes deplete without assigned feeding. The QD initial population is free; there is one effective QD loss time and no free offset. Rates are effective population depletion rates, not isolated transfer rates.")
            else:
                st.caption("Choose a model and fit interval for each wavelength independently. Fits use finite, unsmoothed measured points, never the display-only smoothing. Set the rise-model start near the corrected time zero; the fit origin is the first included delay. These are descriptive fits, not an instrument-response deconvolution or proof of transfer.")
                for j,tr in enumerate(shown):
                    st.markdown("**"+tr["name"]+"**")
                    a,b=st.columns([2,1])
                    model_j=a.selectbox("Fit model — "+tr["name"],TAS_KINETIC_MODELS,
                                        key=key+f"_model36_{j}")
                    offset_j=b.checkbox("Free constant offset C",value=False,key=key+f"_offset36_{j}",
                                        disabled=model_j=="None",help="When off, C is fixed to zero. Free offsets may be poorly constrained if the bleach has not recovered.")
                    if model_j=="None":
                        continue
                    decay_only=model_j in ("Monoexponential decay","Biexponential decay","Triexponential decay")
                    d0=max(0.,float(tlo)); d1=float(thi)
                    if d0>=d1: d0=float(tlo)
                    start_method_j="Manual"
                    if decay_only:
                        start_method_j=st.radio("Decay fit start — "+tr["name"],
                                                ["Manual","Automatic peak/plateau estimate"],horizontal=True,
                                                key=key+f"_start36_{j}")
                        lo_search=max(0.,float(tlo)); hi_search=min(20.,float(thi))
                        if hi_search<=lo_search: lo_search,hi_search=float(tlo),float(thi)
                        if start_method_j.startswith("Automatic"):
                            lo_search,hi_search=tas_range(tr["name"]+" peak search (ps)",(tlo,thi),
                                                           (lo_search,hi_search),key+f"_search36_{j}")
                        try:
                            estimated,notice=tas_estimate_decay_start(tr["t"],tr["y"],lo_search,hi_search)
                            if notice: st.warning(tr["name"]+": "+notice)
                            if estimated<float(thi): d0=estimated
                            st.caption(f"Suggested post-peak start: {estimated:g} ps. Manually select a later plateau if needed.")
                        except ValueError as exc:
                            if start_method_j.startswith("Automatic"):
                                st.warning(tr["name"]+": "+str(exc)+" Choose Manual start.")
                                continue
                    if decay_only and start_method_j.startswith("Automatic"):
                        end_j=st.number_input(tr["name"]+" fit end (ps)",value=d1,format="%.4f",key=key+f"_auto_end36_{j}")
                        if end_j<=d0:
                            st.warning(tr["name"]+": fit end must follow the detected peak.")
                            continue
                        lo_j,hi_j=d0,float(end_j)
                    else:
                        lo_j,hi_j=tas_range(tr["name"]+" fit delay (ps)",(tlo,thi),(d0,d1),
                                              key+f"_fit_range36_{j}_"+model_j)
                    fit_specs[j]=(model_j,lo_j,hi_j,offset_j,start_method_j)
            if not draw_data and (not draw_fit or not (fit_specs or coupled_spec)):
                raise ValueError("Enable measured markers/lines or select a fitted trace.")
        if smooth and not draw_line:
            st.info("Display smoothing has no effect in markers-only mode.")
    with st.expander("Axis labels & limits",expanded=False):
        a,b=st.columns(2)
        xlab=a.text_input("X label",value="Delay time (ps)",key=key+"_xlabel")
        default_y=("Normalized bleach / signal" if polar else "Normalized bleach") if normalize else ("−ΔA" if invert else "ΔA")+f" ({unit})"
        ylab=b.text_input("Y label",value=default_y,key=key+"_ylabel_"+str(normalize)+unit+str(invert))
        ylim=None
        if st.checkbox("Manual Y limits (direct plot)",key=key+"_ylim"):
            a,b=st.columns(2)
            yl=a.number_input("Y min",value=-.1 if normalize else -3.,format="%.5g",key=key+"_yl")
            yh=b.number_input("Y max",value=1.1 if normalize else 1.,format="%.5g",key=key+"_yh")
            if yl>=yh: raise ValueError("Y maximum must exceed Y minimum.")
            ylim=(yl,yh)
    st.dataframe(pd.DataFrame(meta),hide_index=True,use_container_width=True)
    both=polar and mode.startswith("Both")
    fig,axes=plt.subplots(2 if both else 1,1,figsize=(s["misc_fig_width"],s["misc_fig_height"]*(1.7 if both else 1)),squeeze=False)
    ax=axes[0,0]; axdiff=axes[1,0] if both else ax
    records=[]; fit_rows=[]; residual_rows=[]; fit_curve_rows=[]
    coupled_predictions=None
    rise_predictions={}
    if coupled_spec is not None:
        try:
            lo_j,hi_j,n_d,m_feed,start_mode=coupled_spec
            if not np.array_equal(shown[0]["t"],shown[1]["t"]):
                raise ValueError("Joint fitting requires a shared measured delay grid.")
            joint,ft,fp,rs,dense,fpdense=tas_fit_coupled(shown[0]["t"],shown[0]["y"],shown[1]["y"],lo_j,hi_j,n_d,m_feed)
            joint={"Trace":shown[0]["name"]+" → "+shown[1]["name"],"Fit start mode":start_mode,**joint}
            fit_rows.append(joint)
            coupled_predictions=(ft,fp,rs,dense,fpdense)
            if joint["Notes"]: st.warning("Coupled fit: "+joint["Notes"])
            for ri,rise_start in rise_starts.items():
                role=("Donor" if ri==0 else "Acceptor")
                try:
                    rise_meta,rt,rp,rr,rd,rdp=tas_fit_donor_linear_rise(shown[ri]["t"],shown[ri]["y"],float(rise_start),ft[0],fp[0,ri],role=role)
                    joint.update(rise_meta)
                    rise_predictions[ri]=(rt,rp,rr,rd,rdp)
                    if rise_meta[f"{role} points on ramp"]<2 or "boundary" in rise_meta[f"{role} rise status"] or "too rapid" in rise_meta[f"{role} rise status"]:
                        st.warning(f"{role} rise: "+rise_meta[f"{role} rise status"])
                except ValueError as exc:
                    st.warning(f"{role} linear rise unavailable: {exc}. Coupled post-peak fit retained.")
        except Exception as exc:
            st.warning(f"Coupled fit unavailable: {exc}")
    try:
        for j,tr in enumerate(shown):
            axj=axdiff if tr["is_diff"] else ax
            t,y=tr["t"],tr["y"]
            smoothing_applied=smooth and (polar or draw_line)
            displayed=tas_smooth_display(t,y,smooth_window,smooth_coord,smooth_start) if smoothing_applied else y.copy()
            mask=(t>=trange[0])&(t<=trange[1])
            if time_scale=="Log (positive delays only)": mask&=t>0
            if normalize and post_only and np.isfinite(tr["nt"]): mask&=t>=tr["nt"]
            visible_any=np.any(mask & np.isfinite(y))
            if not visible_any:
                st.warning(f"{tr['name']}: no finite visible points; fit and export still use the full extracted trace.")
            if visible_any:
                if draw_line:
                    axj.plot(t[mask],displayed[mask],label=tr["name"],color=tr["color"],lw=s["misc_line_thickness"],
                             linestyle="-",alpha=.8 if (j in fit_specs or coupled_predictions is not None) and draw_fit else 1.)
                if draw_marker:
                    if polar:
                        shape="o"; face="none" if tr["name"]=="RCP" else tr["color"]
                    else:
                        shape="s" if "squares" in marker_style else "o"
                        face="none" if marker_style.startswith("Hollow") else tr["color"]
                    axj.plot(t[mask],y[mask],label="_nolegend_" if draw_line else tr["name"],
                             color=tr["color"],linestyle="none",marker=shape,
                             ms=s["misc_marker_size"],mew=s["misc_marker_edge_width"],
                             markeredgecolor=tr["color"],markerfacecolor=face)
            rec=pd.DataFrame({"Trace":tr["name"],"Time (ps)":t,"Original ΔA (OD)":tr["original"],
                              f"Signal before normalization ({unit})":tr["raw"],"Unsmoothed analysis signal":y,
                              "Displayed signal":displayed,"Normalized":normalize,"Visible":mask,
                              "Display smoothing":smoothing_applied,
                              "Smoothing points":smooth_window if smoothing_applied else 0,
                              "Smoothing coordinate":smooth_coord if smoothing_applied else "None",
                              "Smoothing start (ps)":smooth_start if smoothing_applied else np.nan})
            if decay_window_mode:
                rec["Included in decay fit"]=False
                rec["Pre-fit dashed guide"]=False
            records.append(rec)
            if coupled_predictions is not None:
                ft,fp,rs,dense,fpdense=coupled_predictions
                residual_rows.append(pd.DataFrame({"Trace":tr["name"],"Time (ps)":ft,"Fitted":fp[:,j],"Residual":rs[:,j],
                                                   "Segment":"Coupled post-peak"}))
                if j in rise_predictions:
                    role="donor" if j==0 else "acceptor"
                    rt,rp,rr,rd,rdp=rise_predictions[j]
                    residual_rows.append(pd.DataFrame({"Trace":tr["name"],"Time (ps)":rt,"Fitted":rp,"Residual":rr,
                                                       "Segment":"Empirical pre-peak ramp"}))
                    rvis=(rd>=trange[0])&(rd<=trange[1])
                    if time_scale=="Log (positive delays only)": rvis&=rd>0
                    if normalize and post_only and np.isfinite(tr["nt"]): rvis&=rd>=tr["nt"]
                    fit_curve_rows.append(pd.DataFrame({"Trace":tr["name"],"Model":f"Empirical linear {role} rise",
                                                        "Time (ps)":rd,"Fitted signal":rdp,"Within display range":rvis,
                                                        "Segment":"Empirical pre-peak ramp"}))
                    if draw_fit:
                        axj.plot(rd[rvis],rdp[rvis],color=tr["color"],lw=s["misc_line_thickness"],
                                 linestyle=fit_linestyle,label="_nolegend_")
                visible=(dense>=trange[0])&(dense<=trange[1])
                if time_scale=="Log (positive delays only)": visible&=dense>0
                if normalize and post_only and np.isfinite(tr["nt"]): visible&=dense>=tr["nt"]
                fit_curve_rows.append(pd.DataFrame({"Trace":tr["name"],"Model":joint["Model"],"Time (ps)":dense,
                                                    "Fitted signal":fpdense[:,j],"Within display range":visible,
                                                    "Segment":"Coupled post-peak"}))
                if draw_fit:
                    axj.plot(dense[visible],fpdense[visible,j],color=tr["color"],lw=s["misc_line_thickness"],
                             linestyle=fit_linestyle,label=tr["name"]+" fit" if fit_legend or not draw_data else "_nolegend_")
            elif j in fit_specs:
                try:
                    model_j,lo,hi,offset_j,start_method_j=fit_specs[j]
                    # Display cropping and smoothing must never alter the fit data or interval.
                    parameters,ft,fp,resid,dense,fpdense=tas_fit_trace(t,y,model_j,lo,hi,offset_j,tr["is_diff"])
                    parameters={"Trace":tr["name"],"Fit start mode":start_method_j,**parameters}
                    if decay_window_mode:
                        parameters["Requested fit start (ps)"]=float(lo)
                        parameters["Requested fit end (ps)"]=float(hi)
                        parameters["Excluded earlier finite delays"]=int(np.count_nonzero(np.isfinite(t)&np.isfinite(y)&(t<ft[0])))
                        decay_fit_starts.append(float(ft[0]))
                        rec["Included in decay fit"]=np.isin(t,ft)&np.isfinite(y)
                        if guide_before_fit and draw_marker:
                            # Include the first fitted measurement for visual continuity, but
                            # do not insert new points or connect through missing values.
                            guide=mask&(t<=ft[0])
                            rec["Pre-fit dashed guide"]=guide&np.isfinite(y)
                            if np.count_nonzero(guide&np.isfinite(y))>=2:
                                axj.plot(t[guide],y[guide],label="_nolegend_",color=tr["color"],
                                         lw=s["misc_line_thickness"],linestyle="--",zorder=1.8)
                    fit_rows.append(parameters)
                    residual_rows.append(pd.DataFrame({"Trace":tr["name"],"Time (ps)":ft,"Fitted":fp,"Residual":resid}))
                    visible=(dense>=trange[0])&(dense<=trange[1])
                    if time_scale=="Log (positive delays only)": visible&=dense>0
                    if normalize and post_only and np.isfinite(tr["nt"]): visible&=dense>=tr["nt"]
                    if not polar:
                        dense_table=pd.DataFrame({"Trace":tr["name"],"Model":model_j,"Time (ps)":dense,
                                                  "Fitted signal":fpdense,"Within display range":visible})
                        if decay_window_mode: dense_table["Segment"]="Independent decay-only fit"
                        fit_curve_rows.append(dense_table)
                    if draw_fit:
                        axj.plot(dense[visible],fpdense[visible],color=tr["color"],lw=s["misc_line_thickness"],
                                 linestyle=fit_linestyle,zorder=1.9 if decay_window_mode else 2,
                                 label=tr["name"]+" fit" if fit_legend or not draw_data else "_nolegend_")
                    if parameters["Notes"]: st.warning(tr["name"]+": "+parameters["Notes"])
                except Exception as exc:
                    st.warning(f"{tr['name']} fit unavailable: {exc}")
        if decay_window_mode and shade_early and decay_fit_starts:
            # Shading denotes the common excluded region, not a separately fitted
            # mechanism or a claim that redistribution ends at this delay.
            end_shade=min(decay_fit_starts)
            visible_end=min(float(trange[1]),end_shade)
            if visible_end>float(trange[0]):
                ax.axvspan(float(trange[0]),visible_end,facecolor=shade_color,alpha=shade_alpha,
                           edgecolor="none",zorder=.5,label="_nolegend_")
                if shade_border and trange[0]<end_shade<trange[1]:
                    ax.axvline(end_shade,color=shade_color,linestyle="--",lw=.9,alpha=.8,zorder=1.0,
                               label="_nolegend_")
        for axj in axes[:,0]:
            tas_scale(axj,time_scale,linthresh)
            axj.set(xlim=trange,xlabel=xlab)
            differential_only=polar and (axj is axdiff) and not mode.startswith("Direct")
            if differential_only:
                axj.set_ylabel("Normalized LCP − RCP" if normalize else f"LCP − RCP ({unit})")
                axj.axhline(0,color="#999999",lw=.8,linestyle=":")
            else:
                axj.set_ylabel(ylab)
                if ylim is not None: axj.set_ylim(ylim)
            tas_style_axes(axj,cfg,time_axis="x",normalized=normalize,differential=differential_only)
            if s.get("tas_show_legend",True) and axj.get_legend_handles_labels()[0]:
                axj.legend(fontsize=s["misc_legend_fontsize"],loc=s["misc_legend_position"],frameon=False)
        fig.tight_layout()
        tas_export(fig,Path(f1.name).stem+("_polarization_TAS" if polar else "_TAS_kinetics"))
    finally: plt.close(fig)
    if records:
        table=pd.concat(records,ignore_index=True)
        st.download_button("Download extracted curves (CSV)",table.to_csv(index=False).encode(),file_name="TAS_extracted_curves.csv",mime="text/csv")
        st.download_button("Download extraction / normalization metadata (CSV)",pd.DataFrame(meta).to_csv(index=False).encode(),file_name="TAS_trace_metadata.csv",mime="text/csv")
    if diff_table is not None:
        st.download_button("Download aligned LCP / RCP / difference (CSV)",diff_table.to_csv(index=False).encode(),file_name="TAS_polarization_difference.csv",mime="text/csv")
    if polar:
        render_tas_measured_window(traces,key,tlo,thi,unit,baseline,cutoff,invert,halfwidth,meta)
    if fit_rows:
        st.subheader("Fit parameters")
        fit_table=pd.DataFrame(fit_rows)
        st.dataframe(fit_table,hide_index=True,use_container_width=True)
        st.download_button("Download fit parameters (CSV)",fit_table.to_csv(index=False).encode(),file_name="TAS_fit_parameters.csv",mime="text/csv")
        if polar and {"LCP","RCP"}.issubset(set(fit_table["Trace"])):
            lp=fit_table.set_index("Trace").loc["LCP"]; rp=fit_table.set_index("Trace").loc["RCP"]
            comparison=[]
            for k in fit_table.columns:
                if k.startswith("τ") and k.endswith("(ps)") and pd.notna(lp[k]) and pd.notna(rp[k]):
                    lv,rv=float(lp[k]),float(rp[k])
                    ls=lp.get(k+" status","Review"); rs=rp.get(k+" status","Review")
                    both_ok=ls=="OK" and rs=="OK"
                    same_interval=lp["Start (ps)"]==rp["Start (ps)"] and lp["End (ps)"]==rp["End (ps)"]
                    compare_ok=both_ok and same_interval
                    comparison.append({"Parameter":k,"LCP (ps)":lv,"RCP (ps)":rv,
                                       "LCP status":ls,"RCP status":rs,
                                       "RCP − LCP (ps)":rv-lv if compare_ok else np.nan,
                                       "RCP vs LCP (%)":100*(rv-lv)/lv if compare_ok and lv else np.nan,
                                       "Comparison status":"OK" if compare_ok else "Not reported: flagged parameter or unequal fit windows"})
            if comparison:
                st.subheader("LCP / RCP time-constant comparison")
                cmp=pd.DataFrame(comparison)
                st.dataframe(cmp,hide_index=True,use_container_width=True)
                st.caption("Components are ordered by decay time. Differences and percentages are withheld when either fitted parameter is flagged or the actual fit windows differ. This comparison is descriptive, not a spin-lifetime assignment or significance test.")
                if lp["Start (ps)"]!=rp["Start (ps)"] or lp["End (ps)"]!=rp["End (ps)"]:
                    st.warning("The actual fitted intervals differ between LCP and RCP.")
                st.download_button("Download time-constant comparison (CSV)",cmp.to_csv(index=False).encode(),file_name="TAS_LCP_RCP_timescale_comparison.csv",mime="text/csv")
        if fit_curve_rows:
            st.download_button("Download dense fitted curves (CSV)",pd.concat(fit_curve_rows,ignore_index=True).to_csv(index=False).encode(),
                               file_name="TAS_dense_fitted_curves.csv",mime="text/csv")
        rr=pd.concat(residual_rows,ignore_index=True)
        st.download_button("Download fits and residuals (CSV)",rr.to_csv(index=False).encode(),file_name="TAS_fits_residuals.csv",mime="text/csv")
        with st.expander("Fit residuals",expanded=False):
            st.line_chart(rr.pivot_table(index="Time (ps)",columns="Trace",values="Residual"))
        if coupled_predictions is not None:
            if rise_predictions:
                st.caption("Empirical donor/acceptor ramp: S(t)=S(t₀)×max[0,(t−t_onset)/(t₀−t_onset)] before t₀, fitted separately for each enabled trace with a continuous join. Ramp points do not enter the joint AICc or change any coupled decay parameters.")
            st.caption("Coupled model: D=ΣAᵢ exp(−x/τᵢ); Q=Q₀exp(−x/τQ)+Σ Bᵢ τQ/(τQ−τᵢ)[exp(−x/τQ)−exp(−x/τᵢ)] for the selected feeding modes, x=t−t₀. Bᵢ are signal-scale coefficients, not transfer efficiencies; Q₀ includes any population already present at t₀. Joint AICc compares models only using the same measured delays and per-trace scaling. Local covariance SEs are conditional on the model, not replicate uncertainties. This model does not identify a pure transfer rate or deconvolve the instrument response.")
        elif not polar and not decay_window_mode:
            st.caption("Prompt + rise–decay: [A_prompt + A_delayed(1−exp[−(t−t₀)/τᵣ])]exp[−(t−t₀)/τ_d]+C. Direct and delayed amplitudes have the same sign; both share one decay envelope. The rise is phenomenological, not necessarily a transfer rate; no instrument response is deconvolved.")
        if decay_window_mode:
            st.caption("Independent decay-only fit: B(t) = C + Σ Aᵢ exp[−(t−t₀)/τᵢ]. t₀ is the first included measured delay. Early dashed data connections and shading are visual guides, not fitted kinetics. The selected interval, normalization and any constant offset should be reported with the fit parameters; timescales exceeding the fit window are flagged.")
        if coupled_predictions is None:
            st.caption("Fits use unsmoothed extracted signals. Decay: Σ Aᵢ exp[−(t−t₀)/τᵢ] + C. Rise: A(1−exp[−(t−t₀)/τᵣ])+C. Rise–decay: A(1−exp[−(t−t₀)/τᵣ])exp[−(t−t₀)/τ_d]+C. t₀ = first included delay. Amplitude-weighted τ = Σ|Aᵢ|τᵢ/Σ|Aᵢ|. Intensity-weighted τ = Σ|Aᵢ|τᵢ²/Σ|Aᵢ|τᵢ (first temporal moment of the fitted decay extrapolated to infinity). Both exclude the constant offset C and are omitted for mixed-sign differential fits. The intensity-weighted value emphasizes long components even more; it is not a directly measured TAS lifetime.")


# =============================================================================
# Sidebar — preset + upload
# =============================================================================

with st.sidebar:
    st.header("Data")
    preset = st.selectbox("Preset", ALL_PRESETS, index=0, format_func=lambda key: PRESET_DISPLAY.get(key, key))

if preset in TAS_PRESETS:
    try:
        render_tas(preset)
    except Exception as exc:
        st.error(f"TAS analysis: {exc}")
    st.stop()

with st.sidebar:

    spectrum_file = None
    spectrum_table_file = None
    pl_uvvis_file = None
    trpl_fit_model = "Biexponential"
    trcppl_wavelength_min = 630.0
    trcppl_wavelength_max = 650.0

    if preset in ("UV-VIS", "UV-VIS (eV)"):
        uploaded_files = st.file_uploader(
            "Upload UV-Vis CSV", type=["csv"], accept_multiple_files=False,
            help="Uses the paired-column format from PYRL V9.2.",
        )
    elif preset == "Thickness":
        uploaded_files = st.file_uploader(
            "Upload Thickness CSV files", type=["csv"], accept_multiple_files=True,
            help="Profilometry or AFM line profiles: first column = x, second column = z.",
        )
    elif preset == "XRD":
        uploaded_files = st.file_uploader(
            "Upload XRD files", type=["xy"], accept_multiple_files=True,
        )
    elif preset == "CD":
        uploaded_files = st.file_uploader(
            "Upload CD CSV files", type=["csv"], accept_multiple_files=True,
            help="Upload raw CD scans; include bkg.csv if you want pair/background processing.",
        )
    elif preset == "gCD":
        uploaded_files = st.file_uploader(
            "Upload CD + UV-VIS CSV files", type=["csv"], accept_multiple_files=True,
            help="Requires bkg.csv, paired CD scans, and a UV-VIS file whose filename contains 'UV-VIS'.",
        )
    elif preset == "PL":
        uploaded_files = st.file_uploader(
            "Upload PL CSV files", type=["csv"], accept_multiple_files=True,
        )
        pl_uvvis_file = st.file_uploader(
            "Optional UV-Vis overlay CSV", type=["csv"], accept_multiple_files=False,
            help=(
                "For PL overlay only: columns 1-2 are ignored as the baseline/reference pair; "
                "1-indexed columns 3-4 are read as wavelength and absorbance."
            ),
        )
    elif preset in {"CP-PL", "gCPPL"}:
        uploaded_files = st.file_uploader(
            "Upload CP-PL CSV files", type=["csv"], accept_multiple_files=True,
            help="For gCPPL, LCP/RCP must appear in the first underscore-separated filename block.",
        )
    elif preset == "CV":
        uploaded_files = st.file_uploader(
            "Upload CV files", type=["csv", "xlsx", "xls"], accept_multiple_files=True,
        )
    elif preset in {"EL", "EL Time", "CIE"}:
        uploaded_files = st.file_uploader(
            "Upload EL table files", type=["txt", "tsv"], accept_multiple_files=True,
            help="Tab-delimited EL table format used by the desktop PYRL.",
        )
    elif preset == "EIS":
        uploaded_files = st.file_uploader(
            "Upload EIS files", type=["csv", "txt", "xlsx", "xls"], accept_multiple_files=True,
        )
    elif preset == "EL Spectrum Comparison":
        uploaded_files = st.file_uploader(
            "Upload EL spectrum files (one per sample)", type=["txt", "tsv"], accept_multiple_files=True,
            help="Same tab-delimited spectrum format as EL Spectrum. Select one common measured voltage for all files.",
        )
    elif preset == "EL Spectrum":
        spectrum_file = st.file_uploader(
            "EL spectrum file", type=["txt", "tsv"], accept_multiple_files=False,
            help="First column = wavelength; first row = spectrum labels/voltages.",
        )
        spectrum_table_file = st.file_uploader(
            "EL table file (recommended)", type=["txt", "tsv"], accept_multiple_files=False,
            help="Used to convert spectrum legend labels to Current, J, or L.",
        )
        uploaded_files = None
    elif preset == "FTIR":
        uploaded_files = st.file_uploader(
            "Upload FTIR .dpt files", type=["dpt"], accept_multiple_files=True,
            help="Two-column V9.2 format: wavenumber and absorbance.",
        )
    elif preset in {"CP-EL", "gEL"}:
        uploaded_files = st.file_uploader(
            "Upload CP-EL TXT files", type=["txt", "tsv"], accept_multiple_files=True,
            help=(
                "V9.2 CP-EL format: first row skipped, first two columns are wavelength and intensity. "
                "For gEL, RCP/LCP must appear at the end of the first underscore-separated filename block."
            ),
        )
    elif preset == "TR CP-PL":
        uploaded_files = st.file_uploader(
            "Upload TR CP-PL CSV files", type=["csv"], accept_multiple_files=True,
            help=(
                "First column = wavelength, second column = intensity counts. Files are ordered by the "
                "integer after the first space, e.g. 45 1, 315 2, 45 3."
            ),
        )
        st.caption("For each scan, the app sums all intensity entries inside the selected wavelength range.")
        trcppl_c1, trcppl_c2 = st.columns(2)
        with trcppl_c1:
            trcppl_wavelength_min = float(st.number_input(
                "Wavelength min (nm)", value=630.0, step=1.0, format="%.2f",
                key="trcppl_wavelength_min",
            ))
        with trcppl_c2:
            trcppl_wavelength_max = float(st.number_input(
                "Wavelength max (nm)", value=650.0, step=1.0, format="%.2f",
                key="trcppl_wavelength_max",
            ))
    elif preset == "TR CP-EL":
        uploaded_files = st.file_uploader(
            "Upload TR CP-EL TXT files", type=["txt", "tsv"], accept_multiple_files=True,
            help="Files are grouped by the prefix before the first underscore and ordered by an _P<number> tag.",
        )
    elif preset == "TRPL":
        trpl_fit_model = st.selectbox(
            "TRPL fit model",
            ["Monoexponential", "Biexponential", "Triexponential"],
            index=1,
            help=(
                "Fits exactly the selected model; there is no automatic fallback. "
                "For multi-exponential fits, components are reported in increasing lifetime order."
            ),
        )
        uploaded_files = st.file_uploader(
            "Upload TRPL CSV files", type=["csv"], accept_multiple_files=True,
            help="V9.2 convention: first 10 rows are skipped; first two columns are time and intensity.",
        )
    else:
        uploaded_files = None

    st.divider()
    plot_mode = st.radio("Plot mode", ["Single", "Stacked"], horizontal=True)


if uploaded_files is None:
    file_list = []
elif isinstance(uploaded_files, list):
    file_list = uploaded_files
else:
    file_list = [uploaded_files]


# =============================================================================
# Parse uploads
# =============================================================================

simple_datasets: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
table_frames: Dict[str, pd.DataFrame] = {}
el_spectrum_metadata: Dict[str, dict] = {}
trcpel_data: Dict[str, pd.DataFrame] = {}
trcppl_summary = pd.DataFrame()
trpl_processed: Dict[str, dict] = {}
pl_uvvis_overlay_data: Optional[Tuple[np.ndarray, np.ndarray]] = None
parse_errors: list[str] = []

try:
    if preset in ("UV-VIS", "UV-VIS (eV)") and file_list:
        simple_datasets.update(
            parse_uvvis(file_list[0].getvalue(), energy=(preset == "UV-VIS (eV)"))
        )
    elif preset == "Thickness":
        for f in file_list:
            try:
                parsed = parse_thickness(f.getvalue(), f.name)
                for name, values in parsed.items():
                    simple_datasets[_unique_name(name, simple_datasets)] = values
            except Exception as exc:
                parse_errors.append(str(exc))
    elif preset == "XRD":
        for f in file_list:
            try:
                simple_datasets.update(parse_xrd(f.getvalue(), f.name))
            except Exception as exc:
                parse_errors.append(str(exc))
    elif preset == "PL":
        for f in file_list:
            try:
                simple_datasets.update(parse_pl(f.getvalue(), f.name))
            except Exception as exc:
                parse_errors.append(str(exc))
        if pl_uvvis_file is not None:
            try:
                pl_uvvis_overlay_data = parse_pl_uvvis_overlay(
                    pl_uvvis_file.getvalue(), pl_uvvis_file.name
                )
            except Exception as exc:
                parse_errors.append(f"UV-Vis overlay: {exc}")
    elif preset == "CD" and file_list:
        simple_datasets = parse_cd_raw_files(file_list)
    elif preset == "CV":
        for f in file_list:
            try:
                simple_datasets.update(parse_cv(f.getvalue(), f.name))
            except Exception as exc:
                parse_errors.append(str(exc))
    elif preset == "FTIR":
        for f in file_list:
            try:
                parsed = parse_ftir(f.getvalue(), f.name)
                for name, values in parsed.items():
                    simple_datasets[_unique_name(name, simple_datasets)] = values
            except Exception as exc:
                parse_errors.append(str(exc))
    elif preset == "CP-EL":
        for f in file_list:
            try:
                name, x, y = parse_cpel_file(f.getvalue(), f.name)
                simple_datasets[_unique_name(name, simple_datasets)] = (x, y)
            except Exception as exc:
                parse_errors.append(str(exc))
    elif preset == "gEL" and file_list:
        try:
            simple_datasets = process_gel_files(file_list)
        except Exception as exc:
            parse_errors.append(str(exc))
    elif preset == "TR CP-PL" and file_list:
        try:
            simple_datasets, trcppl_summary = process_trcppl_files(
                file_list, trcppl_wavelength_min, trcppl_wavelength_max
            )
        except Exception as exc:
            parse_errors.append(str(exc))
    elif preset == "TR CP-EL" and file_list:
        try:
            trcpel_data = process_trcpel_files(file_list)
        except Exception as exc:
            parse_errors.append(str(exc))
    elif preset == "TRPL" and file_list:
        try:
            trpl_model_key = {
                "Monoexponential": "mono",
                "Biexponential": "bi",
                "Triexponential": "tri",
            }[trpl_fit_model]
            trpl_processed = process_trpl_files(file_list, model=trpl_model_key)
            simple_datasets = {
                name: (d["t"], d["I"]) for name, d in trpl_processed.items()
            }
        except Exception as exc:
            parse_errors.append(str(exc))
    elif preset == "EL" and file_list:
        table_frames = parse_el_tables(file_list, time_mode=False)
    elif preset == "EL Time" and file_list:
        table_frames = parse_el_tables(file_list, time_mode=True)
    elif preset == "CIE" and file_list:
        table_frames = parse_el_tables(file_list, time_mode=False)
    elif preset == "EIS" and file_list:
        table_frames = parse_eis_files(file_list)
    elif preset == "EL Spectrum Comparison" and file_list:
        comparison_samples, common_voltages, comparison_errors = parse_el_spectrum_comparison(file_list)
        parse_errors.extend(comparison_errors)
        if comparison_errors:
            parse_errors.append("Correct or remove invalid files before comparing spectra.")
        elif not common_voltages:
            parse_errors.append("No common measured voltage across the uploaded samples. Upload files with overlapping voltage steps.")
        else:
            with st.sidebar:
                comparison_signature = hashlib.md5(repr(common_voltages).encode("utf-8")).hexdigest()[:10]
                comparison_voltage = st.selectbox(
                    "Common voltage (V)", common_voltages,
                    index=min(range(len(common_voltages)), key=lambda i: abs(common_voltages[i] - 3.0)),
                    format_func=lambda v: f"{v:g} V", key=f"el_compare_voltage_{comparison_signature}",
                    help="Only voltages actually measured in every uploaded file are offered. No interpolation or nearest-voltage substitution.",
                )
            simple_datasets = {name: spectra[comparison_voltage] for name, spectra in comparison_samples.items()}
            st.caption(f"EL spectrum comparison at {comparison_voltage:g} V across {len(simple_datasets)} samples.")
    elif preset == "EL Spectrum" and spectrum_file is not None:
        simple_datasets, spectrum_labels = parse_el_spectrum(spectrum_file.getvalue())
        if spectrum_table_file is not None:
            try:
                el_spectrum_metadata = build_el_spectrum_metadata(
                    spectrum_table_file.getvalue(), spectrum_labels
                )
            except Exception as exc:
                parse_errors.append(f"EL Spectrum table metadata: {exc}")
except Exception as exc:
    parse_errors.append(str(exc))

for error in parse_errors:
    st.error(error)

if preset in TABLE_PRESETS or preset == "CIE":
    available_names = list(table_frames.keys())
elif preset == "TR CP-EL":
    available_names = list(trcpel_data.keys())
else:
    available_names = list(simple_datasets.keys())


# =============================================================================
# Tabs
# =============================================================================

ensure_misc_defaults()

general_tab, text_tab, limit_tab, misc_tab, background_tab = st.tabs(
    ["General", "Text", "Limit", "Misc", "Background"]
)

# Defaults shared across tabs.
selected: list[str] = []
styles: dict = {}
graph_title = ""
axis_x_choice = None
axis_y_choice = None
axis_y2_choice = "None"
el_time_decay = False
el_spectrum_x_mode = "Wavelength (nm)"
el_spectrum_normalize = False
el_spectrum_legend_metric = "Voltage (V)"
pl_uvvis_normalize = False
pl_normalize = False
pl_smooth = False
pl_smooth_window = 11
pl_smooth_poly = 2
pl_uvvis_overlay_label = "UV-Vis"
pl_uvvis_overlay_color = "#000000"
pl_uvvis_overlay_linestyle = "--"
cd_use_processed = False
gcd_abs_threshold = 0.0
cppl_column_settings: dict[str, tuple[int, int]] = {}
cppl_smooth = False
cppl_window = 11
cppl_poly = 2
cppl_global_normalize = False
gcppl_smooth = False
gcppl_window = 11
gcppl_poly = 2
ftir_to_trans = False
ftir_arb_units = False
hide_y_tick_labels = False
trcpel_mode = "2D"
trcpel_style_3d = "Surface"
trcpel_orientation = "Scan number first"
trcpel_scan_aspect, trcpel_wave_aspect, trcpel_z_aspect = 1.0, 1.0, 1.0
trcpel_reverse_scan = trcpel_reverse_wave = False
trcpel_surface_color = "Polarization blocks"
trcpel_block_labels = False
trcpel_repeats = 1
trcpel_first_polarization = "Unassigned"
trcpel_first_scan = None
trcpel_first_color = "#8965AC"
trcpel_second_color = "#C5B1DE"
trcpel_surface_opacity = 0.85
trcpel_surface_softness = 0.15
trcpel_show_legend = True
trcpel_zoom = 0.92
trcpel_normalize_3d = False
trcpel_elevation = 25
trcpel_azimuth = -60
trcpel_wavelength = 641.0
trcpel_normalize_2d = False
uv_smooth = False
uv_smooth_window = 11
uv_smooth_poly = 2
uv_zero_reference = False
uv_reference_wavelength = 800.0

with general_tab:
    # Preset-specific processing controls that determine which datasets exist.
    if preset in ("UV-VIS", "UV-VIS (eV)") and simple_datasets:
        st.subheader("UV–Vis Processing")
        raw_uv_datasets = simple_datasets.copy()
        energy_mode = preset == "UV-VIS (eV)"
        common_range = uvvis_common_wavelength_range(raw_uv_datasets, energy=energy_mode)

        pc1, pc2 = st.columns(2)
        with pc1:
            uv_smooth = st.checkbox(
                "Smooth UV-Vis data",
                value=False,
                key=f"uv_smooth_data_{preset}",
                help="Savitzky-Golay smoothing is applied to both the plotted spectrum and peak analysis.",
            )
        with pc2:
            uv_zero_reference = st.checkbox(
                "Set absorbance at reference wavelength to 0",
                value=False,
                key=f"uv_zero_reference_{preset}",
                help="After optional smoothing, subtracts the interpolated absorbance at the reference wavelength from the entire spectrum.",
            )

        sc1, sc2, sc3 = st.columns(3)
        with sc1:
            uv_smooth_window = int(st.number_input(
                "Smoothing window (points)",
                min_value=3,
                value=11,
                step=2,
                key=f"uv_smooth_window_{preset}",
                disabled=not uv_smooth,
                help="Savitzky-Golay window. It is automatically adjusted to a valid odd size when needed.",
            ))
        with sc2:
            uv_smooth_poly = int(st.number_input(
                "Smoothing polynomial order",
                min_value=1,
                value=2,
                step=1,
                key=f"uv_smooth_poly_{preset}",
                disabled=not uv_smooth,
            ))
        with sc3:
            if common_range is not None:
                common_lo, common_hi = common_range
                preferred_ref = 800.0 if common_lo <= 800.0 <= common_hi else common_hi
                uv_reference_wavelength = float(st.number_input(
                    "Reference wavelength (nm)",
                    min_value=float(common_lo),
                    max_value=float(common_hi),
                    value=float(preferred_ref),
                    step=1.0,
                    format="%.2f",
                    key=f"uv_reference_wavelength_{preset}",
                    disabled=not uv_zero_reference,
                    help="The processed absorbance at this wavelength is shifted to exactly 0 using linear interpolation.",
                ))
            else:
                uv_reference_wavelength = float(st.number_input(
                    "Reference wavelength (nm)",
                    value=800.0,
                    step=1.0,
                    format="%.2f",
                    key=f"uv_reference_wavelength_{preset}",
                    disabled=True,
                ))
                if uv_zero_reference:
                    st.warning("The uploaded UV-Vis datasets do not share a common wavelength range for baseline shifting.")

        processed_uv = {}
        for name, (x, y) in raw_uv_datasets.items():
            try:
                processed_uv[name] = process_uvvis_spectrum(
                    x, y,
                    energy=energy_mode,
                    smooth=uv_smooth,
                    smooth_window=uv_smooth_window,
                    smooth_poly=uv_smooth_poly,
                    zero_at_reference=uv_zero_reference,
                    reference_wavelength_nm=uv_reference_wavelength,
                )
            except Exception as exc:
                st.warning(f"{name}: UV-Vis processing failed ({exc}); using the unprocessed spectrum.")
                processed_uv[name] = (np.asarray(x, dtype=float), np.asarray(y, dtype=float))
        simple_datasets = processed_uv

        st.subheader("UV–Vis Peak Results")
        with st.expander("UV–Vis peak summary", expanded=True):
            if uv_smooth and uv_zero_reference:
                st.caption("Peak positions and absorbance values are calculated from the smoothed, baseline-shifted spectra shown in the plot.")
            elif uv_smooth:
                st.caption("Peak positions and absorbance values are calculated from the smoothed spectra shown in the plot.")
            elif uv_zero_reference:
                st.caption("Peak positions and absorbance values are calculated after the reference-wavelength baseline shift shown in the plot.")
            else:
                st.caption("Peak positions and absorbance values are calculated from the plotted UV-Vis spectra.")

            # Peak-search window is always entered in wavelength (nm), even for
            # the eV display preset. This keeps the control intuitive and makes
            # it easy to isolate the excitonic/visible region.
            wl_values = []
            for _x, _y in simple_datasets.values():
                _x = np.asarray(_x, dtype=float)
                _x = _x[np.isfinite(_x) & (_x > 0)]
                if _x.size:
                    if preset == "UV-VIS (eV)":
                        wl_values.extend((1240.0 / _x).tolist())
                    else:
                        wl_values.extend(_x.tolist())
            if wl_values:
                wl_data_min = float(np.nanmin(wl_values))
                wl_data_max = float(np.nanmax(wl_values))
            else:
                wl_data_min, wl_data_max = 200.0, 1000.0

            rc1, rc2 = st.columns(2)
            with rc1:
                uv_peak_wl_min = st.number_input(
                    "Peak-search wavelength min (nm)",
                    value=wl_data_min,
                    step=10.0,
                    format="%.2f",
                    key=f"uv_peak_wl_min_{preset}",
                    help="Only peaks at or above this wavelength are included in the table. The plotted spectrum is unchanged.",
                )
            with rc2:
                uv_peak_wl_max = st.number_input(
                    "Peak-search wavelength max (nm)",
                    value=wl_data_max,
                    step=10.0,
                    format="%.2f",
                    key=f"uv_peak_wl_max_{preset}",
                    help="Only peaks at or below this wavelength are included in the table. The plotted spectrum is unchanged.",
                )

            pc1, pc2 = st.columns(2)
            with pc1:
                uv_peak_prominence = st.number_input(
                    "Minimum prominence",
                    min_value=0.0,
                    value=0.0,
                    step=0.0001,
                    format="%.6f",
                    key=f"uv_peak_prominence_{preset}",
                    help="0 detects every local maximum. Increase this to reject small residual noise peaks.",
                )
            with pc2:
                uv_peak_separation = st.number_input(
                    "Minimum peak separation",
                    min_value=0.0,
                    value=3.0,
                    step=1.0,
                    format="%.3f",
                    key=f"uv_peak_separation_{preset}",
                    help="Minimum separation between reported peaks, in nm for UV-VIS or eV for UV-VIS (eV).",
                )

            rows = []
            for name, (x, y) in simple_datasets.items():
                try:
                    if float(uv_peak_wl_max) <= float(uv_peak_wl_min):
                        raise ValueError("Peak-search wavelength max must be larger than min.")

                    if preset == "UV-VIS (eV)":
                        # Energy decreases with wavelength, so wavelength limits
                        # reverse when converted to the eV x-axis.
                        search_min_x = 1240.0 / float(uv_peak_wl_max)
                        search_max_x = 1240.0 / float(uv_peak_wl_min)
                    else:
                        search_min_x = float(uv_peak_wl_min)
                        search_max_x = float(uv_peak_wl_max)

                    peak_rows = analyze_uvvis_peaks(
                        x, y,
                        energy=(preset == "UV-VIS (eV)"),
                        prominence=float(uv_peak_prominence),
                        min_separation_x=float(uv_peak_separation),
                        smooth_window=1,
                        search_min_x=search_min_x,
                        search_max_x=search_max_x,
                    )
                    if not peak_rows:
                        st.warning(f"{name}: no peaks detected with the current settings.")
                    for peak_row in peak_rows:
                        rows.append({"Dataset": name, **peak_row})
                except Exception as exc:
                    st.warning(f"{name}: {exc}")
            if rows:
                uv_metrics_df = pd.DataFrame(rows)
                numeric_cols = [c for c in uv_metrics_df.columns if c != "Dataset"]
                uv_metrics_df[numeric_cols] = uv_metrics_df[numeric_cols].round(4)
                st.dataframe(uv_metrics_df, hide_index=True, use_container_width=True)
            st.caption(
                "A peak is a local maximum. The wavelength window limits where peaks are searched; "
                "prominence/separation suppress residual noise maxima. Any enabled smoothing or baseline shift "
                "is already included in both the plotted data and the table values."
            )
        available_names = list(simple_datasets.keys())

    elif preset == "PL" and simple_datasets:
        st.subheader("PL Spectrum Results")
        with st.expander("PL peak & FWHM summary", expanded=True):
            rows = []
            for name, (x, y) in simple_datasets.items():
                try:
                    row = {"Dataset": name}
                    row.update(analyze_pl_spectrum(x, y))
                    rows.append(row)
                except Exception as exc:
                    st.warning(f"{name}: {exc}")
            if rows:
                pl_metrics_df = pd.DataFrame(rows)
                numeric_cols = [c for c in pl_metrics_df.columns if c != "Dataset"]
                pl_metrics_df[numeric_cols] = pl_metrics_df[numeric_cols].round(3)
                st.dataframe(pl_metrics_df, hide_index=True, use_container_width=True)
            st.caption(
                "Half-max crossings are the crossings nearest the PL peak and are linearly interpolated "
                "between adjacent wavelength points. FWHM = right crossing − left crossing."
            )

        st.subheader("PL Display Options")
        c1, c2, c3 = st.columns(3)
        with c1:
            pl_smooth = st.checkbox(
                "Smooth PL spectra", value=False, key="pl_smooth",
                help="Savitzky-Golay smoothing for display only, before normalization. Peak/FWHM results remain based on raw data.",
            )
        with c2:
            pl_smooth_window = int(st.number_input(
                "Smoothing window (points)", min_value=3, value=11, step=2,
                key="pl_smooth_window", disabled=not pl_smooth,
                help="Automatically adjusted to a valid odd window for each spectrum.",
            ))
        with c3:
            pl_smooth_poly = int(st.number_input(
                "Polynomial order", min_value=1, max_value=5, value=2, step=1,
                key="pl_smooth_poly", disabled=not pl_smooth,
            ))
        if pl_smooth:
            st.caption("Smoothing affects the plotted PL traces only; peak and FWHM results above use the original data.")
        pl_normalize = st.checkbox(
            "Normalize each PL spectrum to its own maximum",
            value=False,
            key="pl_normalize_spectra",
            help=(
                "Normalizes each selected PL trace independently to a peak value of 1 for plotting only. "
                "The PL peak/FWHM summary above continues to use the original unnormalized data."
            ),
        )

        if pl_uvvis_file is not None:
            st.subheader("PL + UV-Vis overlay")
            if pl_uvvis_overlay_data is not None:
                st.caption(
                    f"Loaded {pl_uvvis_file.name}: using 1-indexed columns 3 and 4 as wavelength/absorbance; "
                    "columns 1 and 2 are ignored."
                )
                pl_uvvis_normalize = st.checkbox(
                    "Normalize PL and UV-Vis to their own maxima",
                    value=True,
                    help=(
                        "When enabled, all selected PL traces and the UV-Vis overlay are independently "
                        "scaled to a maximum of 1 and share the left y-axis. When disabled, PL stays in "
                        "counts and UV-Vis is plotted on a right-hand absorbance axis."
                    ),
                )
                c_uv1, c_uv2, c_uv3 = st.columns(3)
                with c_uv1:
                    pl_uvvis_overlay_label = st.text_input(
                        "UV-Vis legend name", value="UV-Vis", key="pl_uvvis_overlay_label"
                    )
                with c_uv2:
                    pl_uvvis_overlay_color = st.color_picker(
                        "UV-Vis line color", "#000000", key="pl_uvvis_overlay_color"
                    )
                with c_uv3:
                    pl_uvvis_overlay_linestyle = st.selectbox(
                        "UV-Vis line style", ["--", "-", ":", "-."], index=0,
                        key="pl_uvvis_overlay_linestyle",
                    )
            else:
                st.warning("The optional UV-Vis overlay file could not be parsed; see the error above.")
        available_names = list(simple_datasets.keys())

    elif preset == "CD" and file_list:
        cd_use_processed = st.checkbox(
            "Process CD: average each two-scan pair and subtract bkg.csv",
            value=False,
            help="Matches the desktop Process behavior. Raw individual traces remain available when unchecked.",
        )
        if cd_use_processed:
            try:
                simple_datasets = process_cd_files(file_list, identifier_mode=False)
            except Exception as exc:
                simple_datasets = {}
                st.error(f"CD processing: {exc}")
        else:
            simple_datasets = parse_cd_raw_files(file_list)
        available_names = list(simple_datasets.keys())

    elif preset == "gCD" and file_list:
        gcd_abs_threshold = st.number_input(
            "Absorbance threshold",
            min_value=0.0,
            value=0.0,
            step=0.001,
            format="%.4f",
            help="V9.2 sets gCD to 0 wherever absorbance is below this threshold.",
        )
        try:
            simple_datasets = process_gcd_files(file_list, gcd_abs_threshold)
        except Exception as exc:
            simple_datasets = {}
            st.error(f"gCD processing: {exc}")
        available_names = list(simple_datasets.keys())

    elif preset in {"CP-PL", "gCPPL"} and file_list:
        st.subheader("CP-PL column mapping")
        st.caption("Column numbers are 1-based, matching V9.2. Defaults: X = 1, Y = 2.")
        map_cols = st.columns(2)
        for i, f in enumerate(file_list):
            with map_cols[i % 2].expander(clean_dataset_filename(f.name), expanded=False):
                c1, c2 = st.columns(2)
                with c1:
                    xcol = int(st.number_input(
                        "X column", min_value=1, value=1, step=1,
                        key=f"cppl_xcol_{preset}_{f.name}",
                    ))
                with c2:
                    ycol = int(st.number_input(
                        "Y column", min_value=1, value=2, step=1,
                        key=f"cppl_ycol_{preset}_{f.name}",
                    ))
                cppl_column_settings[f.name] = (xcol, ycol)

        if preset == "CP-PL":
            c1, c2, c3 = st.columns(3)
            with c1:
                cppl_smooth = st.checkbox(
                    "Smooth CP-PL",
                    value=False,
                    key="cppl_smooth",
                    help="Apply Savitzky-Golay smoothing to the plotted CP-PL spectra.",
                )
            with c2:
                cppl_window = int(st.number_input(
                    "Window length",
                    min_value=3,
                    value=11,
                    step=2,
                    key="cppl_smooth_window",
                    disabled=not cppl_smooth,
                    help="Savitzky-Golay window; automatically adjusted to a valid odd value when needed.",
                ))
            with c3:
                cppl_poly = int(st.number_input(
                    "Polynomial order",
                    min_value=1,
                    value=2,
                    step=1,
                    key="cppl_smooth_poly",
                    disabled=not cppl_smooth,
                ))

            cppl_global_normalize = st.checkbox(
                "Normalize CP-PL using one global maximum",
                value=False,
                key="cppl_global_normalize",
                help=(
                    "Find the highest intensity point across all selected CP-PL datasets "
                    "after smoothing, set that value to 1, and divide every dataset by "
                    "the same scale factor so relative intensities are preserved."
                ),
            )

            simple_datasets = {}
            for f in file_list:
                try:
                    xcol, ycol = cppl_column_settings.get(f.name, (1, 2))
                    x, y = parse_cppl_file(f.getvalue(), f.name, xcol, ycol)
                    name = _unique_name(clean_dataset_filename(f.name), simple_datasets)
                    simple_datasets[name] = (x, y)
                except Exception as exc:
                    st.error(str(exc))
        else:
            c1, c2, c3 = st.columns(3)
            with c1:
                gcppl_smooth = st.checkbox("Smooth gCPPL", value=False)
            with c2:
                gcppl_window = int(st.number_input(
                    "Window length", min_value=3, value=11, step=2,
                    help="Savitzky–Golay window; adjusted to a valid odd value when needed.",
                ))
            with c3:
                gcppl_poly = int(st.number_input(
                    "Polynomial order", min_value=1, value=2, step=1,
                ))
            try:
                simple_datasets = process_gcppl_files(file_list, cppl_column_settings)
            except Exception as exc:
                simple_datasets = {}
                st.error(f"gCPPL processing: {exc}")
        available_names = list(simple_datasets.keys())

    elif preset == "FTIR" and file_list:
        c1, c2 = st.columns(2)
        with c1:
            ftir_to_trans = st.checkbox(
                "Convert Absorbance → Transmission (T = 10⁻ᴬ)", value=False
            )
        with c2:
            ftir_arb_units = st.checkbox(
                "Arbitrary units (normalize + hide y numbers)", value=False
            )
        available_names = list(simple_datasets.keys())

    elif preset == "TR CP-PL" and not trcppl_summary.empty:
        st.subheader("TR CP–PL Integration")
        st.caption(
            f"Each point is the sum of all intensity-count entries from "
            f"{trcppl_wavelength_min:g} to {trcppl_wavelength_max:g} nm. "
            "Scan order comes from the number after the first space in each filename."
        )
        with st.expander("TR CP–PL integration summary", expanded=False):
            st.dataframe(trcppl_summary, hide_index=True, use_container_width=True)
        available_names = list(simple_datasets.keys())

    elif preset == "TR CP-EL" and trcpel_data:
        st.subheader("TR CP–EL Options")
        c1, c2, c3 = st.columns(3)
        with c1:
            trcpel_mode = st.radio(
                "Plot type", ["2D", "3D"], index=1, horizontal=True,
                help="2D plots summed intensity within ±5 nm of the peak wavelength vs scan number; 3D plots scan × wavelength × intensity.",
            )
        with c2:
            trcpel_wavelength = float(st.number_input(
                "Peak wavelength for 2D integration (nm)", value=641.0, step=1.0,
                disabled=(trcpel_mode != "2D"),
            ))
        with c3:
            trcpel_normalize_2d = st.checkbox(
                "Normalize each 2D trace to max = 1", value=False,
                disabled=(trcpel_mode != "2D"),
            )
        if trcpel_mode == "3D":
            c4, c5, c6, c7 = st.columns(4)
            with c4:
                trcpel_style_3d = st.selectbox("3D style", ["Surface", "Waterfall"])
            with c5:
                trcpel_normalize_3d = st.checkbox("Normalize all scans to one maximum", value=False)
            with c6:
                trcpel_elevation = st.slider("Elevation", 5, 60, 25)
            with c7:
                trcpel_azimuth = st.slider("Azimuth", -180, 180, -60)
            trcpel_zoom = st.slider("3D display zoom", 0.7, 1.4, 0.9, 0.05,
                                    help="Changes visual size only, not data limits. Reduce if labels are clipped.")
            trcpel_orientation = st.selectbox("Axis orientation", ["Scan number first", "Wavelength first"])
            if trcpel_style_3d == "Surface":
                trcpel_surface_color = st.selectbox("Surface colors", ["Polarization blocks", "Scan progression", "Intensity"])
                sc1, sc2 = st.columns(2)
                with sc1:
                    trcpel_surface_opacity = st.slider("Surface opacity", 0.25, 1.0, 0.85, 0.05, help="1 = opaque. Lower values reveal the rear surface; overlaps may look darker.")
                with sc2:
                    trcpel_surface_softness = st.slider("Surface color softness", 0.0, 0.75, 0.15, 0.05, help="Blends colors toward white without changing opacity or data.")
            with st.expander("3D proportions and direction", expanded=False):
                ac1,ac2,ac3 = st.columns(3)
                with ac1: trcpel_scan_aspect = st.slider("Scan axis length", .5, 3.0, 1.0, .05)
                with ac2: trcpel_wave_aspect = st.slider("Wavelength axis length", .5, 3.0, 1.0, .05)
                with ac3: trcpel_z_aspect = st.slider("Intensity axis length", .5, 3.0, 1.0, .05)
                trcpel_reverse_scan = st.checkbox("Reverse scan direction")
                trcpel_reverse_wave = st.checkbox("Reverse wavelength direction")
            trcpel_block_labels = st.checkbox("Label polarization blocks above peaks", value=False)
            if True:  # Both surface and waterfall use acquisition blocks.
                r1, r2, r3 = st.columns(3)
                with r1:
                    trcpel_repeats = int(st.number_input("Repeats per angle", min_value=1, max_value=1000, value=1, step=1))
                with r2:
                    trcpel_first_polarization = st.selectbox("First polarization block", ["Unassigned", "LCP", "RCP"])
                with r3:
                    trcpel_show_legend = st.checkbox("Polarization legend", value=True)
                origin_text = st.text_input("First block scan number (optional)", value="", help="Blank = first uploaded scan. Set the actual starting scan number if early scans are missing. Cropping does not change the grouping.")
                if origin_text.strip():
                    try:
                        trcpel_first_scan = int(origin_text)
                    except ValueError:
                        st.error("First block scan number must be an integer.")
                        st.stop()
                c8,c9 = st.columns(2)
                with c8: trcpel_first_color = st.color_picker("First block color", "#8965AC")
                with c9: trcpel_second_color = st.color_picker("Second block color", "#C5B1DE")
                st.caption("Polarization colors alternate in blocks of the selected repeat count, based on the original scan numbers. Assign LCP/RCP only when the acquisition sequence is known.")
            st.caption("No smoothing. X limits = scan number; Y limits = wavelength (nm); Z limits = intensity. Waterfall curves are clipped to the displayed Z window; surface points outside it are masked. Polarization color boundaries are placed halfway between scans using display-only linear interpolation. Display zoom does not change the data.")
        available_names = list(trcpel_data.keys())

    elif preset == "TRPL" and trpl_processed:
        st.subheader("TRPL Fit Results")
        st.caption(f"Selected fit model: **{trpl_fit_model}**")
        with st.expander("TRPL fit summary", expanded=True):
            rows = []
            for name, d in trpl_processed.items():
                params = d.get("params", {})
                row = {
                    "Dataset": name,
                    "Model": {"mono": "Monoexponential", "bi": "Biexponential", "tri": "Triexponential"}.get(params.get("model", ""), params.get("model", "")),
                    "A1": params.get("A1", np.nan),
                    "τ1 (ns)": params.get("tau1", np.nan),
                    "A2": params.get("A2", np.nan),
                    "τ2 (ns)": params.get("tau2", np.nan),
                    "A3": params.get("A3", np.nan),
                    "τ3 (ns)": params.get("tau3", np.nan),
                    "τavg — intensity-weighted fit (ns)": d.get("tau_avg_fit", np.nan),
                    "τavg — measured-decay integral (ns)": d.get("tau_avg_int", np.nan),
                }
                rows.append(row)

            summary_df = pd.DataFrame(rows)
            # Hide unused component columns for the explicitly selected model.
            if trpl_fit_model == "Monoexponential":
                summary_df = summary_df.drop(columns=["A2", "τ2 (ns)", "A3", "τ3 (ns)"])
            elif trpl_fit_model == "Biexponential":
                summary_df = summary_df.drop(columns=["A3", "τ3 (ns)"])
            st.dataframe(summary_df, hide_index=True, use_container_width=True)

            amp_text = {
                "Monoexponential": "A1 is the fitted amplitude for the normalized TRPL decay.",
                "Biexponential": "A1 and A2 are fitted amplitudes for the normalized TRPL decay.",
                "Triexponential": "A1, A2, and A3 are fitted amplitudes for the normalized TRPL decay.",
            }[trpl_fit_model]
            st.caption(amp_text + " Multi-exponential components are sorted so τ1 < τ2 < τ3.")

            with st.expander("TRPL equations", expanded=False):
                if trpl_fit_model == "Monoexponential":
                    st.markdown("**Monoexponential decay model**")
                    st.latex(r"I(t)=A_1e^{-t/\tau_1}+C")
                    st.markdown("**τavg — intensity-weighted fit**")
                    st.latex(r"\bar{\tau}_{\mathrm{fit}}=\tau_1")
                    ideal_text = "For an ideal monoexponential integrated from 0 to ∞, the integral lifetime is also τ1."
                elif trpl_fit_model == "Biexponential":
                    st.markdown("**Biexponential decay model**")
                    st.latex(r"I(t)=A_1e^{-t/\tau_1}+A_2e^{-t/\tau_2}+C")
                    st.markdown("**τavg — intensity-weighted fit**")
                    st.latex(r"\bar{\tau}_{\mathrm{fit}}=\frac{A_1\tau_1^2+A_2\tau_2^2}{A_1\tau_1+A_2\tau_2}")
                    ideal_text = "For an ideal biexponential integrated from 0 to ∞, the integral lifetime reduces to (A1τ1 + A2τ2) / (A1 + A2)."
                else:
                    st.markdown("**Triexponential decay model**")
                    st.latex(r"I(t)=A_1e^{-t/\tau_1}+A_2e^{-t/\tau_2}+A_3e^{-t/\tau_3}+C")
                    st.markdown("**τavg — intensity-weighted fit**")
                    st.latex(r"\bar{\tau}_{\mathrm{fit}}=\frac{A_1\tau_1^2+A_2\tau_2^2+A_3\tau_3^2}{A_1\tau_1+A_2\tau_2+A_3\tau_3}")
                    ideal_text = "For an ideal triexponential integrated from 0 to ∞, the integral lifetime reduces to (A1τ1 + A2τ2 + A3τ3) / (A1 + A2 + A3)."

                st.markdown("**τavg — measured-decay integral**")
                st.latex(r"\bar{\tau}_{\mathrm{int}}=\frac{\int [I(t)-C]\,dt}{I(0)-C}")
                st.caption(
                    ideal_text + " The app calculates the measured-decay integral lifetime numerically from the baseline-corrected measured decay."
                )
        available_names = list(simple_datasets.keys())

    # Re-evaluate names after any processing above.
    if preset in TABLE_PRESETS or preset == "CIE":
        available_names = list(table_frames.keys())
    elif preset == "TR CP-EL":
        available_names = list(trcpel_data.keys())
    elif preset not in {"CD", "gCD", "CP-PL", "gCPPL"}:
        available_names = list(simple_datasets.keys())

    if not available_names:
        st.info("Choose a preset and upload compatible files to begin.")
    else:
        dataset_key_suffix = "processed" if preset == "CD" and cd_use_processed else "default"
        dataset_signature = hashlib.md5("|".join(map(str, available_names)).encode("utf-8")).hexdigest()[:10]
        dataset_select_key = f"datasets_{preset}_{dataset_key_suffix}_{dataset_signature}"

        if preset == "EL Spectrum" and available_names:
            st.subheader("EL Spectrum Quick Selection")
            qc1, qc2, qc3, qc4 = st.columns([1.1, 1.1, 1.1, 1.3])
            with qc1:
                elspec_auto_start = float(st.number_input(
                    "Start voltage (V)", value=2.5, step=0.1, format="%.3f",
                    help="First voltage to include in the built-in EL Spectrum quick selection.",
                ))
            with qc2:
                elspec_auto_step = float(st.number_input(
                    "Voltage step (V)", value=0.1, step=0.1, format="%.3f",
                    help="Voltage increment between successive selected spectra.",
                ))
            with qc3:
                elspec_auto_palette = st.selectbox(
                    "Color palette", list(EL_SPECTRUM_AUTO_PALETTES.keys()), index=0,
                    help="Applies the six shades from lightest to darkest as voltage increases.",
                )
            with qc4:
                st.write("")
                apply_elspec_auto = st.button(
                    "Apply 6-voltage preset",
                    use_container_width=True,
                    help="Select the start voltage plus five additional spectra with the same voltage step, then assign palette colors automatically.",
                )
            if apply_elspec_auto:
                auto_selected = pick_el_spectrum_auto_selection(
                    available_names,
                    start_voltage=elspec_auto_start,
                    step_voltage=elspec_auto_step,
                    count=6,
                )
                if auto_selected:
                    st.session_state[dataset_select_key] = auto_selected
                    palette_names = EL_SPECTRUM_AUTO_PALETTES[elspec_auto_palette]
                    for idx_auto, dataset_name in enumerate(auto_selected[:6]):
                        st.session_state[f"palette_named_{preset}_{dataset_name}"] = palette_names[idx_auto]
                else:
                    st.warning("No EL Spectrum labels with numeric voltages were found for the quick selection.")

        selected = st.multiselect(
            "Datasets", available_names, default=available_names,
            key=dataset_select_key,
        )
        if preset == "TR CP-EL" and trcpel_mode == "3D" and len(selected) > 1:
            st.caption("3D mode plots the first selected merged dataset only. Select one sample for each export.")

        if preset == "EL":
            st.subheader("EL Axis Selector")
            c1, c2, c3 = st.columns(3)
            with c1:
                axis_x_choice = st.selectbox("X Axis", EL_LABELS, index=0, key="el_x_axis")
            with c2:
                axis_y_choice = st.selectbox(
                    "Y Axis", EL_LABELS, index=EL_LABELS.index("L (cd/m²)"), key="el_y_axis"
                )
            with c3:
                axis_y2_choice = st.selectbox(
                    "Y2 Axis", ["None"] + EL_LABELS, index=0, key="el_y2_axis"
                )

        elif preset == "EL Time":
            st.subheader("EL Time Axis Selector")
            c1, c2, c3 = st.columns(3)
            with c1:
                axis_x_choice = st.selectbox(
                    "X Axis", EL_TIME_LABELS, index=EL_TIME_LABELS.index("Time (s)"), key="elt_x_axis"
                )
            with c2:
                axis_y_choice = st.selectbox(
                    "Y Axis", EL_TIME_LABELS, index=EL_TIME_LABELS.index("L (cd/m²)"), key="elt_y_axis"
                )
            with c3:
                axis_y2_choice = st.selectbox(
                    "Y2 Axis", ["None"] + EL_TIME_LABELS, index=0, key="elt_y2_axis"
                )
            el_time_decay = st.checkbox(
                "Decay ratio (%)", value=False,
                help="Normalizes each selected Y trace to its first finite value × 100, matching V9.2.",
            )

        elif preset == "EIS":
            st.subheader("EIS Axis Selector")
            c1, c2, c3 = st.columns(3)
            with c1:
                axis_x_choice = st.selectbox(
                    "X Axis", EIS_LABELS, index=EIS_LABELS.index("Z' (Ω)"), key="eis_x_axis"
                )
            with c2:
                axis_y_choice = st.selectbox(
                    "Y Axis", EIS_LABELS, index=EIS_LABELS.index("-Z'' (Ω)"), key="eis_y_axis"
                )
            with c3:
                axis_y2_choice = st.selectbox(
                    "Y2 Axis", ["None"] + EIS_LABELS, index=0, key="eis_y2_axis"
                )

        elif preset == "EL Spectrum Comparison":
            st.subheader("EL Spectrum Comparison Options")
            c1, c2 = st.columns(2)
            with c1:
                el_spectrum_x_mode = st.selectbox("X-axis", ["Wavelength (nm)", "Energy (eV)"], index=0, key="el_compare_x_mode")
            with c2:
                el_spectrum_normalize = st.checkbox("Normalize each EL spectrum to its own peak", value=True, key="el_compare_normalize")
            st.caption("One measured voltage for all samples. Legend names identify samples, not voltages.")
        elif preset == "EL Spectrum":
            st.subheader("EL Spectrum Options")
            c1, c2, c3 = st.columns(3)
            with c1:
                el_spectrum_legend_metric = st.selectbox(
                    "Legend value",
                    ["Voltage (V)", "Current (mA)", "J (mA/cm²)", "L (cd/m²)"],
                    index=0,
                )
            with c2:
                el_spectrum_x_mode = st.selectbox(
                    "X-axis", ["Wavelength (nm)", "Energy (eV)"], index=0
                )
            with c3:
                el_spectrum_normalize = st.checkbox("Normalize EL intensity", value=False)
            st.caption("Optional quick selection: choose a start voltage, step voltage, and one six-shade palette, then click 'Apply 6-voltage preset'. Manual dataset selection and color editing still work normally.")
            if el_spectrum_legend_metric != "Voltage (V)" and not el_spectrum_metadata:
                st.warning("Upload the matching EL table file to convert legend values to Current, J, or L.")

        # Title default mirrors V9.2's last selected filename behavior, but only
        # auto-updates on a new upload if the user has not manually customized it.
        if preset == "EL Spectrum" and spectrum_file is not None:
            default_title = clean_dataset_filename(spectrum_file.name)
        elif preset == "EL Spectrum Comparison":
            default_title = f"EL spectra at {comparison_voltage:g} V"
        elif file_list:
            default_title = clean_dataset_filename(file_list[-1].name)
        else:
            default_title = ""

        title_key = f"graph_title_{preset}"
        source_key = f"graph_title_auto_source_{preset}"
        previous_source = st.session_state.get(source_key, None)
        current_title = st.session_state.get(title_key, None)
        if current_title is None:
            st.session_state[title_key] = default_title
        elif previous_source != default_title and (not current_title or current_title == previous_source):
            st.session_state[title_key] = default_title
        st.session_state[source_key] = default_title

        title_col, reset_col = st.columns([5, 1])
        with reset_col:
            if st.button("Use filename", key=f"title_filename_{preset}", use_container_width=True):
                st.session_state[title_key] = default_title
        with title_col:
            graph_title = st.text_input("Graph title", key=title_key)

        # Exact V9.2 palette, labeled so no hex memorization is needed.
        st.subheader("Line style & color")
        with st.expander("PYRL color palette reference", expanded=False):
            palette_groups = [
                ("Core", PALETTE_CHOICES[0:6]),
                ("Blues", PALETTE_CHOICES[6:12]),
                ("Warm", PALETTE_CHOICES[12:18]),
                ("Greens", PALETTE_CHOICES[18:24]),
                ("Magentas", PALETTE_CHOICES[24:30]),
                ("Manuscript", MANUSCRIPT_COLORS),
            ]
            guide_parts = [
                '<div style="display:flex;gap:14px;flex-wrap:wrap;align-items:flex-start;'
                'margin:2px 0 6px 0;width:100%">'
            ]
            for group_name, group in palette_groups:
                guide_parts.append(
                    '<div style="flex:1 1 160px;min-width:150px">'
                    f'<div style="font-size:0.82rem;font-weight:600;margin:0 0 4px 0">{group_name}</div>'
                    '<div style="display:grid;grid-template-columns:repeat(6,minmax(20px,1fr));gap:4px">'
                )
                for idx, (label, hex_value) in enumerate(group, start=1):
                    short_label = label.replace("Core — ", "") if group_name == "Core" else str(idx)
                    guide_parts.append(
                        f'<div title="{label}" style="text-align:center;min-width:0">'
                        f'<div style="height:22px;background:{hex_value};border:1px solid #999;border-radius:3px"></div>'
                        f'<div style="font-size:0.60rem;color:#666;white-space:nowrap;overflow:hidden;'
                        f'text-overflow:ellipsis;margin-top:1px">{short_label}</div></div>'
                    )
                guide_parts.append('</div></div>')
            guide_parts.append('</div>')
            st.markdown("".join(guide_parts), unsafe_allow_html=True)
            st.caption("Datasets are automatically assigned sequential colors. Choose colors by name; hex codes stay hidden unless you use Custom.")

        st.caption("Datasets receive stable sequential PYRL colors. Open the palette reference only when you need it.")

        if selected:
            manuscript_sets = {
                "Pristine + 1.0 / 1.5 / 2.0": [0, 2, 3, 4],
                "Pristine + 0.5 / 1.0 / 1.5 / 2.0": [0, 1, 2, 3, 4],
                "Pristine + TFE + 1.0 / 1.5 / 2.0": [0, 5, 2, 3, 4],
                "Electron side / Hole side": [6, 7],
            }
            scheme = st.selectbox("Manuscript palette", list(manuscript_sets), key=f"manuscript_scheme_{preset}")
            indices = manuscript_sets[scheme]
            st.caption("Applies in the displayed dataset order: " + " → ".join(selected))
            if st.button("Apply manuscript palette", key=f"apply_manuscript_{preset}", disabled=len(selected) != len(indices)):
                for dataset, idx in zip(selected, indices):
                    st.session_state[f"palette_named_{preset}_{dataset}"] = MANUSCRIPT_COLORS[idx][0]
            if len(selected) != len(indices):
                st.caption(f"This palette requires {len(indices)} selected datasets. Individual manuscript colors are also available below.")
            cols = st.columns(2)
            palette_labels = [name for name, _ in PALETTE_CHOICES]
            for i, name in enumerate(selected):
                try:
                    palette_index = available_names.index(name)
                except ValueError:
                    palette_index = i
                default_color = PRESET_COLORS[palette_index % len(PRESET_COLORS)]
                default_palette_name = PALETTE_HEX_TO_NAME[default_color.lower()]
                with cols[i % 2].expander(name, expanded=False):
                    legend_label = st.text_input(
                        "Legend name",
                        value=name,
                        key=f"legend_label_{preset}_{name}",
                        help="Changes only the displayed legend text; the underlying dataset/file name is unchanged.",
                    )
                    palette_choice = st.selectbox(
                        "Preset color", palette_labels + ["Custom…"],
                        index=palette_labels.index(default_palette_name),
                        key=f"palette_named_{preset}_{name}",
                    )
                    if palette_choice == "Custom…":
                        line_color = st.color_picker(
                            "Custom line color", default_color,
                            key=f"line_color_{preset}_{name}",
                        )
                    else:
                        line_color = PALETTE_NAME_TO_HEX[palette_choice]
                        st.markdown(
                            f'<div style="height:20px;width:100%;background:{line_color};border:1px solid #aaa;'
                            'border-radius:3px"></div>', unsafe_allow_html=True,
                        )
                    line_style = st.selectbox(
                        "Line style", ["-", "--", ":", "-."], index=0,
                        key=f"line_style_{preset}_{name}",
                    )
                    marker = st.selectbox(
                        "Marker", ["None", "o", "s", "^", "v", "D", "x", "+"], index=0,
                        key=f"marker_{preset}_{name}",
                    )
                    marker_follow = st.checkbox(
                        "Marker color follows line", value=True,
                        key=f"marker_follow_{preset}_{name}",
                    )
                    marker_color = line_color if marker_follow else st.color_picker(
                        "Marker color", line_color, key=f"marker_color_{preset}_{name}"
                    )
                    styles[name] = {
                        "legend_label": legend_label.strip() if legend_label.strip() else name,
                        "line_color": line_color,
                        "line_style": line_style,
                        "marker": marker,
                        "marker_color": marker_color,
                    }

with text_tab:
    custom_text = st.text_input("Custom text", value="")
    text_fontsize = st.number_input("Font size", min_value=8, max_value=36, step=1, key="custom_text_fontsize")
    text_x = st.slider("Horizontal position", 0.0, 1.0, 0.5, 0.01)
    text_y = st.slider(
        "Vertical position", 0.0, 1.0, 0.5, 0.01,
        help="Uses the same top-to-bottom convention as your Tkinter text canvas.",
    )

with limit_tab:
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        x_min_text = st.text_input("X Min", value="")
        x_max_text = st.text_input("X Max", value="")
    with c2:
        y_min_text = st.text_input("Y Min", value="")
        y_max_text = st.text_input("Y Max", value="")
    with c3:
        y2_min_text = st.text_input("Y2 Min", value="")
        y2_max_text = st.text_input("Y2 Max", value="")
    with c4:
        z_min_text = st.text_input("Z Min", value="", help="Used by 3D TR CP–EL.")
        z_max_text = st.text_input("Z Max", value="", help="Used by 3D TR CP–EL.")

with misc_tab:
    st.subheader("Style presets")
    pc1, pc2, pc3 = st.columns(3)
    with pc1:
        st.button("Default / Manuscript master", use_container_width=True, on_click=apply_default_plot_style)
    with pc2:
        st.button("ACS multi-panel", use_container_width=True, on_click=apply_acs_multipanel_preset)
    with pc3:
        st.button("Manuscript narrow (3.5 × 5.5 in)", use_container_width=True, on_click=apply_narrow_manuscript_style)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        x_scale = st.selectbox("X-axis scale", ["linear", "log"], key="misc_x_scale")
        x_format = st.selectbox(
            "X-axis format", ["number", "scientific", "engineering", "percent"], key="misc_x_format"
        )
        x_minor_tick_length = st.number_input(
            "Minor tick length X (pt)", 0.0, 10.0, key="misc_x_minor_tick_length", step=0.05, format="%.2f"
        )
        x_minor_tick_width = st.number_input(
            "Minor tick width X (pt)", 0.0, 3.0, key="misc_x_minor_tick_width", step=0.025, format="%.3f"
        )
        border_thickness = st.number_input("Border thickness", 0.1, 5.0, key="misc_border_thickness", step=0.05, format="%.2f")
    with c2:
        y_scale = st.selectbox("Y1-axis scale", ["linear", "log"], key="misc_y_scale")
        y_format = st.selectbox(
            "Y1-axis format", ["number", "scientific", "engineering", "percent"], key="misc_y_format"
        )
        y_minor_tick_length = st.number_input(
            "Minor tick length Y (pt)", 0.0, 10.0, key="misc_y_minor_tick_length", step=0.05, format="%.2f"
        )
        y_minor_tick_width = st.number_input(
            "Minor tick width Y (pt)", 0.0, 3.0, key="misc_y_minor_tick_width", step=0.025, format="%.3f"
        )
        line_thickness = st.number_input("Line thickness", 0.1, 10.0, key="misc_line_thickness", step=0.05, format="%.2f")
    with c3:
        y2_scale = st.selectbox("Y2-axis scale", ["linear", "log"], key="misc_y2_scale")
        y2_format = st.selectbox(
            "Y2-axis format", ["number", "scientific", "engineering", "percent"], key="misc_y2_format"
        )
        axis_fontsize = st.number_input("Axis/tick font size", 3.0, 36.0, key="misc_axis_fontsize", step=0.5)
        title_fontsize = st.number_input("Title font size", 3.0, 36.0, key="misc_title_fontsize", step=0.5)
    with c4:
        fig_width = st.number_input("Figure width (in)", 2.0, 20.0, key="misc_fig_width", step=0.01, format="%.2f")
        fig_height = st.number_input("Figure height (in)", 2.0, 20.0, key="misc_fig_height", step=0.01, format="%.2f")
        legend_fontsize = st.number_input("Legend font size", 3.0, 30.0, key="misc_legend_fontsize", step=0.5)
        legend_position = st.selectbox(
            "Legend position",
            ["upper right", "upper left", "lower right", "lower left", "upper center", "center right", "center left", "best"],
            key="misc_legend_position",
            help="For publication panels, a fixed corner is usually more predictable than Matplotlib's automatic 'best' placement.",
        )

    e1, e2, e3 = st.columns(3)
    with e1:
        export_format = st.selectbox("Export format", EXPORT_FORMAT_OPTIONS, key="misc_export_format")
        marker_size = st.number_input(
            "Marker size (pt)", 0.5, 20.0, key="misc_marker_size", step=0.25,
            help="Controls marker diameter for line/scatter traces.",
        )
        marker_edge_width = st.number_input(
            "Marker edge width (pt)", 0.05, 3.0, key="misc_marker_edge_width", step=0.025, format="%.3f"
        )
    with e2:
        font_family_choice = st.selectbox("Plot font family", FONT_FAMILY_OPTIONS, key="misc_font_family")
        major_tick_length = st.number_input(
            "Major tick length (pt)", 0.25, 10.0, key="misc_major_tick_length", step=0.25,
        )
    with e3:
        scientific_multiplier_fontsize = st.number_input(
            "Scientific multiplier font size", 2.0, 24.0, key="misc_sci_multiplier_fontsize", step=0.5,
            help="Controls only the ×10ⁿ/1eN multiplier shown by scientific axis formatting.",
        )
        major_tick_width = st.number_input(
            "Major tick width (pt)", 0.05, 3.0, key="misc_major_tick_width", step=0.025, format="%.3f",
            help="For a balanced panel this should usually be close to the border thickness.",
        )

    with st.expander("Publication formatting — tick spacing, labels and borders", expanded=True):
        st.caption("Intervals use axis data units; 0 = automatic. Manual intervals apply to linear axes only. 3D TR CP–EL uses its dedicated publication formatting.")
        pub_settings = {}
        for col, axis_key, axis_title in zip(st.columns(3), ("x", "y", "y2"), ("X", "Y1", "Y2")):
            with col:
                st.markdown(f"**{axis_title} axis**")
                major = st.number_input(f"{axis_title} major interval", min_value=0.0, format="%.6g", key=f"pub_{axis_key}_major")
                minor = st.number_input(f"{axis_title} minor interval", min_value=0.0, format="%.6g", key=f"pub_{axis_key}_minor")
                show_minor = st.checkbox(f"{axis_title} minor ticks", key=f"pub_{axis_key}_minor_on")
                show_labels = st.checkbox(f"{axis_title} tick labels", key=f"pub_{axis_key}_labels")
                pub_settings[axis_key] = (major, minor, show_minor, show_labels)
        c1, c2, c3 = st.columns(3)
        with c1:
            pub_settings["direction"] = st.selectbox("Tick direction", ["in", "out", "inout"], key="pub_direction")
            pub_settings["top"] = st.checkbox("Top ticks", key="pub_top")
            pub_settings["right"] = st.checkbox("Right ticks (primary axis)", key="pub_right")
        with c2:
            pub_settings["borders"] = st.checkbox("All four borders", key="pub_borders")
            pub_settings["grid"] = st.checkbox("Major gridlines", key="pub_grid")
            pub_settings["hide_legend"] = st.checkbox("Hide legend", key="pub_hide_legend")
        with c3:
            pub_settings["hide_x_ticks"] = st.checkbox("Hide all X ticks", key="pub_hide_x_ticks")
            pub_settings["hide_y_ticks"] = st.checkbox("Hide all Y1 ticks", key="pub_hide_y_ticks")
            pub_settings["tick_font"] = st.number_input("Separate tick font size (0 = axis font)", min_value=0.0, max_value=36.0, step=0.5, key="pub_tick_font")
        a1, a2, a3 = st.columns(3)
        with a1:
            pub_x_label = st.text_input("Custom X label (blank = default)", key=f"pub_xlabel_{preset}")
        with a2:
            pub_y_label = st.text_input("Custom Y1 label (blank = default)", key=f"pub_ylabel_{preset}")
        with a3:
            pub_y2_label = st.text_input("Custom Y2 label (blank = default)", key=f"pub_y2label_{preset}")
        pub_hide_title = st.checkbox("Hide plot title", key="pub_hide_title")
        pub_offset = 0.0
        if preset in ("UV-VIS", "UV-VIS (eV)"):
            pub_offset = st.number_input("Vertical offset per spectrum", value=0.0, step=0.005, format="%.5f", key=f"pub_offset_{preset}", help="Display only: adds index × offset in selected dataset order. Peak analysis and input data are unchanged. Single plots with linear Y axis only.")

with background_tab:
    st.caption("Up to three optional x-range highlight blocks.")
    backgrounds = []
    for i in range(3):
        with st.expander(f"Background block {i + 1}", expanded=False):
            enabled = st.checkbox("Enable", value=False, key=f"bg_enable_{i}")
            c1, c2, c3 = st.columns(3)
            with c1:
                bg_xmin = st.number_input("X min", value=0.0, key=f"bg_xmin_{i}")
            with c2:
                bg_xmax = st.number_input("X max", value=1.0, key=f"bg_xmax_{i}")
            with c3:
                bg_color = st.color_picker("Color", "#D9D9D9", key=f"bg_color_{i}")
            bg_alpha = st.slider(
                "Transparency", 0.0, 1.0, 0.15, 0.05, key=f"bg_alpha_{i}"
            )
            backgrounds.append(
                {
                    "enabled": enabled,
                    "xmin": bg_xmin,
                    "xmax": bg_xmax,
                    "color": bg_color,
                    "alpha": bg_alpha,
                }
            )



# =============================================================================
# Build selected x/y data from parsed tables
# =============================================================================

primary_datasets: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
secondary_datasets: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
cie_frames: Optional[Dict[str, pd.DataFrame]] = None
x_label_override = None
y_label_override = None
y2_label_override = None

if selected:
    if preset in SIMPLE_PRESETS or preset in {"CD", "gCD", "CP-PL", "gCPPL", "EL Spectrum", "EL Spectrum Comparison"}:
        primary_datasets = {name: simple_datasets[name] for name in selected}

        if preset == "PL" and pl_smooth:
            primary_datasets = {
                name: smooth_gcppl_curve(x, y, True, pl_smooth_window, pl_smooth_poly)
                for name, (x, y) in primary_datasets.items()
            }

        if preset == "CP-PL" and cppl_smooth:
            primary_datasets = {
                name: smooth_gcppl_curve(x, y, True, cppl_window, cppl_poly)
                for name, (x, y) in primary_datasets.items()
            }

        if preset == "CP-PL" and cppl_global_normalize and primary_datasets:
            global_max_candidates = []
            for _name, (_x, _y) in primary_datasets.items():
                finite_y = np.asarray(_y, dtype=float)
                finite_y = finite_y[np.isfinite(finite_y)]
                if finite_y.size:
                    global_max_candidates.append(float(np.max(finite_y)))

            if global_max_candidates:
                cppl_global_max = max(global_max_candidates)
                if np.isfinite(cppl_global_max) and cppl_global_max > 0:
                    primary_datasets = {
                        name: (np.asarray(x, dtype=float), np.asarray(y, dtype=float) / cppl_global_max)
                        for name, (x, y) in primary_datasets.items()
                    }
                    y_label_override = "Normalized PL intensity (a.u.)"
                else:
                    st.warning("CP-PL global normalization skipped because the global maximum is not positive.")
            else:
                st.warning("CP-PL global normalization skipped because no finite intensity values were found.")

        if preset == "gCPPL" and gcppl_smooth:
            primary_datasets = {
                name: smooth_gcppl_curve(x, y, True, gcppl_window, gcppl_poly)
                for name, (x, y) in primary_datasets.items()
            }

        if preset == "FTIR":
            transformed = {}
            for name, (x, y) in primary_datasets.items():
                arr = np.asarray(y, dtype=float)
                if ftir_to_trans:
                    arr = np.power(10.0, -arr)
                if ftir_arb_units:
                    m = np.nanmax(np.abs(arr)) if arr.size else np.nan
                    if np.isfinite(m) and m != 0:
                        arr = arr / m
                transformed[name] = (np.asarray(x, dtype=float), arr)
            primary_datasets = transformed
            y_label_override = "Transmission" if ftir_to_trans else "Absorbance"
            if ftir_arb_units:
                y_label_override += " (arb. unit.)"
                hide_y_tick_labels = True

    elif preset in TABLE_PRESETS:
        if axis_x_choice and axis_y_choice:
            for name in selected:
                df = table_frames[name]
                x, y = to_numeric_pair(df, axis_x_choice, axis_y_choice)
                if preset == "EL Time" and el_time_decay:
                    y = to_decay_ratio_percent(y)
                primary_datasets[name] = (x, y)

                if axis_y2_choice not in (None, "None", ""):
                    x2, y2 = to_numeric_pair(df, axis_x_choice, axis_y2_choice)
                    if preset == "EL Time" and el_time_decay:
                        y2 = to_decay_ratio_percent(y2)
                    secondary_datasets[name] = (x2, y2)

            x_label_override = axis_x_choice
            y_label_override = (
                decay_axis_label(axis_y_choice)
                if preset == "EL Time" and el_time_decay
                else axis_y_choice
            )
            if axis_y2_choice not in (None, "None", ""):
                y2_label_override = (
                    decay_axis_label(axis_y2_choice)
                    if preset == "EL Time" and el_time_decay
                    else axis_y2_choice
                )

    elif preset == "CIE":
        cie_frames = {name: table_frames[name] for name in selected}


# =============================================================================
# Plot preview + download
# =============================================================================

st.divider()
st.subheader("Plot preview")

if available_names and selected:
    try:
        apply_plot_font_preferences(font_family_choice)
        x_min = optional_float(x_min_text)
        x_max = optional_float(x_max_text)
        y_min = optional_float(y_min_text)
        y_max = optional_float(y_max_text)
        y2_min = optional_float(y2_min_text)
        y2_max = optional_float(y2_max_text)
        z_min = optional_float(z_min_text)
        z_max = optional_float(z_max_text)

        if pub_offset and preset in ("UV-VIS", "UV-VIS (eV)"):
            if plot_mode != "Single" or y_scale != "linear":
                st.warning("Vertical spectral offset is ignored unless using Single plot mode and a linear Y axis.")
            else:
                primary_datasets = {name: (x, np.asarray(y, dtype=float) + i * pub_offset)
                                    for i, (name, (x, y)) in enumerate(primary_datasets.items())}
                y_label_override = "Absorbance (offset)"
        x_label_override = pub_x_label.strip() or x_label_override
        y_label_override = pub_y_label.strip() or y_label_override
        y2_label_override = pub_y2_label.strip() or y2_label_override

        if preset == "TR CP-EL":
            fig = build_trcpel_figure(
                selected=selected,
                trcpel_data=trcpel_data,
                styles=styles,
                mode=trcpel_mode,
                target_wavelength=float(trcpel_wavelength),
                normalize_2d=bool(trcpel_normalize_2d),
                style_3d=trcpel_style_3d,
                normalize_3d=trcpel_normalize_3d,
                elevation=trcpel_elevation,
                azimuth=trcpel_azimuth,
                repeats_per_angle=trcpel_repeats,
                first_polarization=trcpel_first_polarization,
                first_scan_override=trcpel_first_scan,
                first_color=trcpel_first_color,
                second_color=trcpel_second_color,
                show_polarization_legend=trcpel_show_legend,
                zoom_3d=trcpel_zoom,
                orientation=trcpel_orientation, scan_aspect=trcpel_scan_aspect,
                wavelength_aspect=trcpel_wave_aspect, intensity_aspect=trcpel_z_aspect,
                reverse_scan=trcpel_reverse_scan, reverse_wavelength=trcpel_reverse_wave,
                surface_color=trcpel_surface_color, show_block_labels=trcpel_block_labels,
                surface_opacity=trcpel_surface_opacity, surface_softness=trcpel_surface_softness,
                title="" if pub_hide_title else graph_title,
                fig_width=float(fig_width),
                fig_height=float(fig_height),
                x_min=x_min,
                x_max=x_max,
                y_min=y_min,
                y_max=y_max,
                z_min=z_min,
                z_max=z_max,
                x_scale=x_scale,
                y_scale=y_scale,
                x_format=x_format,
                y_format=y_format,
                border_thickness=float(border_thickness),
                line_thickness=float(line_thickness),
                marker_size=float(marker_size),
                marker_edge_width=float(marker_edge_width),
                major_tick_length=float(major_tick_length),
                major_tick_width=float(major_tick_width),
                x_minor_tick_length=float(x_minor_tick_length),
                x_minor_tick_width=float(x_minor_tick_width),
                y_minor_tick_length=float(y_minor_tick_length),
                y_minor_tick_width=float(y_minor_tick_width),
                axis_fontsize=float(axis_fontsize),
                title_fontsize=float(title_fontsize),
                legend_fontsize=float(legend_fontsize),
                legend_position=legend_position,
                backgrounds=backgrounds,
            )
        else:
            fig = build_figure(
                preset=preset,
                selected=selected,
                primary_datasets=primary_datasets,
                secondary_datasets=secondary_datasets or None,
                cie_frames=cie_frames,
                trpl_processed=trpl_processed or None,
                trpl_lifetime_display="table-only",
                styles=styles,
                plot_mode=plot_mode,
                title="" if pub_hide_title else graph_title,
                fig_width=float(fig_width),
                fig_height=float(fig_height),
                x_min=x_min,
                x_max=x_max,
                y_min=y_min,
                y_max=y_max,
                y2_min=y2_min,
                y2_max=y2_max,
                x_scale=x_scale,
                y_scale=y_scale,
                y2_scale=y2_scale,
                x_format=x_format,
                y_format=y_format,
                y2_format=y2_format,
                border_thickness=float(border_thickness),
                line_thickness=float(line_thickness),
                marker_size=float(marker_size),
                marker_edge_width=float(marker_edge_width),
                major_tick_length=float(major_tick_length),
                major_tick_width=float(major_tick_width),
                x_minor_tick_length=float(x_minor_tick_length),
                x_minor_tick_width=float(x_minor_tick_width),
                y_minor_tick_length=float(y_minor_tick_length),
                y_minor_tick_width=float(y_minor_tick_width),
                axis_fontsize=float(axis_fontsize),
                title_fontsize=float(title_fontsize),
                legend_fontsize=float(legend_fontsize),
                legend_position=legend_position,
                custom_text=custom_text,
                text_fontsize=int(text_fontsize),
                text_x=float(text_x),
                text_y=float(text_y),
                backgrounds=backgrounds,
                x_label_override=x_label_override,
                y_label_override=y_label_override,
                y2_label_override=y2_label_override,
                el_spectrum_metadata=el_spectrum_metadata,
                el_spectrum_legend_metric=el_spectrum_legend_metric,
                el_spectrum_normalized=el_spectrum_normalize,
                el_spectrum_x_mode=el_spectrum_x_mode,
                pl_uvvis_overlay=pl_uvvis_overlay_data if preset == "PL" else None,
                pl_uvvis_overlay_label=pl_uvvis_overlay_label,
                pl_uvvis_overlay_color=pl_uvvis_overlay_color,
                pl_uvvis_overlay_linestyle=pl_uvvis_overlay_linestyle,
                pl_uvvis_normalize=pl_uvvis_normalize,
                pl_normalized=pl_normalize,
                hide_y_tick_labels=hide_y_tick_labels,
            )
        # Scientific-notation multipliers (e.g. ×10⁶) need their own visual scale
        # in compact publication panels; Matplotlib otherwise makes them as large as
        # the main tick labels. Apply the user-selected size to every axis, including
        # secondary/twin axes.
        for _ax in fig.axes:
            try:
                _ax.xaxis.get_offset_text().set_fontsize(float(scientific_multiplier_fontsize))
                _ax.yaxis.get_offset_text().set_fontsize(float(scientific_multiplier_fontsize))
            except Exception:
                pass

        apply_manuscript_axes(fig, pub_settings, preserve_cie_grid=preset == "CIE")
        if preset == "TR CP-EL" and trcpel_mode == "2D":
            if pub_x_label.strip():
                fig.axes[0].set_xlabel(pub_x_label.strip(), fontsize=axis_fontsize)
            if pub_y_label.strip():
                fig.axes[0].set_ylabel(pub_y_label.strip(), fontsize=axis_fontsize)
        if not any(getattr(ax, "name", "") == "3d" for ax in fig.axes):
            fig.tight_layout(rect=[0.03 if preset != "TR CP-EL" and plot_mode == "Stacked" else 0, 0, 1, 1])
        st.pyplot(fig, clear_figure=False, use_container_width=False)
        export_bytes, export_ext, export_mime = figure_to_bytes(fig, export_format)
        download_name = f"{sanitize_export_filename(graph_title)}.{export_ext}"
        st.download_button(
            f"Download Figure ({export_format})",
            data=export_bytes,
            file_name=download_name,
            mime=export_mime,
            type="primary",
        )
        plt.close(fig)
    except Exception as exc:
        st.error(f"Could not build plot: {exc}")
elif available_names:
    st.warning("Select at least one dataset in the General tab.")
else:
    st.caption("Your plot will appear here after you upload data.")


with st.expander("v1.0 compatibility notes"):
    st.markdown(
        """
- **UV-VIS / UV-VIS (eV):** paired-column V9.2 layout; filters wavelength ≤ 200 nm; optional Savitzky-Golay smoothing and reference-wavelength zero shifting affect both plotted spectra and peak analysis; peak detection supports wavelength range, prominence, and separation.
- **Thickness:** multi-file profilometry/AFM CSV plotting; first column = x, second column = z; dataset names come from filenames without `.csv`.
- **XRD:** `.xy`, first 3 rows skipped, first 2 numeric columns plotted.
- **CD:** reads the `XYDATA` section. Optional processed mode averages each two-scan pair and subtracts `bkg.csv`, following V9.2's filename pairing convention.
- **gCD:** runs the V9.2 CD pair/background processing, matches `B#F#` identifiers to a `UV-VIS` file, then calculates CD/(32980×Abs); absorbance threshold is adjustable.
- **PL:** first 2 CSV columns; integer x/wavelength points retained. Optional display-only Savitzky-Golay smoothing is applied before normalization; peak/FWHM analysis uses raw data. An optional UV-Vis overlay reads 1-indexed columns 3/4 from a separate Cary-style CSV; normalized shared-axis or raw dual-axis display is available.
- **CP-PL:** per-file 1-based X/Y column selectors, optional Savitzky–Golay smoothing, and optional global-max normalization that preserves relative intensities between datasets.
- **gCPPL:** pairs LCP/RCP from the first underscore-separated filename block and calculates `2(IL−IR)/(IL+IR)` on an interpolated common x-grid; optional Savitzky–Golay smoothing is available.
- **TR CP–PL:** first two CSV columns are wavelength and intensity counts. Files are ordered by the integer after the first space (`45 1`, `315 2`, `45 3`, …); each plotted point is the sum of all intensity entries inside the selected wavelength range.
- **CV:** CSV/XLS/XLSX; V9.2 uses column 1 for x and column 3 ×1000 for current.
- **EL:** fixed V9.2 EL column map, arbitrary X/Y/Y2 selection, dual Y-axis plotting.
- **EL Time:** same table convention plus optional first-point decay-ratio normalization.
- **EIS:** first 7 columns mapped to the V9.2 EIS labels; CSV/TXT/XLS/XLSX supported.
- **CIE:** EL-table x/y chromaticity points, CIE 1931 background, and square marker at max luminance.
- **EL Spectrum:** wavelength/eV x-axis, normalization, and Voltage/Current/J/L legend conversion using the matching EL table.
- **EL Spectrum Comparison:** upload multiple samples and select a single voltage measured in every file; optional independent peak normalization; sample names in legend.
- **FTIR:** two-column `.dpt`; optional absorbance→transmission conversion and arbitrary-unit normalization/hide-y-number behavior.
- **CP–EL:** tab-delimited V9.2 spectrum parser; the first row is skipped and the first two columns are plotted.
- **gEL:** pairs RCP/LCP CP–EL files from the first filename block and calculates `2(IL−IR)/(IL+IR)` after wavelength-grid alignment.
- **TR CP–EL:** merges `_P<number>` scans by sample prefix; supports the V9.2 2D wavelength-slice view and 3D waterfall or intensity surface with shared normalization, viewing controls and Z limits.
- **TRPL:** skips the first 10 rows, trims to the intensity maximum, normalizes, and lets you explicitly choose monoexponential, biexponential, or triexponential fitting. The fit table expands to the selected model (A1/τ1 through A3/τ3 as applicable) and reports τavg — intensity-weighted fit plus τavg — measured-decay integral, with matching equations directly below the table.
- **TAS (v1.0.40):** matrix heatmap, up to four wavelength kinetics with independent decay-only windows (common or per trace, dashed pre-fit data guides, optional unlabeled shading, solid decay fits), independent wavelength models, coupled donor–acceptor fitting with optional empirical rises, and paired LCP/RCP direct and differential kinetics; see the dedicated TAS controls.
- **Preset labels:** the dropdown uses the simple names `gCD`, `gCPPL`, and `gEL`; plotted axis labels still use proper math subscripts.
- **Style presets:** the Misc tab has **Default** and **ACS multi-panel** buttons. Default uses a 6.40 × 4.80 in 4:3 canvas; ACS uses a 2.40 × 1.80 in canvas and scales every size-like visual parameter to exactly 37.5% of the Default style.
- **Export:** figures can be downloaded as PNG (300/600/1200 dpi), PDF (vector), or SVG (vector).
- **Colors:** exact 30-swatch V9.2 palette remains integrated in the compact horizontal guide.
        """
    )
