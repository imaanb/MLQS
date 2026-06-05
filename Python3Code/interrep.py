"""
visualise_reps.py
─────────────────
Segments rowing reps from continuous sensor recordings,
aligns them with DTW, and plots:
  A) Raw (unaligned) reps per participant
  B) DTW-aligned reps + mean template per participant
  C) Cross-participant mean comparison

Usage
─────
  python visualise_reps.py

Folder structure expected
─────────────────────────
  datasets/row/<participant>/<round>/
      Gyroscope.csv       columns: time, seconds_elapsed, z, y, x
      Gravity.csv         columns: time, seconds_elapsed, z, y, x
      Magnetometer.csv    columns: time, seconds_elapsed, z, y, x
      Compass.csv         columns: time, seconds_elapsed, magneticBearing

Dependencies
────────────
  pip install pandas numpy scipy matplotlib dtaidistance
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path
from scipy.signal import find_peaks, savgol_filter
from dtaidistance import dtw

# ── Configuration ──────────────────────────────────────────────────────────────
EXERCISE     = 'lat_pull'   # change to 'row' or your exercise name

BASE_DIR     = Path(__file__).parent / f'datasets/{EXERCISE}'
ROUNDS       = [2, 3, 4]   # all rounds to include
N_REPS       = 10             # expected number of reps per round per participant

# Signals to visualise: (filename, column, label)
SIGNALS = [
    ('Gyroscope.csv',    'x',              'Gyroscope x'),
    ('Gyroscope.csv',    'y',              'Gyroscope y'),
    ('Gyroscope.csv',    'z',              'Gyroscope z'),
    ('Gravity.csv',      'x',              'Gravity x'),
    ('Gravity.csv',      'y',              'Gravity y'),
    ('Gravity.csv',      'z',              'Gravity z'),
    ('Magnetometer.csv', 'x',              'Magnetometer x'),
    ('Magnetometer.csv', 'y',              'Magnetometer y'),
    ('Magnetometer.csv', 'z',              'Magnetometer z'),
    ('Orientation.csv',  'qy',             'Orientation qy'),
    ('Orientation.csv',  'qx',             'Orientation qx'),
    ('Orientation.csv',  'yaw',            'Orientation yaw'),
    ('Orientation.csv',  'qw',             'Orientation qw'),
    ('Orientation.csv',  'qz',             'Orientation qz'),
    ('Orientation.csv',  'roll',           'Orientation roll'),
    ('Orientation.csv',  'pitch',          'Orientation pitch'),
   # ('Compass.csv',      'magneticBearing','Compass bearing'),
]

# Segmentation: use smoothed gravity-x or gyroscope-x magnitude to find rep peaks
SEG_FILE   = 'Orientation.csv'
SEG_COL    = 'yaw'
SMOOTH_WIN = 80    # Savitzky-Golay window (samples); increase if over-segmenting
SMOOTH_POL = 3

# Colour palette per participant (extend if needed)
COLOURS = ['#1d9e75', '#d85a30', '#378add', '#ba7517', '#993556']

# ── Helpers ────────────────────────────────────────────────────────────────────

def load_sensor(participant: str, round_id: int, filename: str) -> pd.DataFrame:
    path = BASE_DIR / participant / str(round_id) / filename
    df = pd.read_csv(path)
    # normalise timestamps to seconds from session start
    df['t'] = (df['time'] - df['time'].iloc[0]) / 1e9
    return df


def load_sensor_all_rounds(participant: str, filename: str) -> pd.DataFrame:
    """
    Load and concatenate sensor data across all rounds for a participant.
    Timestamps are made continuous across rounds so the signal is one long trace.
    Rounds that are missing on disk are skipped with a warning.
    """
    frames = []
    t_offset = 0.0
    for round_id in ROUNDS:
        path = BASE_DIR / participant / str(round_id) / filename
        if not path.exists():
            print(f'  Warning – round {round_id} missing for {participant}/{filename}, skipping.')
            continue
        df = pd.read_csv(path)
        df['t'] = (df['time'] - df['time'].iloc[0]) / 1e9 + t_offset
        # next round starts right after the last sample of this one
        t_offset = df['t'].iloc[-1] + (df['t'].diff().median() or 0.0)
        frames.append(df)
    if not frames:
        raise FileNotFoundError(f'No round data found for {participant}/{filename}')
    return pd.concat(frames, ignore_index=True)


def segment_reps(signal: np.ndarray, n_reps_total: int, smooth_win: int, smooth_pol: int):
    """
    Returns a list of (start_idx, end_idx) tuples for each rep.
    Finds valleys (minima) between the n_reps_total peaks of a smoothed signal.
    n_reps_total should be N_REPS * len(ROUNDS) when processing all rounds together.
    """
    smoothed = savgol_filter(signal, window_length=smooth_win, polyorder=smooth_pol)

    # Find peaks; prominence filter weeds out noise
    prominence = (smoothed.max() - smoothed.min()) * 0.2
    peaks, _ = find_peaks(smoothed, prominence=prominence, distance=len(signal) // (n_reps_total * 2))

    if len(peaks) < 2:
        raise ValueError(
            f'Only {len(peaks)} peak(s) found — try lowering SMOOTH_WIN or '
            f'check that SEG_FILE/SEG_COL captures the rowing stroke.'
        )

    # Valleys between consecutive peaks → rep boundaries
    boundaries = [0]
    for i in range(len(peaks) - 1):
        segment = smoothed[peaks[i]:peaks[i + 1]]
        valley_local = np.argmin(segment)
        boundaries.append(peaks[i] + valley_local)
    boundaries.append(len(signal) - 1)

    # Build rep windows; keep the n_reps_total largest by peak prominence
    reps = [(boundaries[i], boundaries[i + 1]) for i in range(len(boundaries) - 1)]

    # If we got more than n_reps_total, keep the ones centred on the strongest peaks
    if len(reps) > n_reps_total:
        scores = [signal[s:e].max() for s, e in reps]
        top_idx = sorted(range(len(reps)), key=lambda i: scores[i], reverse=True)[:n_reps_total]
        top_idx.sort()
        reps = [reps[i] for i in top_idx]

    return reps, smoothed


def extract_rep_series(signal: np.ndarray, reps: list) -> list:
    """Returns a list of 1-D numpy arrays, one per rep."""
    return [signal[s:e] for s, e in reps]


def dtw_align_to_template(series_list: list) -> list:
    """
    Warps each series to the length of the longest one using DTW barycenter
    averaging, then returns the aligned series (all same length).

    Uses linear interpolation to target_len for overlay plotting.
    """
    target_len = max(len(s) for s in series_list)
    aligned = []
    for s in series_list:
        if len(s) == target_len:
            aligned.append(s)
        else:
            xp = np.linspace(0, 1, len(s))
            xnew = np.linspace(0, 1, target_len)
            aligned.append(np.interp(xnew, xp, s))
    return aligned


def mean_series(aligned: list) -> np.ndarray:
    return np.mean(np.stack(aligned), axis=0)


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    participants = sorted([p.name for p in BASE_DIR.iterdir() if p.is_dir()])
    if not participants:
        print(f'No participant folders found under {BASE_DIR}')
        return

    print(f'Found participants: {participants}')
    print(f'Processing rounds: {ROUNDS}  (expected reps per participant: {N_REPS * len(ROUNDS)})')

    n_reps_total = N_REPS * len(ROUNDS)

    # ── Load, segment, align ───────────────────────────────────────────────────
    data = {}   # participant → {signal_label: {'raw': [...], 'aligned': [...], 'mean': np.ndarray}}

    for participant in participants:
        print(f'\nProcessing {participant}...')
        seg_df   = load_sensor_all_rounds(participant, SEG_FILE)
        seg_sig  = seg_df[SEG_COL].values
        reps, _  = segment_reps(seg_sig, n_reps_total, SMOOTH_WIN, SMOOTH_POL)
        print(f'  Segmented {len(reps)} reps across {len(ROUNDS)} rounds')

        data[participant] = {}
        for fname, col, label in SIGNALS:
            try:
                df      = load_sensor_all_rounds(participant, fname)
                sig     = df[col].values
                raw     = extract_rep_series(sig, reps)
                aligned = dtw_align_to_template(raw)
                data[participant][label] = {
                    'raw':     raw,
                    'aligned': aligned,
                    'mean':    mean_series(aligned),
                }
            except Exception as e:
                print(f'  Warning – {label}: {e}')

    n_signals = len(SIGNALS)
    n_parts   = len(participants)

    # ── Plot A: unaligned ──────────────────────────────────────────────────────
    fig_a, axes_a = plt.subplots(n_signals, n_parts,
                                  figsize=(5 * n_parts, 2.5 * n_signals),
                                  sharey='row')
    fig_a.suptitle(f'A — Raw (unaligned) reps  [rounds {ROUNDS}]',
                   fontsize=14, fontweight='bold', y=1.01)

    for col_i, participant in enumerate(participants):
        for row_i, (_, _, label) in enumerate(SIGNALS):
            ax = axes_a[row_i, col_i] if n_parts > 1 else axes_a[row_i]
            colour = COLOURS[col_i % len(COLOURS)]
            if label in data[participant]:
                for rep in data[participant][label]['raw']:
                    x = np.linspace(0, 100, len(rep))
                    ax.plot(x, rep, color=colour, alpha=0.4, linewidth=1)
            if row_i == 0:
                ax.set_title(participant, fontsize=11)
            if col_i == 0:
                ax.set_ylabel(label, fontsize=9)
            ax.set_xlabel('% of rep', fontsize=8)
            ax.tick_params(labelsize=8)

    fig_a.tight_layout()
    fig_a.savefig(f'figures/{EXERCISE}/plot_A_unaligned.png', dpi=150, bbox_inches='tight')
    print(f'\nSaved figures/{EXERCISE}/plot_A_unaligned.png')

    # ── Plot B: DTW-aligned reps + mean ───────────────────────────────────────
    fig_b, axes_b = plt.subplots(n_signals, n_parts,
                                  figsize=(5 * n_parts, 2.5 * n_signals),
                                  sharey='row')
    fig_b.suptitle(f'B — DTW-aligned reps + mean  [rounds {ROUNDS}]',
                   fontsize=14, fontweight='bold', y=1.01)

    for col_i, participant in enumerate(participants):
        for row_i, (_, _, label) in enumerate(SIGNALS):
            ax = axes_b[row_i, col_i] if n_parts > 1 else axes_b[row_i]
            colour = COLOURS[col_i % len(COLOURS)]
            if label in data[participant]:
                for rep in data[participant][label]['aligned']:
                    x = np.linspace(0, 100, len(rep))
                    ax.plot(x, rep, color=colour, alpha=0.25, linewidth=1)
                mean = data[participant][label]['mean']
                xm   = np.linspace(0, 100, len(mean))
                ax.plot(xm, mean, color=colour, linewidth=2.5, label='mean')
            if row_i == 0:
                ax.set_title(participant, fontsize=11)
            if col_i == 0:
                ax.set_ylabel(label, fontsize=9)
            ax.set_xlabel('normalised time (%)', fontsize=8)
            ax.tick_params(labelsize=8)

    fig_b.tight_layout()
    fig_b.savefig(f'figures/{EXERCISE}/plot_B_aligned.png', dpi=150, bbox_inches='tight')
    print(f'Saved figures/{EXERCISE}/plot_B_aligned.png')

    # ── Plot C: cross-participant mean comparison ──────────────────────────────
    fig_c, axes_c = plt.subplots(n_signals, 1,
                                  figsize=(8, 2.5 * n_signals),
                                  sharex=True)
    fig_c.suptitle(f'C — Cross-participant mean comparison  [rounds {ROUNDS}]',
                   fontsize=14, fontweight='bold', y=1.01)

    for row_i, (_, _, label) in enumerate(SIGNALS):
        ax = axes_c[row_i] if n_signals > 1 else axes_c
        for col_i, participant in enumerate(participants):
            colour = COLOURS[col_i % len(COLOURS)]
            if label in data[participant]:
                mean = data[participant][label]['mean']
                xm   = np.linspace(0, 100, len(mean))
                ax.plot(xm, mean, color=colour, linewidth=2, label=participant)
        ax.set_ylabel(label, fontsize=9)
        ax.tick_params(labelsize=8)
        if row_i == 0:
            ax.legend(fontsize=9)

    axes_c[-1].set_xlabel('normalised time (%)', fontsize=10)
    fig_c.tight_layout()
    fig_c.savefig(f'figures/{EXERCISE}/plot_C_cross_participant.png', dpi=150, bbox_inches='tight')
    print(f'Saved figures/{EXERCISE}/plot_C_cross_participant.png')

    #plt.show()
    print('\nDone.')


if __name__ == '__main__':
    main()