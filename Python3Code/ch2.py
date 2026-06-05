##############################################################
#                                                            #
#    Adapted from:                                           #
#    Mark Hoogendoorn and Burkhardt Funk (2017)              #
#    Machine Learning for the Quantified Self                #
#    Springer, Chapter 2                                     #
#                                                            #
#    Adapted for: Imaan's rowing sensor data                 #
#    Sensors: Compass, Gravity, Gyroscope, Magnetometer      #
#                                                            #
##############################################################

from Chapter2.CreateDataset import CreateDataset
from util.VisualizeDataset import VisualizeDataset
from util import util
from pathlib import Path
import pandas as pd
import copy
import os

# ── Session identifiers ────────────────────────────────────
subject    = 'imaan' 
exercise   = 'row'
round_num  = 1

DATASET_PATH = Path(__file__).parent / f'datasets/{exercise}/{subject}/{round_num}'
RESULT_PATH  = Path(__file__).parent  / 'intermediate_datafiles'
RESULT_FNAME = f'{exercise}_{subject}.csv'

print(f'Using dataset path: {DATASET_PATH}')
print(f'Using result path: {RESULT_PATH}')
print(f'Using result filename: {RESULT_FNAME}')

GRANULARITIES = [10]   # 1 second per instance

[path.mkdir(exist_ok=True, parents=True) for path in [DATASET_PATH, RESULT_PATH]]

# ── Auto-generate labels.csv from session extent ───────────
# Reads all four sensor files, finds the global min/max timestamp,
# and writes a single "row" label spanning the whole session.
# Skip this block if you already have a hand-crafted labels.csv.

from pathlib import Path

fig_dir = Path(__file__).parent / "figures" / exercise
fig_dir.mkdir(parents=True, exist_ok=True)

figure_base = f"{subject}_{exercise}_{round_num}"

def make_labels_csv(dataset_path: Path) -> None:
    label_file = dataset_path / 'labels.csv'
    if label_file.exists():
        print(f'labels.csv already exists at {label_file}, skipping generation.')
        return

    sensor_files = ['Gravity.csv', 'Gyroscope.csv', 'Magnetometer.csv', "Orientation.csv"]
    all_times = []
    for fname in sensor_files:
        fpath = dataset_path / fname
        if fpath.exists():
            df = pd.read_csv(fpath, usecols=['time'])
            all_times.extend(df['time'].tolist())

    if not all_times:
        raise FileNotFoundError(
            f'No sensor CSVs found in {dataset_path}. '
            'Please place Compass.csv, Gravity.csv, Gyroscope.csv, Magnetometer.csv there.'
        )

    t_start = min(all_times)
    t_end   = max(all_times)

    labels_df = pd.DataFrame({
        'label_start': [t_start],
        'label_end':   [t_end],
        'label':       ['row']
    })
    labels_df.to_csv(label_file, index=False)
    print(f'Generated labels.csv: row from {t_start} to {t_end}')

make_labels_csv(DATASET_PATH)

# ── Build dataset ──────────────────────────────────────────
print('Please wait, this will take a while to run!')

datasets = []
for ms in GRANULARITIES:
    print(f'Creating dataset from {DATASET_PATH} at granularity {ms} ms.')

    dataset = CreateDataset(DATASET_PATH, ms)

    # Compass – single bearing value
    # Your column order in file: time, seconds_elapsed, magneticBearing
    #dataset.add_numerical_dataset('Compass.csv', 'time', ['magneticBearing'], 'avg', 'compass_')

    # Gravity – x, y, z acceleration components
    # Your column order in file: time, seconds_elapsed, z, y, x
    dataset.add_numerical_dataset('Gravity.csv', 'time', ['x', 'y', 'z'], 'avg', 'grav_')

    # Gyroscope – x, y, z angular velocity
    dataset.add_numerical_dataset('Gyroscope.csv', 'time', ['x', 'y', 'z'], 'avg', 'gyr_')

    # Magnetometer – x, y, z magnetic field
    dataset.add_numerical_dataset('Magnetometer.csv', 'time', ['x', 'y', 'z'], 'avg', 'mag_')

    dataset.add_numerical_dataset("Orientation.csv",'time', ['qy','qx','yaw','qw','qz','roll','pitch'], 'avg', 'orient_')

    # Labels – binary flag for the "row" activity
    #dataset.add_event_dataset('labels.csv', 'label_start', 'label_end', 'label', 'binary')

    dataset = dataset.data_table

    # ── Visualise ──────────────────────────────────────────
    DataViz = VisualizeDataset(fig_dir / figure_base)

    # Boxplot of gravity and gyroscope axes
    DataViz.plot_dataset_boxplot(
        dataset,
        ['grav_x', 'grav_y', 'grav_z', 'gyr_x', 'gyr_y', 'gyr_z', 'mag_x', 'mag_y', 'mag_z', 'orient_qy', 'orient_qx', 'orient_yaw', 'orient_qw', 'orient_qz', 'orient_roll', 'orient_pitch']
    ,     figsize=(12, 5), participant=subject, exercise=exercise, round=round_num
)
    print(dataset.columns)
    # Time-series overview of all signals + label
    DataViz.plot_dataset(
    dataset,
    ['grav_', 'gyr_', 'mag_', 'orient_'],
    ['like',  'like', 'like', 'like'],
    ['line',  'line', 'line', 'line'], 

)

    util.print_statistics(dataset)
    datasets.append(copy.deepcopy(dataset))

# ── Save result ────────────────────────────────────────────
dataset.to_csv(RESULT_PATH / RESULT_FNAME)
print(f'Saved dataset to {RESULT_PATH / RESULT_FNAME}')
print('The code has run through successfully!')