import pandas as pd
import numpy as np
import os
from os.path import join
from multiprocessing import Pool
import argparse

import yaml
from scipy.signal import resample
from utils import filter_ecgs, stratified_group_split


PATIENT_COL = 'KEY_ANAGRAFE'  # column of the dataframe with the patient identifier


def load_signals(filenames, config):
    """
    Loads the 10 s ECGs in filenames, converts them to mV, resamples and filters them.
    Returns a float32 array in the form (n. of ECGs x 12 x time points).
    """
    n_points_resample = 10 * config["freq_resampling"]  # number of time points after resampling
    ecg_data = np.empty([len(filenames), 12, n_points_resample], dtype='float32')
    for i, filename in enumerate(filenames):
        if i % 100 == 0:
            print(f'\r   Processing file number {i + 1}', end='\r')
        d = np.load(filename).astype('float32').swapaxes(0, 1) * config["signal_scale"]  # signal in mV
        ecg_data[i, :, :] = resample(d, n_points_resample, axis=1).astype('float32')
    print()
    return filter_ecgs(ecg_data, fs=config["freq_resampling"], low_cut=config["low_cut"], high_cut=config["high_cut"])


def save_signals(path, ecg_data, dtype, batch=1000):
    """Saves the ECGs as a npy file of the given type, in batches to avoid a second copy of the data in memory."""
    out = np.lib.format.open_memmap(path, mode='w+', dtype=dtype, shape=ecg_data.shape)
    for i in range(0, len(ecg_data), batch):
        out[i:i + batch] = ecg_data[i:i + batch]
        if not np.isfinite(out[i:i + batch]).all():
            raise ValueError(f"ECGs {i}-{i + batch} have NaN values or values too large for {dtype}")
    out.flush()


def main():
    """
    Extracts the ECGs of the prediction task and saves them in the format read by train_all.py:
    - ecg_data.npy: signals in the form (n. of ECGs x 12 x time points)
    - labels.npy: AF label of each ECG
    - records.csv: description of each row, with the patient (pat_id) and the follow-up time in days (fup_days).
      The follow-up of a patient ends on the same date for all the ECGs, so the last ECG has the shortest fup_days
    - preprocessing_config.yaml: config used to create the dataset
    """
    # parsing arguments:
    parser = argparse.ArgumentParser(description='ECG - make dataset')
    parser.add_argument('--config_path', type=str, required=True, help='Path to the config file')
    args = parser.parse_args()

    # Load the config file
    with open(args.config_path, "r") as file:
        config = yaml.safe_load(file)
    n_samples = config["n_samples"]
    out_path = config["output_path"]

    # Importing dataframe
    df = pd.read_csv(config["path_df"], encoding="iso-8859-1", low_memory=False)
    print("dataframe loaded")
    df = df.drop(df[(df["FA"] == 0) & (df["duration"] < config["min_fup_days"])].index, axis=0)  # Drop no-AF ECGs with short FUP
    same_day = df["duration"] == 0  # ECGs recorded on the day of the AF diagnosis: AF may be already present
    print(f"   removing {same_day.sum()} ECGs recorded on the same day as the AF diagnosis (duration = 0)")
    df = df[~same_day]
    missing = df[PATIENT_COL].isna()
    print(f"   removing {missing.sum()} exams without patient identifier")
    df = df[~missing].reset_index(drop=True)
    df[PATIENT_COL] = df[PATIENT_COL].astype(int)

    print("   checking if all exams are present")
    df["filename"] = [join(config["path_signals"], str(exam) + '.npy') for exam in df["ExamID"].astype(int)]
    with Pool(10) as pool:
        # list of booleans corresponding to whether each file is in path or not
        selector = np.array(pool.map(os.path.isfile, df["filename"]), dtype=bool)
    print(f"   {selector.sum()} exams out of {len(df)} are present")
    df = df[selector].reset_index(drop=True)

    # Randomly sample the required number of exams, stratified by label and grouped by patient: all the exams of a
    # patient are either selected or discarded
    if n_samples is not None:
        if n_samples > len(df):
            raise ValueError(f"{n_samples} exams required, but only {len(df)} are available")
        rng = np.random.default_rng(config["random_seed"])
        sample, _ = stratified_group_split(df["FA"].to_numpy(), df[PATIENT_COL].to_numpy(), n_samples, rng)
        df = df.iloc[sample].reset_index(drop=True)
    print(f"   Selected {len(df)} exams from {df[PATIENT_COL].nunique()} patients, AF frac: {df['FA'].mean():.4f}")

    print("   Loading, resampling and filtering the signals")
    ecg_data = load_signals(df["filename"], config)

    # Save ECGs, labels and the description of each row
    print(f'   Saving data to {out_path}')
    os.makedirs(out_path, exist_ok=True)
    save_signals(join(out_path, 'ecg_data.npy'), ecg_data, config["save_dtype"])
    np.save(join(out_path, 'labels'), df["FA"].to_numpy(dtype=float))
    records = pd.DataFrame({'exam_id': df["ExamID"].astype(int), 'label': df["FA"].astype(int),
                            'pat_id': df[PATIENT_COL], 'fup_days': df["duration"]})
    records.to_csv(join(out_path, 'records.csv'), index=False)
    with open(join(out_path, 'preprocessing_config.yaml'), 'w') as file:
        yaml.safe_dump(config, file, sort_keys=False)


if __name__ == "__main__":
    main()
