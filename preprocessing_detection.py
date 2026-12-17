import os
from os.path import join
import argparse
import hashlib
import yaml
from tqdm import tqdm
from joblib import Parallel, delayed
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import resample
from utils import filter_ecgs


AF_CODE = 164889003  # SNOMED CT code of atrial fibrillation
AFL_CODE = 164890007  # SNOMED CT code of atrial flutter
ONE_RECORD_PER_PATIENT = ['chapman_shaoxing', 'ningbo']  # sources where each record belongs to a different patient


def read_paths(root_path):
    """
    Constructs full paths to all ECG recordings with a header file in the folders listed in the main 'RECORDS' file.
    Returns a list of complete paths to individual ECG recordings (without file extension).
    """
    with open(join(root_path, 'RECORDS'), 'r') as file:
        folders = [join(root_path, line.strip()) for line in file if line.strip()]
    paths = []
    for folder in tqdm(folders):
        paths += [join(folder, f[:-4]) for f in sorted(os.listdir(folder)) if f.endswith('.hea')]
    return paths


def get_metadata(path):
    """
    Parses the header file of an ECG record.
    Returns a dictionary with the source dataset, record name, signal properties of lead I and the AF/AFL labels.
    """
    with open(path + '.hea', 'r') as file:
        lines = file.read().strip().split('\n')
    record_name, n_sig, fs, n_sample = lines[0].split()[:4]
    n_sig, fs, n_sample = int(n_sig), float(fs), int(n_sample)
    leads = [line.split()[-1] for line in lines[1:n_sig + 1]]
    signal_file = lines[1].split()[0]  # name of the .mat file containing the signal

    # Gain and baseline of lead I, from the field 'gain(baseline)/units'
    lead_index = leads.index('I')
    gain_field = lines[lead_index + 1].split()[2].split('/')[0]
    gain = float(gain_field.split('(')[0])
    baseline = int(gain_field.split('(')[1].rstrip(')')) if '(' in gain_field else 0

    dx = [line.split(':', 1)[1].strip() for line in lines if line.lstrip('# ').startswith('Dx')][0]
    codes = {int(code) for code in dx.split(',')}

    return {
        'dataset_name': path.split('/')[-3],
        'record_name': record_name,
        'path': join(os.path.dirname(path), os.path.splitext(signal_file)[0]),
        'freq': fs,
        'n_sample': n_sample,
        'n_sig': n_sig,
        'time': n_sample / fs,
        'lead_index': lead_index,
        'gain': gain,
        'baseline': baseline,
        'AF': int(AF_CODE in codes),
        'AFL': int(AFL_CODE in codes),
        'dx': dx,
    }


def get_patient_info(df, ptbxl_path):
    """
    Assigns a patient identifier to each record: the PTB-XL patient_id for PTB-XL records, the record itself for
    sources with one record per patient, and NaN for sources without patient information. The recording date is
    available only for PTB-XL records.
    Returns a DataFrame with columns pat_id and recording_date, aligned with df.
    """
    ptbxl = pd.read_csv(ptbxl_path, index_col='ecg_id')
    info = pd.DataFrame({'pat_id': np.nan, 'recording_date': np.nan}, index=df.index, dtype=object)

    is_ptbxl = df['dataset_name'] == 'ptb-xl'
    ecg_ids = df.loc[is_ptbxl, 'record_name'].str[2:].astype(int)  # record 'HR00001' corresponds to ecg_id 1
    info.loc[is_ptbxl, 'pat_id'] = 'ptb-xl_' + ptbxl.loc[ecg_ids, 'patient_id'].astype(int).astype(str).values
    info.loc[is_ptbxl, 'recording_date'] = ptbxl.loc[ecg_ids, 'recording_date'].values

    is_single = df['dataset_name'].isin(ONE_RECORD_PER_PATIENT)
    info.loc[is_single, 'pat_id'] = df.loc[is_single, 'dataset_name'] + '_' + df.loc[is_single, 'record_name']
    return info


def get_information(root_path, ptbxl_path, name='information_file.csv'):
    """
    Constructs metadata for all ECG records and saves it as a CSV.
    Returns the metadata DataFrame.
    """
    paths = read_paths(root_path)
    rows = Parallel(n_jobs=-1)(delayed(get_metadata)(path) for path in tqdm(paths))
    df = pd.DataFrame(rows)
    df[['pat_id', 'recording_date']] = get_patient_info(df, ptbxl_path)
    df.to_csv(join(root_path, name), index=False)
    return df


def load_signal(path, lead_index, gain, baseline, n_points_resample):
    """
    Loads lead I of an ECG record in physical units and resamples it to n_points_resample points.
    Returns the resampled signal and the MD5 hash of the raw digital 12-lead recording.
    """
    digital = loadmat(path + '.mat')['val']
    signal = (digital[lead_index] - baseline) / gain
    signal_md5 = hashlib.md5(np.ascontiguousarray(digital).tobytes()).hexdigest()
    return resample(signal, n_points_resample).astype('float32'), signal_md5


def get_data(df, config):
    """
    Loads and resamples ECG signals and saves them as .npy files, with labels and a CSV describing each row.

    Parameters:
    - df: metadata DataFrame
    - config: preprocessing config, saved with the dataset as preprocessing_config.yaml
    """
    target_fs, ecg_time = config['freq_resampling'], config['ecg_time']
    # Keep only ECGs with the required length from the selected sources
    df = df[(df['time'] == ecg_time) & df['dataset_name'].isin(config['datasets'])].reset_index(drop=True)
    df['label'] = ((df['AF'] == 1) | (df['AFL'] == 1)).astype(int)  # AF or AFL as positive class

    # Get ECG data
    n_points_resample = ecg_time * target_fs  # number of time points after resampling
    results = Parallel(n_jobs=-1)(
        delayed(load_signal)(row.path, row.lead_index, row.gain, row.baseline, n_points_resample)
        for row in tqdm(df.itertuples(), total=len(df)))
    ecg_data = np.stack([signal for signal, _ in results])

    # Remove repeated ECGs, keeping the first of each set of identical 12-lead recordings
    unique = ~pd.Series([signal_md5 for _, signal_md5 in results]).duplicated()
    print(f'Removing {(~unique).sum()} repeated ECGs')
    df = df[unique].reset_index(drop=True)
    ecg_data = ecg_data[unique.to_numpy()]

    # Filter signals
    ecg_data = filter_ecgs(ecg_data, low_cut=config['low_cut'], high_cut=config['high_cut'], fs=target_fs, order=1)

    # Save data, labels and the description of each row
    print('Saving data...')
    print(ecg_data.shape)
    out_path = config['output_path']
    os.makedirs(out_path, exist_ok=True)
    np.save(join(out_path, 'ecg_data'), ecg_data)
    np.save(join(out_path, 'labels'), df['label'].to_numpy(dtype=float))
    df[['dataset_name', 'record_name', 'label', 'AF', 'AFL', 'pat_id', 'recording_date']].to_csv(
        join(out_path, 'records.csv'), index=False)
    with open(join(out_path, 'preprocessing_config.yaml'), 'w') as file:
        yaml.safe_dump(config, file, sort_keys=False)


def main():
    """
    Pipeline:
    1. Generate metadata.
    2. Load and process ECG data.
    """
    parser = argparse.ArgumentParser(description='ECG - make detection dataset')
    parser.add_argument('--config_path', type=str, required=True, help='Path to the config file')
    args = parser.parse_args()
    with open(args.config_path, 'r') as file:
        config = yaml.safe_load(file)

    df_info = get_information(config['path_original_data'], config['path_ptbxl'])
    get_data(df_info, config)


if __name__ == "__main__":
    main()
