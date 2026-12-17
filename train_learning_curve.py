import os
from os.path import join
import shutil
import sys
import time
from argparse import ArgumentParser

import yaml
import numpy as np
import pandas as pd
import torch
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from torch.utils.data import DataLoader

from architectures import GoodfellowNet
from datasets import EcgDataset
from evaluation import test_metrics
from loss import WBCELoss
from train_model import train_model, model_predictions
from utils import stratified_group_split


def save_preprocessing_config(path_data, output_path, resuming):
    """Copies the preprocessing config saved next to the dataset to the results dir. If the run is resumed, it checks
    instead that the dataset was created with the same preprocessing config as the repetitions already done."""
    name = "preprocessing_config.yaml"
    path_dataset, path_saved = join(os.path.dirname(path_data), name), join(output_path, name)
    if resuming and os.path.exists(path_saved):
        assert os.path.exists(path_dataset), f"{path_dataset} not found, but {path_saved} exists"
        with open(path_dataset, "r") as file_dataset, open(path_saved, "r") as file_saved:
            assert yaml.safe_load(file_dataset) == yaml.safe_load(file_saved), \
                f"{path_dataset} differs from {path_saved}: the dataset has changed since the run was started"
    elif resuming:
        print(f"WARNING: {path_saved} not found, cannot check that the dataset is the one used so far")
    elif os.path.exists(path_dataset):
        shutil.copy(path_dataset, path_saved)
    else:
        print(f"WARNING: {path_dataset} not found, the preprocessing config is not saved with the results")


def main():
    parser = ArgumentParser()
    parser.add_argument("--config_path", help="Path to the config file", type=str)
    args = parser.parse_args()

    # Load the config file
    with open(args.config_path, "r") as file:
        config = yaml.safe_load(file)
    os.makedirs(config["output_path"], exist_ok=True)
    path_metrics = join(config["output_path"], "metrics.csv")
    path_config = join(config["output_path"], "config.yaml")
    # Repetitions already in the metrics file are skipped, so a stopped run can be restarted with the same config
    done = set()
    if os.path.exists(path_metrics):
        with open(path_config, "r") as file:
            assert yaml.safe_load(file) == config, f"{path_config} differs from the current config"
        done = set(pd.read_csv(path_metrics)[["size", "rep"]].itertuples(index=False, name=None))
        print(f"{len(done)} repetitions already done")
    shutil.copy(args.config_path, path_config)  # Save config file to the results dir
    save_preprocessing_config(config["path_data"], config["output_path"], resuming=len(done) > 0)

    # Setting the computation device and the seed of the starting sample
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(config["random_seed"])

    # import signals and labels
    labels = np.load(config["path_labels"])
    data = np.load(config["path_data"], mmap_mode="r")  # only the selected ECGs are loaded in memory
    if data.ndim == 2:  # add the channel dimension
        data = data[:, np.newaxis, :]
    # import patient ids; without a records file each ECG is treated as a different patient
    if config.get("path_records"):
        records = pd.read_csv(config["path_records"])
        assert len(records) == len(labels), "records file and labels have different lengths"
    else:
        records = pd.DataFrame({"pat_id": np.arange(len(labels))})
    rows = np.arange(len(labels))  # row of each ECG in the records file
    groups = records["pat_id"].to_numpy()
    print(f"Dataset: {len(rows)} ECGs from {len(np.unique(groups))} patients")
    # keep the first ECG of each patient (the first row for equal values): the one with the earliest recording date or,
    # if the records file has no dates, with the longest follow-up time
    if config.get("first_ecg_per_patient", False):
        if "recording_date" in records:
            order = pd.to_datetime(records["recording_date"])
        else:
            order = -records["fup_days"]
        order = order.sort_values(kind="stable", na_position="last")
        rows = np.sort(order.index.to_series().groupby(records["pat_id"]).first().to_numpy())
        print(f"First ECG per patient: {len(rows)} ECGs")
    # get random sample of the required size (the whole dataset if n_samples is null), stratified by label and
    # grouped by patient. If n_samples is a list, each sample is drawn from the previous one (e.g. [1000, 500] gives
    # 500 ECGs drawn from the same 1000 ECGs obtained with n_samples: 1000)
    n_samples = config.get("n_samples")
    for n in ([] if n_samples is None else np.atleast_1d(n_samples)):
        sample, _ = stratified_group_split(labels[rows], groups[rows], int(n), rng)
        rows = rows[sample]
        print(f"Sample: {len(rows)} ECGs from {len(np.unique(groups[rows]))} patients")
    data_sample, labels_sample, groups_sample = data[rows], labels[rows], groups[rows]

    assert max(config["sizes"]) < len(rows), f"size {max(config['sizes'])} required, but only {len(rows)} ECGs available"

    start_total = time.time()
    for i_size, size in enumerate(config["sizes"]):  # Loop over sizes
        print(f"--- {size} ---")
        path_res = join(config["output_path"], str(size))  # set results folder's path
        for i_rep in range(config["n_reps"]):  # loop over repetitions
            if (size, i_rep) in done:
                continue
            if i_rep % 10 == 0:
                print(f"\t{i_rep}")
            # Seeds of the repetition, derived from the config seed, the size and the repetition number
            rep_seed = int(np.random.SeedSequence([config["random_seed"], size, i_rep]).generate_state(1)[0])
            rng = np.random.default_rng(rep_seed)
            torch.manual_seed(rep_seed)
            np.random.seed(rep_seed)
            # Train-test split, stratified by label and grouped by patient
            train, test = stratified_group_split(labels_sample, groups_sample, size, rng)
            X_test, y_test = data_sample[test], labels_sample[test]
            # Train-validation split, stratified by label and grouped by patient
            train_part, val_part = stratified_group_split(labels_sample[train], groups_sample[train],
                                                          1 - config["val_frac"], rng)
            train, val = train[train_part], train[val_part]
            X_train, y_train = data_sample[train], labels_sample[train]
            X_val, y_val = data_sample[val], labels_sample[val]
            # Initialize torch datasets
            train_dataset = EcgDataset(X_train, y_train, augment=config["augment"], std_augm=config["std_augm"])
            val_dataset = EcgDataset(X_val, y_val)
            test_dataset = EcgDataset(X_test, y_test)

            start = time.time()
            path_results_rep = join(path_res, f"rep_{i_rep}")  # Create result folder for actual repetition
            os.makedirs(path_results_rep, exist_ok=True)
            # Save prints to a log file
            old_stdout = sys.stdout
            log_file = open(join(path_results_rep, "logfile.log"), "w")
            sys.stdout = log_file
            # Print the total and single sets sizes
            print("Total size in the experiment:", len(labels_sample))
            print("# train samples: ", len(train_dataset), " , AF frac: ", sum(train_dataset.labels) / len(train_dataset))
            print("# test samples: ", len(test_dataset), " , AF frac: ", sum(test_dataset.labels) / len(test_dataset))
            print("# val samples: ", len(val_dataset), " , AF frac: ", sum(val_dataset.labels) / len(val_dataset))
            # Define data loaders for training and testing data in this repetition
            train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=config["batch_size"], shuffle=True,
                                                       drop_last=True)
            val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=512, shuffle=False)
            test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=512, shuffle=False)
            # Initialize model
            model = GoodfellowNet(in_channels=X_train.shape[1], len_input=X_train.shape[2], p_dropout=config["p_dropout"])
            wp = 0.5
            loss = WBCELoss(w_p=wp, w_n=1 - wp)
            optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
            lr_sched = CosineAnnealingWarmRestarts(optimizer, T_0=20, T_mult=2, eta_min=0)
            # -- TRAIN --
            model = train_model(model, train_loader, val_loader, loss, optimizer, device, scheduler=lr_sched,
                                num_epochs=config["n_epochs"], path_res=path_results_rep, patience=config["patience"],
                                min_train_auc=config.get("min_train_auc", 0.0),
                                patience_rules=config.get("patience_rules"))
            # -- TEST --
            predictions, labels_test = model_predictions(model, device, test_loader)
            # save test predictions, with the row of each ECG in the records file
            pd.DataFrame({"row": rows[test], "pat_id": groups_sample[test], "label": labels_test,
                          "prediction": predictions.ravel()}).to_csv(join(path_results_rep, "predictions.csv.gz"),
                                                                     index=False)
            # compute test metrics and append them to the metrics file
            metrics = test_metrics(labels_test, predictions.ravel())
            for name, value in metrics.items():
                print(f"Test {name}: {value}")
            row_metrics = {"size": size, "rep": i_rep, "n_train": len(train), "n_val": len(val), "n_test": len(test),
                           **metrics}
            pd.DataFrame([row_metrics]).to_csv(path_metrics, mode="a", header=not os.path.exists(path_metrics),
                                               index=False)
            print("Elapsed time: ", time.time() - start)
            sys.stdout = old_stdout  # writing logs to the log file
            log_file.close()

    print("total elapsed time:", time.time() - start_total)


if __name__ == '__main__':
    main()
