import os
from os.path import join
import shutil
import sys
import time
from argparse import ArgumentParser

import yaml
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import torch
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from torch.utils.data import DataLoader

from architectures import GoodfellowNet
from datasets import EcgDataset
from loss import WBCELoss
from train_model import train_model, model_predictions
from utils import stratified_group_split


def main():
    parser = ArgumentParser()
    parser.add_argument("--config_path", help="Path to the config file", type=str)
    args = parser.parse_args()

    # Load the config file
    with open(args.config_path, "r") as file:
        config = yaml.safe_load(file)
    os.makedirs(config["output_path"], exist_ok=True)
    shutil.copy(args.config_path, join(config["output_path"], "config.yaml"))  # Save config file to the results dir

    # Setting the computation device and seeds
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(config["random_seed"])
    np.random.seed(config["random_seed"])
    rng = np.random.default_rng(config["random_seed"])

    # import signals and labels
    labels = np.load(config["path_labels"])
    data = np.load(config["path_data"])
    if data.ndim == 2:  # add the channel dimension
        data = data[:, np.newaxis, :]
    # import patient ids; without a records file each ECG is treated as a different patient
    if config.get("path_records"):
        records = pd.read_csv(config["path_records"])
        assert len(records) == len(labels), "records file and labels have different lengths"
    else:
        records = pd.DataFrame({"pat_id": np.arange(len(labels))})
    # keep the last ECG of each patient by recording date (the last row for equal dates)
    if config.get("last_ecg_per_patient", False):
        dates = pd.to_datetime(records["recording_date"])
        last_per_patient = np.sort(dates.sort_values(kind="stable").index.to_series()
                                   .groupby(records["pat_id"]).last().to_numpy())
        data, labels, records = data[last_per_patient], labels[last_per_patient], records.iloc[last_per_patient]
    groups = records["pat_id"].to_numpy()
    print(f"{len(labels)} ECGs from {len(np.unique(groups))} patients")
    # get random sample of the required size (the whole dataset if n_samples is null), stratified by label and
    # grouped by patient
    if config.get("n_samples"):
        sample, _ = stratified_group_split(labels, groups, config["n_samples"], rng)
    else:
        sample = np.arange(len(labels))
    data_sample, labels_sample, groups_sample = data[sample], labels[sample], groups[sample]

    start_total = time.time()
    for i_size, size in enumerate(config["sizes"]):  # Loop over sizes
        print(f"--- {size} ---")
        auc = np.zeros(config["n_reps"])  # initialize npy array with AUC values
        path_res = join(config["output_path"], str(size))  # set results folder's path
        for i_rep in range(config["n_reps"]):  # loop over repetitions
            if i_rep % 10 == 0:
                print(f"\t{i_rep}")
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
            path_results_fold = join(path_res, f"fold_{i_rep}")  # Create result folder for actual cv fold
            if not os.path.exists(path_results_fold):
                os.makedirs(path_results_fold)
            # Save prints to a log file
            old_stdout = sys.stdout
            log_file = open(join(path_results_fold, "logfile.log"), "w")
            sys.stdout = log_file
            # Print the total and single sets sizes
            print("Total size in the experiment:", len(labels_sample))
            print("# train samples: ", len(train_dataset), " , AF frac: ", sum(train_dataset.labels) / len(train_dataset))
            print("# test samples: ", len(test_dataset), " , AF frac: ", sum(test_dataset.labels) / len(test_dataset))
            print("# val samples: ", len(val_dataset), " , AF frac: ", sum(val_dataset.labels) / len(val_dataset))
            # Define data loaders for training and testing data in this fold
            train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=config["batch_size"], shuffle=True,
                                                       drop_last=True)
            val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=1024, shuffle=False)
            test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=1024, shuffle=False)
            # Initialize model
            model = GoodfellowNet(in_channels=X_train.shape[1], len_input=X_train.shape[2], p_dropout=config["p_dropout"])
            wp = 0.5
            loss = WBCELoss(w_p=wp, w_n=1 - wp)
            optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
            lr_sched = CosineAnnealingWarmRestarts(optimizer, T_0=20, T_mult=2, eta_min=0)
            # -- TRAIN --
            model = train_model(model, train_loader, val_loader, loss, optimizer, device, scheduler=lr_sched,
                                num_epochs=config["n_epochs"], path_res=path_results_fold, patience=config["patience"])
            # -- TEST --
            predictions, labels_test = model_predictions(model, device, test_loader)
            # save results and compute metrics
            np.save(join(path_results_fold, "predictions_test"), predictions)
            np.save(join(path_results_fold, "labels_test"), labels_test)
            auc[i_rep] = roc_auc_score(labels_test, predictions)
            print("Elapsed time: ", time.time() - start)
            sys.stdout = old_stdout  # writing logs to the log file
            log_file.close()
        # Save test AUC values for all itarations
        np.save(join(path_res, "auc_test"), auc)

    print("total elapsed time:", time.time() - start_total)


if __name__ == '__main__':
    main()
