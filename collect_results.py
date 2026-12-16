import os
from os.path import join
import pandas as pd
from evaluation import METRIC_NAMES


def main():
    """
    For each task and type of run, reads the metrics file and saves one CSV file per metric with repetitions as rows
    and sizes as columns (e.g. results/detection/train_points/auc.csv).
    """
    for task in ["detection", "prediction"]:
        for run in ["train_points", "eval_points"]:
            path = join("results", task, run)
            path_metrics = join(path, "metrics.csv")
            if not os.path.exists(path_metrics):
                print(f"{path_metrics} not found")
                continue
            metrics = pd.read_csv(path_metrics)
            for name in METRIC_NAMES:
                table = metrics.pivot(index="rep", columns="size", values=name)
                table.to_csv(join(path, f"{name}.csv"), index=False)
            print(f"{path}: {metrics.groupby('size').size().to_dict()} repetitions per size")


if __name__ == "__main__":
    main()
