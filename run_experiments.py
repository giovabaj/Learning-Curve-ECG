"""
Runs all the experiments of a task, one config file after the other.

Example: python run_experiments.py --task prediction --smoke_test   (short test, to be run first)
         python run_experiments.py --task prediction                (full runs; if stopped, the same command resumes them)
"""
import argparse
import os
import shutil
import subprocess
import sys
from os.path import join

import yaml

CONFIGS = {
    "detection": [
        "config_files/detection_train_points.yaml",
        "config_files/detection_train_points_500.yaml",
        "config_files/detection_eval_points.yaml",
    ],
    "prediction": [
        "config_files/prediction_train_points.yaml",
        "config_files/prediction_eval_points.yaml",
    ],
}
SMOKE_SETTINGS = {"n_reps": 1, "n_epochs": 2, "patience": 1}


def run(config_path):
    """Runs train_learning_curve.py with the given config file and stops if the run fails."""
    print(f"=== {config_path} ===", flush=True)
    subprocess.run([sys.executable, "train_learning_curve.py", "--config_path", config_path], check=True)


def smoke_test(task):
    """Runs the smallest and largest size of each config, with one repetition and two epochs, writing the results in
    results/smoke_test_<task>. The sizes in between run the same code and do not need more memory."""
    smoke_path = f"results/smoke_test_{task}"
    shutil.rmtree(smoke_path, ignore_errors=True)
    os.makedirs(smoke_path)
    for config_path in CONFIGS[task]:
        with open(config_path, "r") as file:
            config = yaml.safe_load(file)
        name = os.path.splitext(os.path.basename(config_path))[0]
        config.update(SMOKE_SETTINGS, sizes=[min(config["sizes"]), max(config["sizes"])],
                      output_path=join(smoke_path, name))
        path_smoke_config = join(smoke_path, f"{name}.yaml")
        with open(path_smoke_config, "w") as file:
            yaml.safe_dump(config, file)
        run(path_smoke_config)
    print("Smoke test passed", flush=True)


def main():
    parser = argparse.ArgumentParser(description='Experiments of a task')
    parser.add_argument('--task', choices=list(CONFIGS), required=True)
    parser.add_argument('--smoke_test', action='store_true', help='Run only a short test of the extreme sizes')
    args = parser.parse_args()
    if args.smoke_test:
        smoke_test(args.task)
    else:
        for config_path in CONFIGS[args.task]:
            run(config_path)


if __name__ == "__main__":
    main()
