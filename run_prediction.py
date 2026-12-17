"""
Runs the experiments of the prediction task.

Example: python run_prediction.py --smoke_test    (short test of the extreme sizes, to be run first)
         python run_prediction.py                 (full runs; if stopped, the same command resumes them)
"""
import argparse
import os
import shutil
from os.path import join

import yaml

from run_all import run

CONFIGS = [
    "config_files/prediction_train_points.yaml",
    "config_files/prediction_eval_points.yaml",
]
SMOKE_PATH = "results/smoke_test_prediction"
SMOKE_SETTINGS = {"n_reps": 1, "n_epochs": 2, "patience": 1}


def smoke_test():
    """Runs the smallest and largest size of each config, with one repetition and two epochs, writing the results in
    SMOKE_PATH. The sizes in between run the same code and do not need more memory."""
    shutil.rmtree(SMOKE_PATH, ignore_errors=True)
    os.makedirs(SMOKE_PATH)
    for config_path in CONFIGS:
        with open(config_path, "r") as file:
            config = yaml.safe_load(file)
        name = os.path.splitext(os.path.basename(config_path))[0]
        config.update(SMOKE_SETTINGS, sizes=[min(config["sizes"]), max(config["sizes"])],
                      output_path=join(SMOKE_PATH, name))
        path_smoke_config = join(SMOKE_PATH, f"{name}.yaml")
        with open(path_smoke_config, "w") as file:
            yaml.safe_dump(config, file)
        run(path_smoke_config)
    print("Smoke test passed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Experiments of the prediction task')
    parser.add_argument('--smoke_test', action='store_true', help='Run only a short test of the extreme sizes')
    if parser.parse_args().smoke_test:
        smoke_test()
    else:
        for path in CONFIGS:
            run(path)
