# Sample size determination for deep learning models: applicability of learning curve fitting methods to ECG signal classification and prediction

Code to generate and fit the learning curves of a convolutional neural network (CNN), i.e. its performance as a function of the sample size, in two tasks based on 10-second ECGs:
- **Detection**: atrial fibrillation or flutter in the ECG (lead I).
- **Prediction**: future onset of atrial fibrillation (12 leads).

For each sample size, the model is trained and tested several times on random splits of the data. Small sizes (_training points_) are used to fit the learning curve, larger ones (_evaluation points_) to check its extrapolation.

## Data
**Detection.** Download the [PhysioNet/CinC Challenge 2021](https://physionet.org/content/challenge-2021/1.0.3/) data into `data/detection/original_data/`, and `ptbxl_database.csv` from [PTB-XL v1.0.1](https://physionet.org/content/ptb-xl/1.0.1/) into `data/detection/`. Only the Chapman-Shaoxing, Ningbo and PTB-XL ECGs are used.

**Prediction.** The dataset cannot be publicly shared.

## Usage
Install the Python packages with `pip install -r requirements.txt`. The settings of each step are in `config_files/`.

1. **Preprocessing**: resamples and filters the ECGs.
   ```
   python preprocessing_detection.py --config_path config_files/preprocessing_detection.yaml
   ```
   Use `preprocessing_prediction.py` and its config for the prediction task, after setting the paths to the data.

2. **Training**: runs all the sample sizes and repetitions of a task (`detection` or `prediction`). If stopped, the same command resumes it.
   ```
   python run_experiments.py --task detection
   ```
   Add `--smoke_test` for a short test. To run a single config file, use `train_learning_curve.py --config_path <config>`.

3. **Results**: discrimination (AUC) and calibration metrics of each repetition are saved in `results/<task>/<run>/metrics.csv`. `python collect_results.py` creates a table for each metric, with sample sizes as columns.

4. **Learning curve fitting**: R code in `learning_curve_fitting/` (requires JAGS). The main script is `ML_sample_size_main.R`.

## Reference
E. Giusti, A. Porreca, G. Baj, I. Gandin, G. Barbati, D. Pacella, _Sample size determination for deep learning models: applicability of learning curve fitting methods to ECG signal classification and prediction_, Under Review
