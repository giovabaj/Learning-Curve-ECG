import numpy as np
import statsmodels.api as sm
from sklearn.metrics import roc_auc_score, brier_score_loss
from calzone.metrics import lowess_regression_analysis, cox_regression_analysis


METRIC_NAMES = ["auc", "brier", "ici", "cox_slope", "cox_intercept"]


def test_metrics(labels, predictions):
    """
    Computes discrimination and calibration metrics of binary predictions.
    :param labels: True binary labels.
    :param predictions: Predicted probabilities of the positive class.
    :return: Dictionary with (1) the ROC-AUC (2) the Brier score (3) the Integrated Calibration Index (ICI, Austin and
    Steyerberg, 2019), i.e. the mean absolute difference between predicted probabilities and the LOWESS calibration curve
    (4) the calibration slope, from the logistic regression of the labels on the logit of the predictions (5) the
    calibration intercept (calibration-in-the-large), from the same regression with the slope fixed to 1. The Cox slope
    and intercept are NaN if the logistic regression cannot be fitted.
    """
    labels = np.asarray(labels).astype(int)
    predictions = np.asarray(predictions, dtype=float)
    probabilities = np.column_stack([1 - predictions, predictions])  # (n_samples, n_classes) as required by calzone
    ici, _, _ = lowess_regression_analysis(labels, probabilities, class_to_calculate=1)
    try:
        cox_slope, _, _, _ = cox_regression_analysis(labels, probabilities, class_to_calculate=1)
        # intercept with the slope fixed to 1: the logit of the predictions is the offset of the regression. It gives the
        # result of cox_regression_analysis with fix_slope=True, which does not work with recent versions of statsmodels
        clipped = np.clip(predictions, 1e-7, 1 - 1e-7)
        cox_intercept = sm.GLM(labels, np.ones(len(labels)), family=sm.families.Binomial(),
                               offset=np.log(clipped / (1 - clipped))).fit().params[0]
    except Exception as error:
        print(f"Cox regression failed: {error}")
        cox_slope, cox_intercept = np.nan, np.nan
    return {
        "auc": roc_auc_score(labels, predictions),
        "brier": brier_score_loss(labels, predictions),
        "ici": ici,
        "cox_slope": cox_slope,
        "cox_intercept": cox_intercept,
    }
