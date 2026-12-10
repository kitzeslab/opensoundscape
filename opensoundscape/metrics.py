#!/usr/bin/env python
"""Evaluation metrics for single- and multi-target classification outputs"""

import pandas as pd

# from scipy.sparse import csr_matrix
import numpy as np

try:
    import sklearn.metrics as M
except ImportError as exc:  # scikit-learn is an optional dependency of the "ml" extra
    raise ImportError(
        "opensoundscape.metrics requires scikit-learn; install it with "
        "`pip install scikit-learn` or `pip install opensoundscape[ml]`"
    ) from exc


def _is_torch_tensor(x):
    """True for torch.Tensor, without importing torch (a tensor can only exist if it was)"""
    return hasattr(x, "detach") and hasattr(x, "numpy") and hasattr(x, "cpu")


def _scores_to_float32_array(scores):
    """convert scores (DataFrame, ndarray, list, torch.Tensor) to a 2d float32 array

    Returns:
        (array, return_type, df) where return_type is one of "pandas", "numpy", "list",
        "torch" and df is the original DataFrame (or None)
    """
    if isinstance(scores, pd.DataFrame):
        return scores.values.astype(np.float32), "pandas", scores
    elif isinstance(scores, np.ndarray):
        return scores.astype(np.float32), "numpy", None
    elif isinstance(scores, list):
        return np.asarray(scores, dtype=np.float32), "list", None
    elif _is_torch_tensor(scores):
        return scores.detach().cpu().numpy().astype(np.float32), "torch", None
    raise ValueError(
        f"Expected input type numpy.ndarray, torch.Tensor, list, "
        f"or pandas.DataFrame. Got {type(scores)}."
    )


def _format_predictions(preds, return_type, df):
    """return predictions (np.ndarray) as the same type as the input scores"""
    if return_type == "pandas":
        return pd.DataFrame(preds, index=df.index, columns=df.columns)
    elif return_type == "numpy":
        return preds
    elif return_type == "list":
        return preds.tolist()
    import torch  # input was a torch.Tensor, so torch is installed

    return torch.from_numpy(preds)


def predict_single_target_labels(scores):
    """Generate boolean single target predicted labels from continuous scores

    For each row, the single highest scoring class will be labeled 1 and
    all other classes will be labeled 0.

        Args:
        scores: 2d np.array, 2d list, 2d torch.Tensor, or pd.DataFrame
            containing continuous scores

    Returns: boolean value where each row has 1 for the highest scoring class and
    0 for all other classes. Returns same datatype as input.

    See also: predict_multi_target_labels

    """
    scores, return_type, df = _scores_to_float32_array(scores)

    # one-hot encode the index of the highest-scoring class
    preds = np.zeros(scores.shape, dtype=np.int64)
    preds[np.arange(len(scores)), scores.argmax(1)] = 1

    return _format_predictions(preds, return_type, df)


def predict_multi_target_labels(scores, threshold):
    """Generate boolean multi-target predicted labels from continuous scores

    For each sample, each class score is compared to a threshold. Any
    class can be predicted 1 or 0, independent of other
    classes.

        Note: threshold can be a single value or list of per-class thresholds

    Args:
        scores: 2d np.array, 2d list, 2d torch.Tensor, or pd.DataFrame
            containing continuous scores
        threshold: a number or list of numbers with a threshold for each class
            - if a single number, used as a threshold for all classes (columns)
            - if a list, length should match number of columns in scores. Each
                value in the list will be used as a threshold for each respective
                class (column).

    Returns: 1/0 values with 1 if score exceeded threshold and 0 otherwise

    See also: predict_single_target_labels
    """
    scores, return_type, df = _scores_to_float32_array(scores)

    # will make predictions for either a single threshold value
    # or list of class-specific threshold values
    # the threshold should either be a list of numbers or a single number
    if _is_torch_tensor(threshold):
        threshold = threshold.detach().cpu().numpy()
    if isinstance(threshold, (np.ndarray, list, tuple)):
        assert len(threshold) == 1 or len(threshold) == len(scores[0]), (
            "threshold must be a single value, or have "
            "the same number of values as there are classes"
        )
        threshold = np.asarray(threshold, dtype=np.float32)
    elif not type(threshold) in [float, np.float32, np.float64, int]:
        raise ValueError(
            f"threshold must be a single number or "
            f"a list/torch.Tensor/tuple/np.array of numbers with one "
            f"threshold per class. Got type {type(threshold)}"
        )

    # predict 0/1 based on a fixed threshold or per-class threshold
    preds = (scores >= threshold).astype(np.int32)

    return _format_predictions(preds, return_type, df)


def multi_target_metrics(targets, scores, class_names, threshold):
    """generate various metrics for a set of scores and labels (targets)

    Args:
        targets: 0/1 labels in 2d array
        scores: continuous values in 2d array
        class_names: list of strings
        threshold: scores >= threshold result in prediction of 1,
            while scores < threshold result in prediction of 0

    Returns:
        metrics_dict: dictionary of various overall and per-class metrics
        - precision, recall, F1 are np.nan if no 1-labels for a class
        - au_roc, avg_precision are np.nan if all labels are either 0 or 1

        Definitions:
        - au_roc: area under the receiver operating characteristic curve
        - avg_precision: average precision (same as area under PR curve)
        - Jaccard: Jaccard similarity coefficient score (intersection over union)
        - hamming_loss: fraction of labels that are incorrectly predicted

    """
    metrics_dict = {}

    preds = predict_multi_target_labels(scores=scores, threshold=threshold)

    # Store per-class precision, recall, and f1
    class_pre, class_rec, class_f1, support = M.precision_recall_fscore_support(
        targets, preds, average=None, zero_division=0
    )

    for i, class_i in enumerate(class_names):
        n = support[i]  # number of samples for this class

        # au_roc and avg precision are not defined if all samples are from one class
        try:
            rocauc = M.roc_auc_score(np.array(targets)[:, i], np.array(scores)[:, i])
            avgp = M.average_precision_score(
                np.array(targets)[:, i], np.array(scores)[:, i]
            )
        except ValueError:
            rocauc = np.nan
            avgp = np.nan

        metrics_dict.update(
            {
                class_i: {
                    "au_roc": rocauc,
                    "avg_precision": avgp,
                    "precision": class_pre[i] if n > 0 else np.nan,
                    "recall": class_rec[i] if n > 0 else np.nan,
                    "f1": class_f1[i] if n > 0 else np.nan,
                    "support": n,
                }
            }
        )

    # macro scores are averaged across classes
    metrics_dict["precision"] = class_pre.mean()
    metrics_dict["recall"] = class_rec.mean()
    metrics_dict["f1"] = class_f1.mean()

    try:
        metrics_dict["jaccard"] = M.jaccard_score(targets, preds, average="macro")
    except ValueError:
        metrics_dict["jaccard"] = np.nan
    try:
        metrics_dict["hamming_loss"] = M.hamming_loss(targets, preds)
    except ValueError:
        metrics_dict["hamming_loss"] = np.nan
    try:
        metrics_dict["map"] = M.average_precision_score(
            targets, scores, average="macro"
        )
    except ValueError:
        metrics_dict["map"] = np.nan
    try:
        metrics_dict["au_roc"] = M.roc_auc_score(targets, scores, average="macro")
    except ValueError:
        metrics_dict["au_roc"] = np.nan

    return metrics_dict


def single_target_metrics(targets, scores):
    """generate various metrics for a set of scores and labels (targets)

    Predicts 1 for the highest scoring class per sample and 0 for
    all other classes.

    Args:
        targets: 0/1 labels in 2d array
        scores: continuous values in 2d array

    Returns:
        metrics_dict: dictionary of various overall and per-class metrics

    """
    if max(np.sum(targets, 1)) > 1:
        raise ValueError(
            "Labels were not single target! "
            "Use multi-target classifier if multiple classes can be present "
            "in a single sample."
        )

    metrics_dict = {}

    preds = predict_single_target_labels(scores=scores)

    # Confusion matrix requires numbered-class not one-hot labels
    t = np.argmax(targets, 1)
    p = np.argmax(preds, 1)
    metrics_dict["confusion_matrix"] = M.confusion_matrix(t, p)

    # precision, recall, and f1
    pre, rec, f1, _ = M.precision_recall_fscore_support(
        targets, preds, average=None, zero_division=0
    )
    metrics_dict.update({"precision": pre[1], "recall": rec[1], "f1": f1[1]})

    try:
        metrics_dict["jaccard"] = M.jaccard_score(targets, preds, average="macro")
    except ValueError:
        metrics_dict["jaccard"] = np.nan
    try:
        metrics_dict["hamming_loss"] = M.hamming_loss(targets, preds)
    except ValueError:
        metrics_dict["hamming_loss"] = np.nan

    return metrics_dict
