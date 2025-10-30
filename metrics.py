import torch
from torch import nn
import torch.nn.functional as F
from sklearn.metrics import f1_score, recall_score, precision_score
import numpy as np


class MetricHandler(nn.Module):
    def __init__(self):
        super().__init__()

        self.metrics = {"Loss": [], "Acc": [], "F1": [], "Recall": [], "Precision": []}

    def update_metrics(self, out_eval, y_eval, loss):
        if out_eval.dim() > 1:  # multiclass
            preds = out_eval.argmax(1)
            targets = y_eval
        else:  # binary class (flatten arrays)
            preds = (out_eval > 0.5).float()
            targets = y_eval

        self.metrics["Acc"].append((preds == targets).cpu().numpy().mean())
        # micro: avregares TP and FP globally, but then (apparently) all metrics will give the same value
        f1_metric = f1_score(
            targets.cpu().numpy(),
            preds.cpu().numpy(),
            average="macro",
            zero_division=0.0,
        )
        # zero division: class label does not exist (TP=0) and/or was not predicted at all
        recall = recall_score(
            targets.cpu().numpy(),
            preds.cpu().numpy(),
            average="macro",
            zero_division=np.nan,
        )
        # zero division: class label didn't exist in that batch
        precision = precision_score(
            targets.cpu().numpy(),
            preds.cpu().numpy(),
            average="macro",
            zero_division=0.0,
        )
        # zero division: class label existed as GT, but the model never predicted it. So the recall would be super low, but the
        # precision would be nan (if zero_division = none) and not counted for the macro average (across classes), which would
        # make the precision higher than it should

        self.metrics["F1"].append(f1_metric)
        self.metrics["Recall"].append(recall)
        self.metrics["Precision"].append(precision)
        self.metrics["Loss"].append(loss)
        del loss, precision, recall, f1_metric

    def reset_metrics(self):
        self.metrics = {"Loss": [], "Acc": [], "F1": [], "Recall": [], "Precision": []}

    def get_metrics(self):
        return self.metrics