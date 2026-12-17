import matplotlib.pyplot as plt
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             precision_recall_fscore_support)


def classification_metrics(y_true, y_pred) -> dict:
    precision, recall, f_score, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0)
    return {"accuracy": accuracy_score(y_true, y_pred),
            "precision": precision, "recall": recall, "f_score": f_score}


def plot_confusion(y_true, y_pred, title="", ax=None):
    ax = ax or plt.gca()
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, ax=ax, cmap="Blues", colorbar=False, xticks_rotation=90
    )
    ax.set_title(title)
