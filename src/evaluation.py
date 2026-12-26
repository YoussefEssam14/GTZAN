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


def plot_loss_curves(history, title="", ax=None):
    ax = ax or plt.gca()
    epochs = range(1, len(history.train_loss) + 1)
    ax.plot(epochs, history.train_loss, label="Train loss")
    if history.val_loss:
        ax.plot(epochs, history.val_loss, label="Val loss")
    if history.stopped_epoch is not None:
        ax.axvline(
            history.stopped_epoch,
            color="crimson",
            linestyle="--",
            label=f"Stopped (epoch {history.stopped_epoch})",
        )
    if history.best_epoch is not None:
        ax.axvline(
            history.best_epoch,
            color="seagreen",
            linestyle=":",
            label=f"Best val (epoch {history.best_epoch})",
        )
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-entropy loss")
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.25)
