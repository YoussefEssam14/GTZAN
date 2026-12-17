from itertools import product

import pandas as pd
from sklearn.metrics import accuracy_score


def tune(make_model, grid: dict, splits):
    """Tune parameters on the validation set"""
    best_model, best_accuracy, rows = None, -1.0, []
    for values in product(*grid.values()):
        params = dict(zip(grid.keys(), values))
        try:
            model = make_model(**params).fit(splits.X_train, splits.y_train)
            predictions = model.predict(splits.X_val)
        except ValueError:
            # DBSCAN marked every training sample as noise, so it cannot predict.
            continue
        accuracy = accuracy_score(splits.y_val, predictions)
        rows.append({**params, "val_accuracy": accuracy})
        if accuracy > best_accuracy:
            best_model, best_accuracy = model, accuracy
    return best_model, pd.DataFrame(rows)
