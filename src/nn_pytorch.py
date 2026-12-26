"""Same MLP as nn_numpy.py, written with PyTorch for the bonus part."""
import copy

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .nn_numpy import TrainingHistory


class TorchMLP(nn.Module):
    def __init__(self, layer_sizes, seed=42):
        super().__init__()
        torch.manual_seed(seed)

        layers = []
        for i, (n_in, n_out) in enumerate(zip(layer_sizes[:-1], layer_sizes[1:])):
            linear = nn.Linear(n_in, n_out)
            nn.init.kaiming_normal_(linear.weight, nonlinearity="relu")
            nn.init.zeros_(linear.bias)
            layers.append(linear)
            if i < len(layer_sizes) - 2:
                layers.append(nn.ReLU())

        self.net = nn.Sequential(*layers)

    def forward(self, x):
        # no softmax here since CrossEntropyLoss already does it
        return self.net(x)


class PyTorchNeuralNetwork:
    def __init__(self, layer_sizes, learning_rate=0.01, weight_decay=0.0, seed=42):
        self.layer_sizes = layer_sizes
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.seed = seed
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.model = TorchMLP(layer_sizes, seed=seed).to(self.device)
        self.criterion = nn.CrossEntropyLoss()

    def _to_tensors(self, X, y):
        X_t = torch.tensor(np.asarray(X, dtype=np.float32), device=self.device)
        y_t = torch.tensor(np.asarray(y, dtype=np.int64), device=self.device)
        return X_t, y_t

    @torch.no_grad()
    def _evaluate(self, X_t, y_t):
        self.model.eval()
        logits = self.model(X_t)
        loss = float(self.criterion(logits, y_t).item())
        acc = float((logits.argmax(dim=1) == y_t).float().mean().item())
        return loss, acc

    def fit(self, X_train, y_train, X_val=None, y_val=None,
            epochs=200, batch_size=32, patience=None, min_delta=0.0):
        torch.manual_seed(self.seed)
        X_train_t, y_train_t = self._to_tensors(X_train, y_train)
        has_val = X_val is not None and y_val is not None
        if has_val:
            X_val_t, y_val_t = self._to_tensors(X_val, y_val)

        loader = DataLoader(
            TensorDataset(X_train_t, y_train_t),
            batch_size=batch_size,
            shuffle=True,
        )
        optimizer = torch.optim.SGD(
            self.model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )

        history = TrainingHistory()
        best_state = None
        wait = 0

        for epoch in range(1, epochs + 1):
            # mini-batch gradient descent (DataLoader shuffles and yields batch_size chunks)
            self.model.train()
            for xb, yb in loader:
                optimizer.zero_grad()
                loss = self.criterion(self.model(xb), yb)
                loss.backward()
                optimizer.step()

            train_loss, train_acc = self._evaluate(X_train_t, y_train_t)
            history.train_loss.append(train_loss)
            history.train_acc.append(train_acc)

            if has_val:
                val_loss, val_acc = self._evaluate(X_val_t, y_val_t)
                history.val_loss.append(val_loss)
                history.val_acc.append(val_acc)

                if patience is not None:
                    if val_loss < history.best_val_loss - min_delta:
                        history.best_val_loss = val_loss
                        history.best_epoch = epoch
                        best_state = copy.deepcopy(self.model.state_dict())
                        wait = 0
                    else:
                        wait += 1
                        if wait >= patience:
                            history.stopped_epoch = epoch
                            break

        if best_state is not None:
            self.model.load_state_dict(best_state)

        return history

    @torch.no_grad()
    def predict(self, X):
        self.model.eval()
        X_t = torch.tensor(np.asarray(X, dtype=np.float32), device=self.device)
        return self.model(X_t).argmax(dim=1).cpu().numpy()

    def score(self, X, y):
        return float(np.mean(self.predict(X) == np.asarray(y)))
