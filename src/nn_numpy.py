"""Simple MLP built with NumPy only (ReLU hidden layers + softmax output)."""
import copy
from dataclasses import dataclass, field

import numpy as np


@dataclass
class TrainingHistory:
    train_loss: list = field(default_factory=list)
    val_loss: list = field(default_factory=list)
    train_acc: list = field(default_factory=list)
    val_acc: list = field(default_factory=list)
    stopped_epoch: int | None = None
    best_epoch: int | None = None
    best_val_loss: float = float("inf")


def relu(z):
    return np.maximum(0.0, z)


def relu_derivative(z):
    return (z > 0.0).astype(z.dtype, copy=False)


def softmax(z):
    # subtract row max first so exp() doesn't blow up
    shifted = z - np.max(z, axis=1, keepdims=True)
    exp_z = np.exp(shifted)
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)


def one_hot(y, num_classes):
    out = np.zeros((len(y), num_classes), dtype=np.float64)
    out[np.arange(len(y)), y] = 1.0
    return out


class NumpyNeuralNetwork:
    def __init__(self, layer_sizes, learning_rate=0.01, l2_lambda=0.0, seed=42):
        self.layer_sizes = layer_sizes
        self.learning_rate = learning_rate
        self.l2_lambda = l2_lambda
        self.seed = seed

        self.rng = np.random.default_rng(seed)
        self.weights = []
        self.biases = []
        self._init_parameters()

    def _init_parameters(self):
        # He init works better with ReLU
        self.weights = []
        self.biases = []
        for n_in, n_out in zip(self.layer_sizes[:-1], self.layer_sizes[1:]):
            std = np.sqrt(2.0 / n_in)
            self.weights.append(self.rng.normal(0.0, std, size=(n_in, n_out)))
            self.biases.append(np.zeros((1, n_out), dtype=np.float64))

    def forward(self, X):
        a = X
        activations = [X]
        zs = []

        for W, b in zip(self.weights[:-1], self.biases[:-1]):
            z = a @ W + b
            a = relu(z)
            zs.append(z)
            activations.append(a)

        z_out = a @ self.weights[-1] + self.biases[-1]
        probs = softmax(z_out)
        zs.append(z_out)
        activations.append(probs)

        return probs, {"A": activations, "Z": zs}

    def compute_loss(self, probs, y):
        n = len(y)
        p_true = np.clip(probs[np.arange(n), y], 1e-12, 1.0)
        loss = -np.mean(np.log(p_true))

        if self.l2_lambda > 0.0:
            l2 = 0.5 * self.l2_lambda * sum(np.sum(W * W) for W in self.weights) / n
            loss += l2

        return float(loss)

    def backward(self, y, cache):
        n_layers = len(self.weights)
        n = len(y)
        n_classes = self.layer_sizes[-1]

        grads_W = [None] * n_layers
        grads_b = [None] * n_layers

        # softmax + cross-entropy derivative simplifies to this
        probs = cache["A"][-1]
        dz = (probs - one_hot(y, n_classes)) / n

        for i in range(n_layers - 1, -1, -1):
            a_prev = cache["A"][i]
            dW = a_prev.T @ dz
            if self.l2_lambda > 0.0:
                dW += (self.l2_lambda / n) * self.weights[i]
            db = np.sum(dz, axis=0, keepdims=True)

            grads_W[i] = dW
            grads_b[i] = db

            if i > 0:
                da_prev = dz @ self.weights[i].T
                dz = da_prev * relu_derivative(cache["Z"][i - 1])

        return grads_W, grads_b

    def _update_parameters(self, grads_W, grads_b):
        for W, dW, b, db in zip(self.weights, grads_W, self.biases, grads_b):
            W -= self.learning_rate * dW
            b -= self.learning_rate * db

    def fit(self, X_train, y_train, X_val=None, y_val=None,
            epochs=200, batch_size=32, patience=None, min_delta=0.0):
        """Train with mini-batch gradient descent and optional early stopping.

        Each epoch shuffles the training set, splits it into chunks of
        `batch_size`, and runs forward -> backward -> parameter update per chunk.
        """
        X_train = np.asarray(X_train, dtype=np.float64)
        y_train = np.asarray(y_train, dtype=np.int64)
        has_val = X_val is not None and y_val is not None
        if has_val:
            X_val = np.asarray(X_val, dtype=np.float64)
            y_val = np.asarray(y_val, dtype=np.int64)

        history = TrainingHistory()
        best_weights = None
        best_biases = None
        wait = 0
        n = len(X_train)

        for epoch in range(1, epochs + 1):
            # shuffle once per epoch so every mini-batch has a fresh mix of genres
            perm = self.rng.permutation(n)
            X_shuf = X_train[perm]
            y_shuf = y_train[perm]

            # mini-batch gradient descent: update weights after each slice of batch_size
            for start in range(0, n, batch_size):
                xb = X_shuf[start:start + batch_size]
                yb = y_shuf[start:start + batch_size]
                _, cache = self.forward(xb)
                grads_W, grads_b = self.backward(yb, cache)
                self._update_parameters(grads_W, grads_b)

            train_probs, _ = self.forward(X_train)
            history.train_loss.append(self.compute_loss(train_probs, y_train))
            history.train_acc.append(
                float(np.mean(np.argmax(train_probs, axis=1) == y_train))
            )

            if has_val:
                val_probs, _ = self.forward(X_val)
                val_loss = self.compute_loss(val_probs, y_val)
                val_acc = float(np.mean(np.argmax(val_probs, axis=1) == y_val))
                history.val_loss.append(val_loss)
                history.val_acc.append(val_acc)

                if patience is not None:
                    if val_loss < history.best_val_loss - min_delta:
                        history.best_val_loss = val_loss
                        history.best_epoch = epoch
                        best_weights = copy.deepcopy(self.weights)
                        best_biases = copy.deepcopy(self.biases)
                        wait = 0
                    else:
                        wait += 1
                        if wait >= patience:
                            history.stopped_epoch = epoch
                            break

        if best_weights is not None:
            self.weights = best_weights
            self.biases = best_biases

        return history

    def predict_proba(self, X):
        probs, _ = self.forward(np.asarray(X, dtype=np.float64))
        return probs

    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)

    def score(self, X, y):
        return float(np.mean(self.predict(X) == np.asarray(y)))
