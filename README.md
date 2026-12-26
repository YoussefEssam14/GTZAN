# GTZAN

My code for the Intro to AI assignments on `features_30_sec.csv` (1000 clips, 10 genres, 57 features after dropping `filename` and `length`).

Every model uses the same 70 / 15 / 15 stratified split with seed 42 (700 train, 150 val, 150 test). Scaling is fit on the training set only so nothing leaks from val or test.

## What's where

- `src/data_loader.py` - loads the csv, splits it, and has `prepare_nn_data()` for scaling and label encoding
- `src/models.py` - Lab 4 stuff (softmax, kmeans, dbscan)
- `src/nn_numpy.py` - MLP from scratch with just numpy (ReLU, softmax, cross-entropy, optional L2, mini-batch SGD, early stopping)
- `src/nn_pytorch.py` - same network in pytorch for the bonus
- `src/evaluation.py` - metrics, confusion matrix, loss plot helper
- `notebooks/load_and_explore.ipynb` - quick look at the dataset
- `notebooks/softmax.ipynb` - Lab 4 softmax regression
- `notebooks/k-means_and_dbscan.ipynb` - Lab 4 K-Means and DBSCAN clustering classifiers
- `notebooks/compare_and_discuss.ipynb` - compares the Lab 4 models
- `notebooks/neural_network_numpy.ipynb` - tuning on val, loss curves with and without early stopping, test accuracy vs softmax
- `notebooks/neural_network_pytorch.ipynb` - pytorch run with the same settings and a comparison table/plot
- `results/` - plots, csv, and the saved json configs

## Running it

If you're using the repo's venv:

```bash
.venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/neural_network_numpy.ipynb
.venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/neural_network_pytorch.ipynb
```

Or just open the two notebooks in VS Code / Jupyter and pick `.venv`. PyTorch CPU is already installed there.

## Settings I ended up using

Picked these from the validation set grid in the numpy notebook:

- layers: `57 -> 128 -> 64 -> 10`
- lr: `0.02`
- batch size: `32`
- L2: `0.05` (in pytorch that's `weight_decay = 0.05 / 32`)
- patience: `20` (max `250` epochs)
- He / Kaiming normal init, zero biases, seed `42`

## Test results (150 clips)

| model | acc | precision | recall | f1 |
| --- | ---: | ---: | ---: | ---: |
| Softmax (Lab 4) | 0.7600 | 0.7713 | 0.7600 | 0.7615 |
| K-Means (Lab 4) | 0.6400 | 0.6519 | 0.6400 | 0.6411 |
| DBSCAN (Lab 4) | 0.4333 | 0.4902 | 0.4333 | 0.3805 |
| NumPy NN (stopped 84, best 64) | 0.7133 | 0.7210 | 0.7133 | 0.7134 |
| PyTorch NN (stopped 104, best 84) | 0.7467 | 0.7558 | 0.7467 | 0.7436 |

If you turn off early stopping and run all 250 epochs: numpy got `0.7200` and pytorch got `0.7667`.

## Notes

- 700 training rows with 57 features is pretty small, so the MLP overfits fast. That's basically why plain softmax regression (0.76) beat the early-stopped nets here.
- NumPy and PyTorch don't give the exact same numbers even with the same seed because numpy uses `float64` and its own RNG while pytorch uses `float32` and `torch.manual_seed`. On 150 test clips, a 5-clip difference is already 3.3%.
- All plots are in `results/` (`nn_numpy_loss.png`, `nn_numpy_confusion.png`, `nn_pytorch_loss.png`, `nn_comparison.png`).
