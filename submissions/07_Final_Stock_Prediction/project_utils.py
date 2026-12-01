"""Reproducible training and diagnostics used by the project notebook."""
import copy
import random
import numpy as np
import pandas as pd
import torch
from final_model import LOOKBACK, ReturnNet, make_features, simple_returns


def examples(history):
    f = make_features(history)
    r = simple_returns(history['AAPL']).reindex(f.index)
    X, y, dates = [], [], []
    for i in range(LOOKBACK, len(f)):
        window = f.iloc[i-LOOKBACK:i].to_numpy(dtype=np.float32)
        if np.isfinite(window).all() and np.isfinite(r.iloc[i]):
            X.append(window); y.append(r.iloc[i]); dates.append(f.index[i])
    return np.asarray(X), np.asarray(y), pd.DatetimeIndex(dates)


def fit_network(kind, seed, Xtrain, ytrain, Xval, yval, epochs=40, patience=8):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.set_num_threads(1)
    model = ReturnNet(kind)
    # A baseline-like initialization makes optimization easier to inspect.
    with torch.no_grad():
        model.head.bias.fill_(float(np.mean(ytrain) * 100))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=0.001)
    xt, yt = torch.from_numpy(Xtrain), torch.tensor(ytrain * 100, dtype=torch.float32)
    xv, yv = torch.from_numpy(Xval), torch.tensor(yval * 100, dtype=torch.float32)
    rng = np.random.default_rng(seed)
    best_loss, best_state, best_epoch = np.inf, None, 0
    log = []
    for epoch in range(1, epochs + 1):
        model.train()
        for idx in np.array_split(rng.permutation(len(xt)), int(np.ceil(len(xt)/128))):
            optimizer.zero_grad()
            loss = ((model(xt[idx]) - yt[idx]) ** 2).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            tr = float(((model(xt) - yt)**2).mean()) / 10000
            va = float(((model(xv) - yv)**2).mean()) / 10000
        log.append({'epoch': epoch, 'train_mse': tr, 'val_mse': va})
        if va < best_loss:
            best_loss, best_state, best_epoch = va, copy.deepcopy(model.state_dict()), epoch
        if epoch - best_epoch >= patience:
            break
    model.load_state_dict(best_state); model.eval()
    with torch.no_grad():
        pred = model(xv).numpy() / 100
    return model, pd.DataFrame(log), pred, best_epoch


def block_ci(difference, block=20, repeats=2000, seed=101):
    """Paired circular moving-block bootstrap of the mean loss difference."""
    x = np.asarray(difference); rng = np.random.default_rng(seed)
    n = len(x); block = min(block, n); means = []
    for _ in range(repeats):
        starts = rng.integers(0, n, int(np.ceil(n/block)))
        indices = (starts[:, None] + np.arange(block)) % n
        means.append(x[indices.ravel()[:n]].mean())
    return np.percentile(means, [2.5, 97.5])


def conditional_errors(y, pred, dates, X):
    frame = pd.DataFrame({'year': dates.year, 'model': (y-pred)**2, 'zero': y**2,
                          'abs_return': abs(y), 'prior_vol': X[:, -1, 4] / 50})
    byyear = frame.groupby('year')[['model', 'zero']].mean()
    byyear['difference'] = byyear.model - byyear.zero
    # Fixed, predeclared bins (not selected from test quantiles).
    frame['prior_vol_bin'] = pd.cut(frame.prior_vol, [0, .015, .025, np.inf],
                                    labels=['<1.5%', '1.5–2.5%', '>2.5%'])
    byvol = frame.groupby('prior_vol_bin', observed=True).agg(
        n=('model', 'size'), model_mse=('model', 'mean'), zero_mse=('zero', 'mean'))
    return byyear, byvol
