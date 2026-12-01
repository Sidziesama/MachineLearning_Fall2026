"""Offline AAPL return prediction. All features use only the supplied history."""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn

LOOKBACK = 20
MAX_LOOKBACK = 40  # 20 sequence rows plus 20-row statistics and their prior close
FEATURES = ['aapl_return', 'intraday_return', 'daily_range', 'mean_return_20',
            'volatility_20', 'spy_return', 'xlk_return', 'aapl_minus_spy']


def simple_returns(frame):
    """Assignment target, including its supplied corporate-action convention."""
    d = frame.sort_values('Dt').set_index('Dt')
    return (d['Close'] * d['Factor'] + d['Div']) / d['Close'].shift(1) - 1


def make_features(history):
    """Dimensionless, causal features; fixed scales require no fitted statistics."""
    d = history['AAPL'].sort_values('Dt').set_index('Dt')
    r = simple_returns(history['AAPL'])
    spy = simple_returns(history['SPY']).reindex(d.index)
    xlk = simple_returns(history['XLK']).reindex(d.index)
    f = pd.DataFrame({
        'aapl_return': r,
        'intraday_return': d['Close'] / d['Open'] - 1,
        'daily_range': (d['High'] - d['Low']) / d['Close'],
        'mean_return_20': r.rolling(20, min_periods=20).mean(),
        'volatility_20': r.rolling(20, min_periods=20).std(),
        'spy_return': spy, 'xlk_return': xlk, 'aapl_minus_spy': r - spy,
    }, index=d.index)
    # Fixed units: a 2% move is one input unit. No clipping of targets.
    return (f * 50).replace([np.inf, -np.inf], np.nan)


class ReturnNet(nn.Module):
    """Small temporal networks with a scalar next-return head (in percent)."""
    def __init__(self, kind, hidden=16):
        super().__init__()
        self.kind = kind
        if kind == 'RNN':
            self.temporal = nn.RNN(len(FEATURES), hidden, batch_first=True)
        elif kind == 'GRU':
            self.temporal = nn.GRU(len(FEATURES), hidden, batch_first=True)
        elif kind == 'CNN':
            self.temporal = nn.Sequential(nn.Conv1d(len(FEATURES), hidden, 3), nn.ReLU(),
                                          nn.Conv1d(hidden, hidden, 3, dilation=2), nn.ReLU())
        else:
            raise ValueError(kind)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        if self.kind == 'CNN':
            # Left-only padding: a position cannot see a later input position.
            h = torch.relu(self.temporal[0](nn.functional.pad(x.transpose(1, 2), (2, 0))))
            h = torch.relu(self.temporal[2](nn.functional.pad(h, (4, 0))))[:, :, -1]
        else:
            h = self.temporal(x)[0][:, -1]
        return self.head(h).squeeze(-1)


_MODELS = None


def load_models():
    global _MODELS
    if _MODELS is None:
        torch.set_num_threads(1)
        checkpoint = torch.load(Path(__file__).with_name('final_model.pt'),
                                map_location='cpu', weights_only=True)
        _MODELS = []
        for state in checkpoint['states']:
            model = ReturnNet(checkpoint['kind'])
            model.load_state_dict(state)
            model.eval()
            _MODELS.append(model)
    return _MODELS


def predict_next(history):
    """Return a Python float for the next day's simple return, without web access."""
    if len(history['AAPL']) < MAX_LOOKBACK:
        return 0.0  # explicit warm-up policy, never needed in the supplied test
    f = make_features(history).iloc[-LOOKBACK:].to_numpy(dtype=np.float32, copy=True)
    if f.shape != (LOOKBACK, len(FEATURES)) or not np.isfinite(f).all():
        return 0.0  # unavailable required inputs: conservative baseline, no backfill
    with torch.no_grad():
        x = torch.from_numpy(f[None])
        return float(np.mean([m(x).item() for m in load_models()]) / 100)
