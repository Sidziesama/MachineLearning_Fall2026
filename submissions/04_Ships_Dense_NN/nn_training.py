"""CPU PyTorch training utilities for Ships_Dense_NN.ipynb."""
import hashlib
import random
import time

import numpy as np
import torch
from torch import nn


def parameter_digest(model):
    digest = hashlib.sha256()
    for parameter in model.parameters():
        digest.update(parameter.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def build_dense(hidden_widths, n_inputs=6400, activation="relu"):
    layers = []
    previous = n_inputs
    for width in hidden_widths:
        layers.extend([nn.Linear(previous, width),
                       nn.ReLU() if activation == "relu" else nn.Tanh()])
        previous = width
    layers.extend([nn.Linear(previous, 1), nn.Sigmoid()])
    return nn.Sequential(*layers)


def predict_probability(model, features, batch_size=512):
    model.eval()
    features = torch.as_tensor(np.asarray(features, dtype=np.float32))
    with torch.no_grad():
        return torch.cat([model(part).flatten() for part in features.split(batch_size)]).numpy()


def fit_dense(hidden_widths, X_train, y_train, X_val, y_val, *, seed=0,
              epochs=30, batch_size=64, learning_rate=0.001,
              expected_params=None, l1=0.0, activation="relu"):
    if activation not in {"relu", "tanh"}:
        raise ValueError("Unsupported activation")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    batch_generator = torch.Generator().manual_seed(seed)
    started = time.perf_counter()
    model = build_dense(hidden_widths, X_train.shape[1], activation)
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if expected_params is not None:
        assert num_params == expected_params, (num_params, expected_params)
    initial_digest = parameter_digest(model)
    features = torch.as_tensor(np.asarray(X_train, dtype=np.float32))
    targets = torch.as_tensor(np.asarray(y_train, dtype=np.float32)).reshape(-1, 1)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.BCELoss()
    history, batch_digests = [], []
    for epoch in range(epochs):
        model.train()
        order = torch.randperm(len(features), generator=batch_generator)
        batch_digests.append(hashlib.sha256(order.numpy().tobytes()).hexdigest())
        total_loss = 0.0
        for indices in order.split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            probabilities = model(features[indices])
            loss = criterion(probabilities, targets[indices])
            if l1:
                loss = loss + l1 * model[0].weight.abs().sum()
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss")
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * len(indices)
        history.append(total_loss / len(features))
    train_probability = predict_probability(model, X_train)
    val_probability = predict_probability(model, X_val)
    return dict(model=model, num_params=num_params,
                train_acc=float(np.mean((train_probability > 0.5) == y_train)),
                val_acc=float(np.mean((val_probability > 0.5) == y_val)),
                train_probability=train_probability, val_probability=val_probability,
                history=history, initial_digest=initial_digest,
                final_digest=parameter_digest(model), batch_digests=batch_digests,
                seconds=time.perf_counter() - started)
