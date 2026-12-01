"""
utils.py - supporting code shared by NB1, NB2 and NB3.

Only "plumbing" lives here: loading the data, building the network and the
training loop (all taken from lab notebook 10.2). The code that matters for our
question - how the weights are initialised and how we measure the signal in
each layer - is written out in the notebooks themselves.
"""
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import mnist1d


def load_data(path='./mnist1d_data.pkl'):
    """Load MNIST-1D (4000 training and 1000 test examples, 40 values each).
    If the file is not there yet, mnist1d generates it (this takes a few seconds)."""
    args = mnist1d.data.get_dataset_args()
    data = mnist1d.data.get_dataset(args, path=path, download=False, regenerate=False)
    x_train = torch.tensor(data['x'], dtype=torch.float32)
    y_train = torch.tensor(data['y']).long()
    x_test = torch.tensor(data['x_test'], dtype=torch.float32)
    y_test = torch.tensor(data['y_test']).long()
    return x_train, y_train, x_test, y_test


def make_model(depth, width, n_in=40, n_out=10):
    """A fully connected ReLU network with `depth` hidden layers of `width` units.
    depth=20 gives 21 Linear layers: 40 -> 100, then 19 x (100 -> 100), then 100 -> 10."""
    layers = [nn.Linear(n_in, width), nn.ReLU()]
    for _ in range(depth - 1):
        layers += [nn.Linear(width, width), nn.ReLU()]
    layers += [nn.Linear(width, n_out)]
    return nn.Sequential(*layers)


def error_rate(model, x, y):
    """Percentage of examples classified wrongly."""
    with torch.no_grad():
        predicted = model(x).argmax(dim=1)
    return 100.0 * (predicted != y).float().mean().item()


def train_model(model, lr, seed, x_train, y_train, x_test, y_test,
                epochs=40, batch_size=100, momentum=0.9):
    """The lab 10.2 training loop: cross-entropy loss, SGD with momentum.

    `seed` fixes the order in which mini-batches are drawn. (The weights are
    seeded separately, before init_weights is called in the notebook.)
    Returns a dictionary with one value per epoch for the training loss, training
    error and test error, plus a flag saying whether the run diverged
    (the loss became NaN or infinite)."""
    loss_function = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum)
    loader = DataLoader(TensorDataset(x_train, y_train), batch_size=batch_size,
                        shuffle=True, generator=torch.Generator().manual_seed(seed))

    history = {'train_loss': [], 'train_error': [], 'test_error': [], 'diverged': False}
    for epoch in range(epochs):
        for x_batch, y_batch in loader:
            optimizer.zero_grad()
            loss = loss_function(model(x_batch), y_batch)
            if not torch.isfinite(loss):          # the run has blown up
                history['diverged'] = True
                break
            loss.backward()
            optimizer.step()
        if history['diverged']:
            break
        with torch.no_grad():
            history['train_loss'].append(loss_function(model(x_train), y_train).item())
        history['train_error'].append(error_rate(model, x_train, y_train))
        history['test_error'].append(error_rate(model, x_test, y_test))

    if history['diverged']:
        # A diverged network is no better than guessing: record chance-level error.
        history['train_loss'].append(float('inf'))
        history['train_error'].append(90.0)
        history['test_error'].append(90.0)
    return history
