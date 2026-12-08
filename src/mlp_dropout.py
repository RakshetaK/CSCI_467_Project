"""Three-hidden-layer MLP with dropout.

d -> 128 -> ReLU -> Dropout
  -> 64  -> ReLU -> Dropout
  -> 32  -> ReLU -> Dropout
  -> 10

Loss: mean cross-entropy + λ times the sum of squared weights.
Biases are not regularized.
Full-batch Adam; restores the weights with lowest validation loss.
"""
import numpy as np
import torch
import torch.nn as nn


class MLP(nn.Module):
    def __init__(self, d, h1=128, h2=64, h3=32,
                 n_classes=10, dropout=0.1):
        super().__init__()
        self.fc1 = nn.Linear(d, h1)
        self.fc2 = nn.Linear(h1, h2)
        self.fc3 = nn.Linear(h2, h3)
        self.fc4 = nn.Linear(h3, n_classes)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.dropout(torch.relu(self.fc1(x)))
        x = self.dropout(torch.relu(self.fc2(x)))
        x = self.dropout(torch.relu(self.fc3(x)))
        return self.fc4(x)

    def l2(self):
        layers = (self.fc1, self.fc2, self.fc3, self.fc4)
        return sum((layer.weight ** 2).sum() for layer in layers)

    @property
    def n_params(self):
        return sum(p.numel() for p in self.parameters())


def _t(X, dtype=torch.float32):
    return torch.as_tensor(np.asarray(X), dtype=dtype)


def train(X_views, y, lr, l2, epochs, X_val=None, y_val=None,
          seed=0, dropout=0.1):
    """Train using one randomly selected view per example each epoch.

    A single view gives ordinary full-batch training.
    If validation data is provided, restore the weights from the
    epoch with the lowest validation cross-entropy.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    X_views = _t(X_views)
    if X_views.dim() == 2:
        X_views = X_views[None]

    n_views, n, d = X_views.shape
    y_t = _t(y, torch.long)
    model = MLP(d, dropout=dropout)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    ce = nn.CrossEntropyLoss()
    rows = torch.arange(n)

    hist = {"train_loss": [], "val_loss": [], "val_acc": []}
    best = (np.inf, 0, None)

    if X_val is not None:
        X_val_t = _t(X_val)
        y_val_t = _t(y_val, torch.long)

    for epoch in range(1, epochs + 1):
        model.train()

        if n_views == 1:
            X = X_views[0]
        else:
            views = _t(rng.integers(0, n_views, n), torch.long)
            X = X_views[views, rows]

        opt.zero_grad()
        data_loss = ce(model(X), y_t)
        (data_loss + l2 * model.l2()).backward()
        opt.step()

        hist["train_loss"].append(data_loss.item())

        if X_val is not None:
            model.eval()
            with torch.no_grad():
                out = model(X_val_t)
                vl = ce(out, y_val_t).item()
                accuracy = (
                    (out.argmax(1) == y_val_t).float().mean().item()
                )

            hist["val_loss"].append(vl)
            hist["val_acc"].append(accuracy)

            if vl < best[0]:
                best = (
                    vl,
                    epoch,
                    {
                        k: v.clone()
                        for k, v in model.state_dict().items()
                    },
                )

    if best[2] is not None:
        model.load_state_dict(best[2])

    model.best_epoch = best[1] or epochs
    model.history = hist
    return model


def predict(model, X):
    model.eval()
    with torch.no_grad():
        return model(_t(X)).argmax(1).numpy()


def val_scores(model, X_val, y_val):
    model.eval()
    with torch.no_grad():
        out = model(_t(X_val))
        loss = nn.functional.cross_entropy(
            out, _t(y_val, torch.long)
        ).item()

    accuracy = float((out.argmax(1).numpy() == y_val).mean())
    return accuracy, loss