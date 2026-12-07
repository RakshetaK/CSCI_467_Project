"""Two-hidden-layer MLP, as described in the progress report.

d -> 128 -> ReLU -> 64 -> ReLU -> 10. That gives 17,226 parameters for
OptDigits (d=64) and 11,082 for PenDigits (d=16), matching the report.
Loss: mean cross-entropy + λ (‖W1‖² + ‖W2‖² + ‖W3‖²), biases not regularized.
Full-batch Adam; the epoch with the lowest validation loss is kept.
"""
import numpy as np
import torch
import torch.nn as nn


class MLP(nn.Module):
    def __init__(self, d, h1=128, h2=64, n_classes=10):
        super().__init__()
        self.fc1 = nn.Linear(d, h1)
        self.fc2 = nn.Linear(h1, h2)
        self.fc3 = nn.Linear(h2, n_classes)

    def forward(self, x):
        return self.fc3(torch.relu(self.fc2(torch.relu(self.fc1(x)))))

    def l2(self):
        return sum((layer.weight ** 2).sum() for layer in (self.fc1, self.fc2, self.fc3))

    @property
    def n_params(self):
        return sum(p.numel() for p in self.parameters())


def _t(X, dtype=torch.float32):
    return torch.as_tensor(np.asarray(X), dtype=dtype)


def train(X_views, y, lr, l2, epochs, X_val=None, y_val=None, seed=0):
    """Train on (views, n, d) inputs; each epoch uses one random view per digit.

    X_views[0] is the un-augmented data. With a single view this is ordinary
    full-batch training. With augmented views every epoch sees a fresh mix,
    which approximates augmenting on the fly.
    If validation data is given, the weights from the epoch with the lowest
    validation cross-entropy are restored at the end.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    X_views = _t(X_views)
    if X_views.dim() == 2:
        X_views = X_views[None]
    n_views, n, d = X_views.shape
    y_t = _t(y, torch.long)
    model = MLP(d)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    ce = nn.CrossEntropyLoss()
    rows = torch.arange(n)
    hist = {"train_loss": [], "val_loss": [], "val_acc": []}
    best = (np.inf, 0, None)
    if X_val is not None:
        X_val_t, y_val_t = _t(X_val), _t(y_val, torch.long)

    for epoch in range(1, epochs + 1):
        model.train()
        X = X_views[0] if n_views == 1 else X_views[_t(rng.integers(0, n_views, n), torch.long), rows]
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
            hist["val_loss"].append(vl)
            hist["val_acc"].append((out.argmax(1) == y_val_t).float().mean().item())
            if vl < best[0]:
                best = (vl, epoch, {k: v.clone() for k, v in model.state_dict().items()})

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
        loss = nn.functional.cross_entropy(out, _t(y_val, torch.long)).item()
    return float((out.argmax(1).numpy() == y_val).mean()), loss
