"""TorchMember — wraps a compact torch net in the cheap-member protocol with HONEST
epoch selection, identical in spirit to ensemble_honest._train_member_honest:

  * train on Xtr only;
  * evaluate VAL balanced accuracy every epoch; keep the state_dict at the best-val epoch
    -> predict_proba uses THAT state (honest: selection never sees test);
  * also keep the LAST-epoch state -> predict_final_proba (the no-selection companion).

So a net member fills the store's honest / val / final slots with the same meaning as the
classical members and the heavy models. torch imported inside fit -> module stays optional.
"""
from __future__ import annotations
import copy
import numpy as np

from ..base import Member


def _balanced_accuracy(y_true, y_pred):
    recalls = []
    for c in np.unique(y_true):
        m = y_true == c
        recalls.append((y_pred[m] == c).mean() if m.any() else 0.0)
    return float(np.mean(recalls)) if recalls else 0.0


class TorchMember(Member):
    def __init__(self, n_classes, make_model, epochs=200, lr=1e-3, batch_size=64,
                 weight_decay=1e-4, label_smoothing=0.0, device=None):
        self.n_classes = n_classes
        self.make_model = make_model
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size
        self.weight_decay = weight_decay
        self.label_smoothing = label_smoothing
        self._device = device

    def fit(self, Xtr, ytr, Xval=None, yval=None):
        import torch
        import torch.nn.functional as F
        dev = self._device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._dev = dev
        Xtr_t = torch.tensor(np.asarray(Xtr), dtype=torch.float32)
        ytr_t = torch.tensor(np.asarray(ytr)).long()
        Xval_t = torch.tensor(np.asarray(Xval), dtype=torch.float32)
        yval_np = np.asarray(yval)
        n_chans, n_samples = Xtr_t.shape[1], Xtr_t.shape[2]

        model = self.make_model(n_chans, self.n_classes, n_samples).to(dev)
        opt = torch.optim.Adam(model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        bs = self.batch_size

        @torch.no_grad()
        def _val_pred():
            model.eval()
            out = []
            for i in range(0, len(Xval_t), 256):
                out.append(model(Xval_t[i:i + 256].to(dev)).argmax(1).cpu().numpy())
            return np.concatenate(out)

        best_val, self._best_state, self._final_state = -1.0, None, None
        for ep in range(self.epochs):
            model.train()
            perm = torch.randperm(len(Xtr_t))
            for i in range(0, len(Xtr_t), bs):
                idx = perm[i:i + bs]
                loss = F.cross_entropy(model(Xtr_t[idx].to(dev)), ytr_t[idx].to(dev),
                                       label_smoothing=self.label_smoothing)
                opt.zero_grad(); loss.backward(); opt.step()
            v = _balanced_accuracy(yval_np, _val_pred())      # honest selection signal
            if v > best_val:
                best_val = v
                self._best_state = copy.deepcopy(model.state_dict())
            if ep == self.epochs - 1:
                self._final_state = copy.deepcopy(model.state_dict())
        if self._best_state is None:
            self._best_state = copy.deepcopy(model.state_dict())
        self._model = model
        self._best_val = best_val
        return self

    def _proba(self, X, state):
        import torch
        self._model.load_state_dict(state)
        self._model.eval()
        Xt = torch.tensor(np.asarray(X), dtype=torch.float32)
        out = []
        with torch.no_grad():
            for i in range(0, len(Xt), 256):
                logits = self._model(Xt[i:i + 256].to(self._dev))
                out.append(torch.softmax(logits, 1).cpu().numpy())
        return np.concatenate(out, 0).astype(np.float32)

    def predict_proba(self, X):
        return self._proba(X, self._best_state)

    def predict_final_proba(self, X):
        return self._proba(X, self._final_state or self._best_state)


def _factory(make_model):
    def build(spec, n_classes):
        return TorchMember(
            n_classes, make_model,
            epochs=spec.get("epochs", 200), lr=spec.get("lr", 1e-3),
            batch_size=spec.get("batch_size", 64),
            weight_decay=spec.get("weight_decay", 1e-4),
            label_smoothing=spec.get("label_smoothing", 0.0),
            device=spec.get("device"))
    return build


def build_eegnet(spec, n_classes):
    from .nets import make_eegnet
    return _factory(make_eegnet)(spec, n_classes)


def build_shallow(spec, n_classes):
    from .nets import make_shallow
    return _factory(make_shallow)(spec, n_classes)


def build_bigru(spec, n_classes):
    from .nets import make_bigru
    return _factory(make_bigru)(spec, n_classes)


def build_tcn(spec, n_classes):
    from .nets import make_tcn
    return _factory(make_tcn)(spec, n_classes)


def build_stft_cnn(spec, n_classes):
    from .nets_tf import make_stft
    return _factory(make_stft)(spec, n_classes)


def build_morlet_cnn(spec, n_classes):
    from .nets_tf import make_morlet
    return _factory(make_morlet)(spec, n_classes)
