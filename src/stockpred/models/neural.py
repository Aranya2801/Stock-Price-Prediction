"""LSTM and a small Transformer encoder over the last `seq_len` days of
features for one stock.

Both are trained on the pooled panel (all stocks share weights). Each window
ends at day t and is labelled with the scaled return of t+1, so a window never
contains anything after the day it is predicting from.
"""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import torch
from torch import nn

from .base import Model, Standardizer


class LSTMNet(nn.Module):
    def __init__(self, n_in: int, hidden: int = 32, dropout: float = 0.1):
        super().__init__()
        self.lstm = nn.LSTM(n_in, hidden, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(self.drop(out[:, -1])).squeeze(-1)


class TransformerNet(nn.Module):
    def __init__(self, n_in: int, seq_len: int, d_model: int = 32, heads: int = 4,
                 layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.proj = nn.Linear(n_in, d_model)
        self.pos = nn.Parameter(torch.zeros(1, seq_len, d_model))
        nn.init.normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(d_model, heads, dim_feedforward=2 * d_model,
                                           dropout=dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x):
        h = self.encoder(self.proj(x) + self.pos[:, -x.shape[1]:])
        return self.head(h[:, -1]).squeeze(-1)


class _Windows:
    """Turns the (date, ticker) panel into per-ticker arrays so a window for any
    row can be sliced without copying the whole panel."""

    def __init__(self, panel: pd.DataFrame, features: list[str], scaler: Standardizer, seq_len: int):
        self.seq_len = seq_len
        self.arrays, self.pos = {}, {}
        for ticker, df in panel.groupby(level="ticker", sort=False):
            df = df.droplevel("ticker").sort_index()
            X = scaler.transform(df[features])
            # zero padding at the front for the first seq_len-1 rows
            self.arrays[ticker] = np.vstack([np.zeros((seq_len - 1, X.shape[1]), np.float32), X])
            self.pos[ticker] = pd.Series(np.arange(len(df)), index=df.index)

    def batch(self, idx: pd.Index) -> np.ndarray:
        out = np.empty((len(idx), self.seq_len, next(iter(self.arrays.values())).shape[1]), np.float32)
        dates = idx.get_level_values("date")
        tickers = idx.get_level_values("ticker")
        for ticker in pd.unique(tickers):
            sel = np.flatnonzero(tickers == ticker)
            p = self.pos[ticker].loc[dates[sel]].to_numpy()
            # windows[i] covers padded rows i .. i+seq_len-1, i.e. original rows
            # i-seq_len+1 .. i, so it ends exactly on day p
            windows = np.lib.stride_tricks.sliding_window_view(self.arrays[ticker], self.seq_len, axis=0)
            out[sel] = windows[p].transpose(0, 2, 1)
        return out


class SequenceModel(Model):
    def __init__(self, kind: str = "lstm", seq_len: int = 32, epochs: int = 15, patience: int = 3,
                 batch_size: int = 512, lr: float = 1e-3, weight_decay: float = 1e-5,
                 seeds: tuple[int, ...] = (0, 1, 2)):
        self.kind = kind
        self.name = kind
        self.seq_len = seq_len
        self.epochs = epochs
        self.patience = patience
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.seeds = seeds

    def _net(self, n_in):
        if self.kind == "lstm":
            return LSTMNet(n_in)
        return TransformerNet(n_in, self.seq_len)

    def _train_one(self, seed, Xf, yf, Xv, yv):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        net = self._net(Xf.shape[-1])
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        loss_fn = nn.MSELoss()
        Xv_t, yv_t = torch.from_numpy(Xv), torch.from_numpy(yv)

        best, best_state, bad = np.inf, None, 0
        self.history_.append([])
        for _ in range(self.epochs):
            net.train()
            order = rng.permutation(len(Xf))
            for s in range(0, len(order), self.batch_size):
                b = order[s:s + self.batch_size]
                opt.zero_grad()
                loss = loss_fn(net(torch.from_numpy(Xf[b])), torch.from_numpy(yf[b]))
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
            net.eval()
            with torch.no_grad():
                v = loss_fn(net(Xv_t), yv_t).item()
            self.history_[-1].append(v)
            if v < best - 1e-5:
                best, best_state, bad = v, copy.deepcopy(net.state_dict()), 0
            else:
                bad += 1
                if bad >= self.patience:
                    break
        net.load_state_dict(best_state)
        net.eval()
        return net

    def fit(self, panel, fold, features):
        torch.set_num_threads(2)
        self.cols_ = features
        self.scaler_ = Standardizer().fit(panel.loc[fold.fit_idx, features])
        self.windows_ = _Windows(panel, features, self.scaler_, self.seq_len)
        Xf = self.windows_.batch(fold.fit_idx)
        Xv = self.windows_.batch(fold.val_idx)
        yf = panel.loc[fold.fit_idx, "target_z"].to_numpy(np.float32)
        yv = panel.loc[fold.val_idx, "target_z"].to_numpy(np.float32)
        self.history_ = []
        self.nets_ = [self._train_one(s, Xf, yf, Xv, yv) for s in self.seeds]
        return self

    def predict_per_seed(self, panel, idx) -> np.ndarray:
        X = torch.from_numpy(self.windows_.batch(idx))
        with torch.no_grad():
            return np.stack([net(X).numpy() for net in self.nets_])

    def predict(self, panel, idx):
        # the reported forecast is the average over seeds
        return self.predict_per_seed(panel, idx).mean(axis=0)
