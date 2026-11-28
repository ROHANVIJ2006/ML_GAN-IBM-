import numpy as np, pandas as pd, torch, torch.nn as nn
from .data import Enc

class CTGANGen:
    def __init__(self, epochs=50, batch_size=500, **kw): self.m = None; self.kw = dict(epochs=epochs, batch_size=batch_size, **kw)
    def fit(self, df, cats):
        from ctgan import CTGAN
        self.m = CTGAN(verbose=False, **self.kw); self.m.fit(df, discrete_columns=cats); return self
    def sample(self, n): return self.m.sample(n)

class TVAEGen(CTGANGen):
    def fit(self, df, cats):
        from ctgan import TVAE
        tvae_kw = {k: v for k, v in self.kw.items() if k in ("epochs", "batch_size", "enable_gpu", "cuda")}
        self.m = TVAE(**tvae_kw); self.m.fit(df, discrete_columns=cats); return self

class MemorizerGen:
    """Positive control: resamples training rows + small noise. MIA MUST flag this."""
    def __init__(self, noise=0.01): self.noise = noise
    def fit(self, df, cats): self.df, self.cats = df.copy(), cats; return self
    def sample(self, n):
        s = self.df.sample(n, replace=True).reset_index(drop=True)
        for c in s.columns:
            if c not in self.cats: s[c] = s[c] + np.random.randn(n) * self.noise * self.df[c].std()
        return s

class DiffusionGen:
    """Compact TabDDPM-style model: Gaussian DDPM on scaled numerics + one-hot categoricals."""
    def __init__(self, epochs=100, T=200, hidden=256, lr=1e-3, batch_size=256, device=None):
        self.e, self.T, self.h, self.lr, self.bs = epochs, T, hidden, lr, batch_size
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    def fit(self, df, cats):
        self.enc = Enc(df, cats); X = torch.tensor(self.enc(df)).to(self.dev); d = X.shape[1]
        b = torch.linspace(1e-4, 0.02, self.T, device=self.dev); self.b = b
        self.ab = torch.cumprod(1 - b, 0)
        self.net = nn.Sequential(nn.Linear(d + 1, self.h), nn.SiLU(), nn.Linear(self.h, self.h), nn.SiLU(),
                                 nn.Linear(self.h, self.h), nn.SiLU(), nn.Linear(self.h, d)).to(self.dev)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        for _ in range(self.e):
            for i in torch.randperm(len(X), device=self.dev).split(self.bs):
                x0 = X[i]; t = torch.randint(0, self.T, (len(i),), device=self.dev); eps = torch.randn_like(x0)
                a = self.ab[t][:, None]; xt = a.sqrt() * x0 + (1 - a).sqrt() * eps
                loss = ((self.net(torch.cat([xt, t[:, None] / self.T], 1)) - eps) ** 2).mean()
                opt.zero_grad(); loss.backward(); opt.step()
        return self
    @torch.no_grad()
    def sample(self, n):
        x = torch.randn(n, self.net[0].in_features - 1, device=self.dev)
        for t in reversed(range(self.T)):
            eps = self.net(torch.cat([x, torch.full((n, 1), t / self.T, device=self.dev)], 1))
            x = (x - self.b[t] / (1 - self.ab[t]).sqrt() * eps) / (1 - self.b[t]).sqrt()
            if t > 0: x = x + self.b[t].sqrt() * torch.randn_like(x)
        return self.enc.decode(x.cpu().numpy())

from .dp import DPDiffusionGen

REGISTRY = {
    "ctgan": CTGANGen,
    "tvae": TVAEGen,
    "diffusion": DiffusionGen,
    "dp_diffusion": DPDiffusionGen,
    "memorizer": MemorizerGen,
}
