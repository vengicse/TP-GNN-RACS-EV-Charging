"""Probabilistic forecasting models. Every model maps
    x_node [B, L, N, F], x_agg [B, L, F], fcal [B, H, Fc]
to  q_node [B, N, H, C, Q]  and  q_agg [B, H, C, Q]   (normalised units)
so that all models are trained with the same loop, inputs and loss.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as Fn


# ----------------------------------------------------------------------------- shared heads
class QHead(nn.Module):
    """Horizon-wise quantile head: concat(embedding, future-calendar embedding) -> C*Q outputs.
    monotone=True gives non-negative, non-crossing quantiles (softplus base + cumulative softplus increments)."""

    def __init__(self, D, H, C, Q, Fc, monotone=False):
        super().__init__()
        self.H, self.C, self.Q, self.mono = H, C, Q, monotone
        self.cal = nn.Linear(Fc, D)
        self.hpos = nn.Parameter(torch.randn(H, D) * 0.02)
        self.mlp = nn.Sequential(nn.Linear(2 * D, D), nn.GELU(), nn.Linear(D, C * Q))

    def forward(self, e, fcal):            # e [B, *, D]; fcal [B, H, Fc]
        B = e.shape[0]
        mid = e.shape[1:-1]
        c = self.cal(fcal) + self.hpos      # [B, H, D]
        c = c.view(B, *([1] * len(mid)), self.H, -1).expand(B, *mid, self.H, c.shape[-1])
        z = torch.cat([e.unsqueeze(-2).expand(*e.shape[:-1], self.H, e.shape[-1]), c], -1)
        out = self.mlp(z).view(B, *mid, self.H, self.C, self.Q)
        if self.mono:
            base = Fn.softplus(out[..., :1] - 2.0)          # offsets give small, ordered quantiles at init
            inc = Fn.softplus(out[..., 1:] - 3.0)
            out = torch.cat([base, base + torch.cumsum(inc, -1)], -1)
        return out


def pinball(pred, y, qs):                  # pred [..., Q], y [...]
    d = y.unsqueeze(-1) - pred
    return torch.maximum(qs * d, (qs - 1) * d).mean()


# ----------------------------------------------------------------------------- sequence encoders
class LSTMEnc(nn.Module):
    def __init__(self, F, D, L):
        super().__init__()
        self.rnn = nn.LSTM(F, D, num_layers=2, batch_first=True, dropout=0.1)

    def forward(self, x):                  # [B, L, F] -> [B, D]
        return self.rnn(x)[0][:, -1]


class TCNEnc(nn.Module):
    def __init__(self, F, D, L, dil=(1, 2, 4, 8, 16, 32, 64)):
        super().__init__()
        self.inp = nn.Conv1d(F, D, 1)
        self.f = nn.ModuleList(nn.Conv1d(D, D, 2, dilation=d) for d in dil)
        self.g = nn.ModuleList(nn.Conv1d(D, D, 2, dilation=d) for d in dil)
        self.dil = dil

    def forward(self, x):
        h = self.inp(x.transpose(1, 2))
        for f, g, d in zip(self.f, self.g, self.dil):
            z = torch.tanh(f(h)) * torch.sigmoid(g(h))
            h = z + h[..., d:]
        return h[..., -1]


class PatchTFEnc(nn.Module):
    """Patch Transformer encoder (PatchTST-style, 24-h patches)."""

    def __init__(self, F, D, L, patch=24):
        super().__init__()
        self.patch, self.n = patch, L // patch
        self.emb = nn.Linear(F * patch, D)
        self.pos = nn.Parameter(torch.randn(self.n, D) * 0.02)
        layer = nn.TransformerEncoderLayer(D, 4, 2 * D, 0.1, batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(layer, 2)

    def forward(self, x):
        B, L, F = x.shape
        x = x[:, L - self.n * self.patch:].reshape(B, self.n, self.patch * F)
        h = self.tf(self.emb(x) + self.pos)
        return h.mean(1)


class SeqModel(nn.Module):
    """Non-graph global model: one encoder shared by all nodes, a second instance for the aggregate series."""

    def __init__(self, enc, N, F, Fa, Fc, L, H, C, Q, D=64, **kw):
        super().__init__()
        self.enc_n, self.enc_a = enc(F, D, L), enc(Fa, D, L)
        self.node_emb = nn.Parameter(torch.randn(N, D) * 0.02)
        self.hn, self.ha = QHead(D, H, C, Q, Fc), QHead(D, H, C, Q, Fc)

    def forward(self, xn, xa, fcal):
        B, L, N, F = xn.shape
        e = self.enc_n(xn.permute(0, 2, 1, 3).reshape(B * N, L, F)).view(B, N, -1) + self.node_emb
        return self.hn(e, fcal), self.ha(self.enc_a(xa), fcal)


# ----------------------------------------------------------------------------- graph baselines
def norm_adj(A, self_loop=True):
    A = A + torch.eye(A.shape[0], device=A.device) if self_loop else A
    d = A.sum(1).clamp(min=1e-6) ** -0.5
    return d[:, None] * A * d[None]


class STGCN(nn.Module):
    """STGCN (Yu et al.): two ST-conv blocks (gated temporal conv - graph conv - temporal conv) on the physical graph,
    full-length temporal output layer, mean-pooled aggregate head."""

    def __init__(self, N, F, Fa, Fc, L, H, C, Q, A_phys, D=64, kt=3, **kw):
        super().__init__()
        self.register_buffer("A", norm_adj(A_phys))
        self.inp = nn.Conv2d(F, D, 1)
        self.t1 = nn.ModuleList(nn.Conv2d(D, 2 * D, (1, kt)) for _ in range(2))
        self.g = nn.ModuleList(nn.Linear(D, D) for _ in range(2))
        self.t2 = nn.ModuleList(nn.Conv2d(D, 2 * D, (1, kt)) for _ in range(2))
        self.ln = nn.ModuleList(nn.LayerNorm(D) for _ in range(2))
        Lr = L - 4 * (kt - 1)
        self.out = nn.Conv2d(D, D, (1, Lr))
        self.hn, self.ha = QHead(D, H, C, Q, Fc), QHead(D, H, C, Q, Fc)

    def forward(self, xn, xa, fcal):
        h = self.inp(xn.permute(0, 3, 2, 1))                     # [B, D, N, L]
        for t1, g, t2, ln in zip(self.t1, self.g, self.t2, self.ln):
            h = Fn.glu(t1(h), 1)
            h = torch.relu(g(torch.einsum("bdnl,mn->bmld", h, self.A))).permute(0, 3, 1, 2)
            h = Fn.glu(t2(h), 1)
            h = ln(h.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        e = self.out(h)[..., 0].transpose(1, 2)                  # [B, N, D]
        return self.hn(e, fcal), self.ha(e.mean(1), fcal)


class GraphWaveNet(nn.Module):
    """Graph WaveNet (Wu et al.): dilated gated TCN + diffusion GCN over the physical graph and a self-adaptive
    adjacency, skip connections; mean-pooled aggregate head."""

    def __init__(self, N, F, Fa, Fc, L, H, C, Q, A_phys, D=64, dil=(1, 2, 4, 8, 16, 32, 64), **kw):
        super().__init__()
        self.register_buffer("A", A_phys / A_phys.sum(1, keepdim=True).clamp(min=1e-6))
        self.e1, self.e2 = nn.Parameter(torch.randn(N, 10)), nn.Parameter(torch.randn(10, N))
        self.inp = nn.Conv2d(F, D, 1)
        self.f = nn.ModuleList(nn.Conv2d(D, D, (1, 2), dilation=(1, d)) for d in dil)
        self.g = nn.ModuleList(nn.Conv2d(D, D, (1, 2), dilation=(1, d)) for d in dil)
        self.gc = nn.ModuleList(nn.Conv2d(5 * D, D, 1) for _ in dil)
        self.skip = nn.ModuleList(nn.Conv2d(D, D, 1) for _ in dil)
        self.bn = nn.ModuleList(nn.BatchNorm2d(D) for _ in dil)
        self.dil = dil
        self.hn, self.ha = QHead(D, H, C, Q, Fc), QHead(D, H, C, Q, Fc)

    def forward(self, xn, xa, fcal):
        Aad = torch.softmax(torch.relu(self.e1 @ self.e2), 1)
        h = self.inp(xn.permute(0, 3, 2, 1))
        sk = 0
        for f, g, gc, s, bn, d in zip(self.f, self.g, self.gc, self.skip, self.bn, self.dil):
            z = torch.tanh(f(h)) * torch.sigmoid(g(h))
            sk = sk + s(z[..., -1:])
            outs = [z]
            for S in (self.A, Aad):
                z1 = torch.einsum("bdnl,mn->bdml", z, S)
                z2 = torch.einsum("bdnl,mn->bdml", z1, S)
                outs += [z1, z2]
            h = bn(gc(torch.cat(outs, 1)) + h[..., d:])
        e = torch.relu(sk)[..., 0].transpose(1, 2)
        return self.hn(e, fcal), self.ha(e.mean(1), fcal)


# ----------------------------------------------------------------------------- proposed TP-GNN
class TPGNN(nn.Module):
    """Transformer-Protective probabilistic spatio-temporal GNN (proposed).

    (i)  multi-relational graph: physical wiring (acnportal constraint sharing), usage correlation (top-k),
         self-adaptive and input-conditioned dynamic attention adjacency, mixed by context-dependent relation gates;
    (ii) gated dilated TCN for long (1-week) temporal context + temporal-attention read-out;
    (iii) hierarchical transformer-level head fusing an aggregate-series encoder with attention-pooled node states;
    (iv) monotone non-negative quantile heads; coherence loss between node and transformer-level medians.
    Conformalised quantile calibration is applied after training (see forecast.py).
    """

    def __init__(self, N, F, Fa, Fc, L, H, C, Q, A_phys, A_corr, D=64, dil=(1, 2, 4, 8, 16, 32, 64), topk=8,
                 use_phys=True, use_dyn=True, hier=True, monotone=True, **kw):
        super().__init__()
        rel = []
        if use_phys:
            rel.append(A_phys / A_phys.sum(1, keepdim=True).clamp(min=1e-6))
        Ac = A_corr.clone().clamp(min=0)
        thr = Ac.topk(topk, 1).values[:, -1:]
        Ac = torch.where(Ac >= thr, Ac, torch.zeros_like(Ac))
        rel.append(Ac / Ac.sum(1, keepdim=True).clamp(min=1e-6))
        self.register_buffer("S", torch.stack(rel))             # [Rs, N, N]
        self.use_dyn, self.hier = use_dyn, hier
        R = len(rel) + (2 if use_dyn else 0)
        if use_dyn:
            self.e1, self.e2 = nn.Parameter(torch.randn(N, 10)), nn.Parameter(torch.randn(10, N))
            self.wq, self.wk = nn.Linear(D, D), nn.Linear(D, D)
        self.inp = nn.Conv2d(F, D, 1)
        self.node_emb = nn.Parameter(torch.randn(N, D) * 0.02)
        self.f = nn.ModuleList(nn.Conv2d(D, D, (1, 2), dilation=(1, d)) for d in dil)
        self.g = nn.ModuleList(nn.Conv2d(D, D, (1, 2), dilation=(1, d)) for d in dil)
        self.wr = nn.ModuleList(nn.Conv2d(R * D, D, 1) for _ in dil)
        self.gate = nn.ModuleList(nn.Sequential(nn.Linear(D, D), nn.GELU(), nn.Linear(D, R)) for _ in dil)
        self.mix = nn.ModuleList(nn.Conv2d(2 * D, D, 1) for _ in dil)
        self.skip = nn.ModuleList(nn.Conv2d(D, D, 1) for _ in dil)
        self.ln = nn.ModuleList(nn.GroupNorm(1, D) for _ in dil)
        self.dil = dil
        self.tatt = nn.Linear(D, 1)
        self.fuse_n = nn.Linear(2 * D, D)
        self.hn = QHead(D, H, C, Q, Fc, monotone)
        if hier:
            self.agg_enc = TCNEnc(Fa, D, L)
            self.patt = nn.Sequential(nn.Linear(D, D), nn.Tanh(), nn.Linear(D, 1))
            self.fuse_a = nn.Sequential(nn.Linear(2 * D, D), nn.GELU())
        self.ha = QHead(D, H, C, Q, Fc, monotone)
        self.last_gates = None

    def supports(self, z):
        S = [s.expand(z.shape[0], -1, -1) for s in self.S]
        if self.use_dyn:
            S.append(torch.softmax(torch.relu(self.e1 @ self.e2), 1).expand(z.shape[0], -1, -1))
            zb = z.mean(-1).transpose(1, 2)                       # [B, N, D]
            att = self.wq(zb) @ self.wk(zb).transpose(1, 2) / math.sqrt(zb.shape[-1])
            S.append(torch.softmax(att, -1))
        return S

    def forward(self, xn, xa, fcal):
        h = self.inp(xn.permute(0, 3, 2, 1)) + self.node_emb.T[None, :, :, None]
        sk, gates = 0, []
        for f, g, wr, gt, mx, s, ln, d in zip(self.f, self.g, self.wr, self.gate, self.mix, self.skip, self.ln, self.dil):
            z = torch.tanh(f(h)) * torch.sigmoid(g(h))           # [B, D, N, L']
            S = self.supports(z)
            gw = torch.softmax(gt(z.mean((2, 3))), -1)            # relation gates [B, R]
            gates.append(gw.detach())
            zr = [torch.einsum("bdnl,bmn->bdml", z, Sr) * gw[:, r, None, None, None] for r, Sr in enumerate(S)]
            zg = wr(torch.cat(zr, 1))
            z = mx(torch.cat([z, zg], 1))
            sk = sk + s(z[..., -1:])
            h = ln(z + h[..., d:])
        self.last_gates = torch.stack(gates, 1)                   # [B, layers, R]
        a = torch.softmax(self.tatt(h.permute(0, 2, 3, 1)), 2)    # temporal attention over remaining steps
        ht = (h.permute(0, 2, 3, 1) * a).sum(2)                   # [B, N, D]
        e = self.fuse_n(torch.cat([ht, torch.relu(sk)[..., 0].transpose(1, 2)], -1))
        qn = self.hn(e, fcal)
        if self.hier:
            w = torch.softmax(self.patt(e), 1)
            ea = self.fuse_a(torch.cat([(w * e).sum(1), self.agg_enc(xa)], -1))
        else:
            ea = e.mean(1)
        return qn, self.ha(ea, fcal)


REGISTRY = {
    "LSTM-Q": lambda **k: SeqModel(LSTMEnc, **k),
    "TCN-Q": lambda **k: SeqModel(TCNEnc, **k),
    "PatchTST-Q": lambda **k: SeqModel(PatchTFEnc, **k),
    "STGCN-Q": lambda **k: STGCN(**k),
    "GWNet-Q": lambda **k: GraphWaveNet(**k),
    "TP-GNN": lambda **k: TPGNN(**k),
    "TP-GNN w/o phys-graph": lambda **k: TPGNN(use_phys=False, **k),
    "TP-GNN w/o dyn-graph": lambda **k: TPGNN(use_dyn=False, **k),
    "TP-GNN w/o hier-head": lambda **k: TPGNN(hier=False, **k),
    "TP-GNN w/o monotone": lambda **k: TPGNN(monotone=False, **k),
    "TP-GNN w/o coherence": lambda **k: TPGNN(**k),
}
