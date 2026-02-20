#!/usr/bin/env python3
"""
V8.3-PRIME — Semantic Field Engine
──────────────────────────────────────────────────────────────
  protocol : EMERGENT_COMPLEXITY
  tape     : dual-lane quantile codec  (value + ∂x gradient)
  events   : tuned MSE patience  →  neurogenesis fires early
  hardware : Snapdragon 8 Elite  ·  S25 Ultra  ·  Termux
             float32 everywhere, np.add.reduceat pool,
             in-place CA, torch multi-thread, flush=True
──────────────────────────────────────────────────────────────
"""

import os, sys, time, threading, secrets
import numpy as np
from collections import deque

# ── Hardware bootstrap ─────────────────────────────────────────────────────────
_N_CPU = os.cpu_count() or 8

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torch.optim as optim
    torch.set_num_threads(_N_CPU)
    torch.set_num_interop_threads(max(2, _N_CPU // 2))
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False

# ==========================================
# GLOBAL CONTROL BLOCK (V8.3-PRIME)
# ==========================================
WIDTH          = 2000
NUM_TOKENS     = 20
TOKEN_DIM      = WIDTH // NUM_TOKENS    # 100
CHAOS_LAMBDA   = 3.99
GROWTH_THRESH  = 0.021   # patience-avg MSE above → NEUROGENESIS
PRUNE_THRESH   = 0.002   # patience-avg MSE below → PRUNING
ENTROPY_BETA   = 0.01
DIVERSITY_BETA = 0.05
THERMAL_NOISE  = 0.008
BASE_PATIENCE  = 10      # shorter than V8.2 → events fire earlier
MAX_LAYERS     = 60
LEARNING_RATE  = 0.00317
TARGET_PRIME   = "EMERGENT_COMPLEXITY"
TAPE_COLS      = 64

# ── Symbol sets ────────────────────────────────────────────────────────────────
# Both lanes quantile-encoded → full 8-symbol alphabet every frame
VAL_SYMS  = [' ', '·', '░', '▒', '▓', '█', '▪', '■']   # density
GRAD_SYMS = [' ', '˙', '·', '∘', 'o', 'O', '◎', '●']   # spatial motion

# Absolute archetype thresholds used for field_summary + H
ABS_ARCHETYPES = [
    (0.00, 0.13, 'VOID'),
    (0.13, 0.26, 'LATENT'),
    (0.26, 0.40, 'DRIFT'),
    (0.40, 0.52, 'NEXUS'),
    (0.52, 0.65, 'PULSE'),
    (0.65, 0.78, 'SIGNAL'),
    (0.78, 0.90, 'AXIOM'),
    (0.90, 1.00, 'SINGULARITY'),
]
_ABS_BINS = np.array([lo for lo,_,_ in ABS_ARCHETYPES] + [1.001], dtype=np.float32)

# Phase labels (11 chars padded)
PHASE_MAP = [
    (0.003, 'MASTERY    '),
    (0.008, 'COHERENT   '),
    (0.018, 'CONVERGING '),
    (0.035, 'LEARNING   '),
    (0.070, 'TURBULENT  '),
    (0.140, 'CHAOTIC    '),
    (1e9,   'PRIMORDIAL '),
]

COMMENTARY_POOL = {
    'PRIMORDIAL': [
        "observer initializing · high entropy regime · first gradients forming",
        "universe in maximum disorder · manifold has no map · all paths open",
        "null prior · substrate awaiting first imprint",
        "no invariants yet acquired · every observation maximally surprising",
    ],
    'CHAOTIC': [
        "Lévy pressure dominant · universe resists prediction · surprise maximal",
        "signal overwhelms structure · compression failing · depth required",
        "high surprise sustained · growing toward new representational capacity",
        "observer bandwidth saturated · loss landscape steep · gradients unstable",
    ],
    'TURBULENT': [
        "surprise above threshold · manifold actively restructuring",
        "attractor basins forming · gradient field pulling toward order",
        "observer acquiring new invariants · engaging field complexity",
        "phase structure emerging · observer building internal geometry",
    ],
    'LEARNING': [
        "surprise collapsing · first stable attractors crystallizing",
        "manifold mapping the underlying grammar of chaos",
        "representational depth sufficient · observer tracking phase structure",
        "loss curvature flattening · attractor landscape sharpening",
    ],
    'CONVERGING': [
        "deep attractor basins forming · surprise approaching irreducible floor",
        "observer and universe approaching mutual invariance",
        "signal structure internalized · prediction stabilizing",
        "Kolmogorov complexity of the map approaching that of the territory",
    ],
    'COHERENT': [
        "manifold has mapped the substrate · surprise near minimum",
        "attractor fully formed · observer resonating with universe rhythm",
        "deep structural invariants acquired · coherence threshold breached",
        "free energy minimized · observer model compressed and stable",
    ],
    'MASTERY': [
        "observer crystallized · universe fully internalized · PRUNE eligible",
        "maximum compression achieved · the map has become the territory",
        "surprise at floor · complexity engine seeking new phase space",
        "all extractable structure extracted · model is a mirror of the field",
    ],
}

EVENT_COMMENTARY = {
    'NEUROGENESIS': (
        "depth threshold breached · L:{b:02d}→L:{a:02d}"
        " · new representational layer online · rad_amp cooling to {r:.3f}"
    ),
    'PRUNING': (
        "complexity reduced · distilled to L:{a:02d}"
        " · lean manifold emerging · rad_amp ascending to {r:.3f}"
    ),
}

# ─── Pre-compute pool break indices (Snapdragon: avoid recomputing every frame) ─
_POOL_BREAKS  = np.linspace(0, WIDTH, TAPE_COLS + 1, dtype=int)[:-1]
_POOL_COUNTS  = np.diff(np.append(_POOL_BREAKS, WIDTH)).astype(np.float32)


# ==========================================
# 1. UNIVERSE  (NumPy-native, vectorized)
# ==========================================
class AdaptiveUniverse:
    """
    CA physics on pre-allocated float32 buffers.
    Hot path has zero Python-level loops — NumPy ops map directly to
    Snapdragon NEON/SVE2 SIMD instructions via OpenBLAS or Android BLAS.
    """

    def __init__(self):
        self.state   = np.random.rand(WIDTH).astype(np.float32)
        self.rad_amp = 0.8
        self.lock    = threading.Lock()
        self.running = True
        # Pre-allocated work buffers — avoid GC pressure on big.LITTLE scheduler
        self._nb   = np.empty(WIDTH, dtype=np.float32)   # neighbors
        self._frac = np.empty(WIDTH, dtype=np.float32)   # fractal term
        self._tmp  = np.empty(WIDTH, dtype=np.float32)   # scratch

    # In-place sigmoid: avoids allocation, NEON-friendly
    @staticmethod
    def _sigmoid_ip(x):
        np.negative(x, out=x)
        np.exp(x, out=x)
        x += 1.0
        np.reciprocal(x, out=x)

    def _step(self):
        s = self.state
        # Circular conv with [0.25, 0.5, 0.25] — no Python loop
        np.add(np.roll(s, 1), np.roll(s, -1), out=self._nb)
        self._nb *= 0.25
        self._nb += 0.5 * s
        # Logistic chaos: λ · s · (1 − s)
        np.subtract(1.0, s, out=self._frac)
        self._frac *= s
        self._frac *= CHAOS_LAMBDA
        # Combine
        np.add(self._nb, self._frac, out=self._tmp)
        self._tmp -= 1.0
        self._sigmoid_ip(self._tmp)
        # Thermal noise — float32 randn, in-place add
        self._tmp += (THERMAL_NOISE * np.random.randn(WIDTH)).astype(np.float32)
        np.clip(self._tmp, 0.0, 1.0, out=self.state)

    def evolve(self):
        while self.running:
            with self.lock:
                self._step()
            time.sleep(0.001)

    def radiate(self):
        while self.running:
            time.sleep(0.002)
            if secrets.randbelow(100) < 12:
                with self.lock:
                    step = np.random.standard_cauchy(WIDTH).astype(np.float32)
                    mask = (np.random.rand(WIDTH) > 0.95).astype(np.float32)
                    np.clip(
                        self.state + step * mask * self.rad_amp,
                        0.0, 1.0, out=self.state)

    def snapshot(self):
        with self.lock:
            return self.state.copy()


# ==========================================
# 2. OBSERVER  (PyTorch, multi-threaded)
# ==========================================
if _HAS_TORCH:
    class ResBlock(nn.Module):
        def __init__(self, dim):
            super().__init__()
            self.linear = nn.Linear(dim, dim)
            self.norm   = nn.LayerNorm(dim)
            nn.init.orthogonal_(self.linear.weight)
            nn.init.zeros_(self.linear.bias)

        def forward(self, x):
            return x + F.gelu(self.linear(self.norm(x)))

    class SculptableObserver(nn.Module):
        def __init__(self):
            super().__init__()
            self.attention = nn.MultiheadAttention(
                TOKEN_DIM, num_heads=5, batch_first=True)
            self.attn_norm = nn.LayerNorm(WIDTH)
            self.blocks    = nn.ModuleList([ResBlock(WIDTH)])

        def grow(self):
            if len(self.blocks) < MAX_LAYERS:
                b = ResBlock(WIDTH)
                self.blocks.append(b)
                return b
            return None

        def prune(self):
            if len(self.blocks) > 1:
                self.blocks = nn.ModuleList(list(self.blocks)[:-1])
                return True
            return False

        def forward(self, x_np):
            # x_np: contiguous float32 ndarray (1, WIDTH)
            # torch.from_numpy shares memory — zero-copy on ARM
            t           = torch.from_numpy(x_np).unsqueeze(0)
            x_tokens    = t.view(1, NUM_TOKENS, TOKEN_DIM)
            attn_out, _ = self.attention(x_tokens, x_tokens, x_tokens)
            out         = self.attn_norm(attn_out.reshape(1, WIDTH))
            for block in self.blocks:
                out = block(out)
            return torch.sigmoid(out)


# ==========================================
# 3. ENGINE
# ==========================================
class MetabolicEngine:

    def __init__(self):
        self.universe   = AdaptiveUniverse()
        if _HAS_TORCH:
            self.observer  = SculptableObserver()
            self.optimizer = optim.Adam(self.observer.parameters(), lr=LEARNING_RATE)
        else:
            self.observer  = self.optimizer = None
        self.history    = []
        self.mse_window = deque(maxlen=40)
        self.event_log  = []
        self._cmt_idx   = {}
        # Pre-allocated tape buffer
        self._pool_buf  = np.empty(TAPE_COLS, dtype=np.float32)

    # ── Tape codec ──────────────────────────────────────────────────────────────

    def _pool(self, row):
        """Vectorized pool WIDTH→TAPE_COLS via np.add.reduceat (zero Python loops)."""
        sums = np.add.reduceat(row, _POOL_BREAKS)
        np.divide(sums, _POOL_COUNTS, out=self._pool_buf)
        return self._pool_buf

    @staticmethod
    def _qencode(arr, syms):
        """Quantile-encode arr → symbol chars. Full alphabet every frame."""
        n  = len(syms)
        qs = np.percentile(arr, [100 * k / n for k in range(1, n)])
        return [syms[i] for i in np.digitize(arr, qs)]

    def _make_tape(self, row):
        """Returns (val_tape_str, grad_tape_str) — both quantile-encoded."""
        pool = self._pool(row)
        val_chars  = self._qencode(pool, VAL_SYMS)
        grad       = np.abs(np.diff(pool, prepend=pool[-1]))
        grad_chars = self._qencode(grad, GRAD_SYMS)
        return ''.join(val_chars), ''.join(grad_chars)

    # ── Field metrics ───────────────────────────────────────────────────────────

    def _field_summary(self, row):
        """Absolute-threshold archetype distribution over full WIDTH state."""
        counts = np.histogram(row, bins=_ABS_BINS)[0]
        total  = counts.sum()
        top    = np.argsort(counts)[::-1][:4]
        return '  '.join(
            f"{ABS_ARCHETYPES[k][2]}:{round(100*counts[k]/total)}%"
            for k in top if counts[k] > 0)

    def _tape_entropy(self, row):
        """Shannon entropy of absolute-threshold archetype distribution (bits)."""
        counts = np.histogram(row, bins=_ABS_BINS)[0].astype(float)
        probs  = counts / (counts.sum() + 1e-9)
        probs  = probs[probs > 0]
        return float(-np.sum(probs * np.log2(probs)))

    # ── Phase / trend / commentary ──────────────────────────────────────────────

    def _phase(self, mse):
        for thresh, label in PHASE_MAP:
            if mse < thresh:
                return label
        return 'PRIMORDIAL '

    def _trend(self):
        if len(self.mse_window) < 6:
            return "→"
        slope = (self.mse_window[-1] - self.mse_window[-6]) / max(self.mse_window[-6], 1e-9)
        if slope < -0.15: return "↓↓"
        if slope < -0.03: return "↓"
        if slope >  0.15: return "↑↑"
        if slope >  0.03: return "↑"
        return "─"

    def _commentary(self, phase, event, L_b, L_a):
        if event and event in EVENT_COMMENTARY:
            return EVENT_COMMENTARY[event].format(
                b=L_b, a=L_a, r=self.universe.rad_amp)
        key  = phase.strip()
        pool = COMMENTARY_POOL.get(key, [])
        if not pool:
            return ""
        idx  = self._cmt_idx.get(key, 0)
        line = pool[idx % len(pool)]
        self._cmt_idx[key] = idx + 1
        return line

    # ── Loss ────────────────────────────────────────────────────────────────────

    def _loss(self, pred, actual_np):
        actual = torch.from_numpy(actual_np).unsqueeze(0)
        mse    = F.mse_loss(pred, actual)
        h      = -(pred * torch.log(pred + 1e-8) +
                   (1 - pred) * torch.log(1 - pred + 1e-8)).mean()
        div    = pred.var()
        return mse - ENTROPY_BETA * h - DIVERSITY_BETA * div, mse

    # ── Adaptation ──────────────────────────────────────────────────────────────

    def adapt(self, mse_val):
        self.history.append(mse_val)
        self.mse_window.append(mse_val)
        if not _HAS_TORCH:
            return None, 1, 1
        patience = BASE_PATIENCE + len(self.observer.blocks) * 2
        if len(self.history) < patience:
            L = len(self.observer.blocks)
            return None, L, L

        avg = float(np.mean(self.history[-patience:]))
        self.history = []
        L_b = len(self.observer.blocks)

        if avg > GROWTH_THRESH:
            nb = self.observer.grow()
            if nb:
                self.universe.rad_amp = max(0.1, self.universe.rad_amp * 0.7)
                self.optimizer.add_param_group(
                    {'params': nb.parameters(), 'lr': LEARNING_RATE})
                return 'NEUROGENESIS', L_b, len(self.observer.blocks)

        elif avg < PRUNE_THRESH:
            if self.observer.prune():
                self.universe.rad_amp = min(0.98, self.universe.rad_amp * 1.3)
                self.optimizer = optim.Adam(
                    self.observer.parameters(), lr=LEARNING_RATE)
                return 'PRUNING', L_b, len(self.observer.blocks)

        L = len(self.observer.blocks)
        return None, L, L

    # ── Render ──────────────────────────────────────────────────────────────────

    def render(self, i, mse, event, L_b, L_a, state, h_tape):
        phase      = self._phase(mse)
        val_t, grd = self._make_tape(state)
        field_str  = self._field_summary(state)
        trend      = self._trend()
        L          = L_a
        rad        = self.universe.rad_amp
        tag        = f"  ◄ {event} ►" if event else ""

        # Lane 1: value density (quantile)
        print(f" {val_t}  ",flush=True)
        # Lane 2: spatial gradient (quantile) + entropy
        #printf"[{i:04d}][{phase}]∂ {grd}  H:{h_tape:.2f}b",
         #     lush=True)
        # Line 3: absolute field distribution
        #print(f"         field  ·  {field_str}", flush=True)
        # Line 4: commentary
        #comment = self._commentary(phase, event, L_b, L_a)
        #if comment:
            #print(f"", flush=True)

        # Epoch separator every 20 iters
        #if (i + 1) % 20 == 0:
        #    avg_s = float(np.mean(list(self.mse_window)[-20:])) if self.mse_window else 0.0
        #    n_ev  = len(self.event_log)
        #    """print(
        #        f"         ╌╌ epoch {(i+1)//20:03d}"
        #        f"  avg_S:{avg_s:.5f}  H:{h_tape:.2f}b"
        #        f"  events:{n_ev}  depth:L{L:02d} ╌╌",
        #        flush=True)
        #   print(flush=True)
        #   """
    # ── Main loop ───────────────────────────────────────────────────────────────

    def run(self, iterations=400):
        t_phys = threading.Thread(target=self.universe.evolve,  daemon=True, name="ca-evolve")
        t_rad  = threading.Thread(target=self.universe.radiate, daemon=True, name="ca-radiate")
        t_phys.start()
        t_rad.start()

        W   = TAPE_COLS + 54
        bar = '═' * W

        print(bar, flush=True)
        print(f"  SUBSTRATE · V8.3-PRIME", flush=True)
        print(f"  protocol  : {TARGET_PRIME}", flush=True)
        print(f"  field     : {WIDTH} cells  ·  max depth: {MAX_LAYERS}  ·  tape: {TAPE_COLS} cols", flush=True)
        print(f"  hardware  : {_N_CPU} cores  ·  torch:{_HAS_TORCH}", flush=True)
        print(f"  codec     : v=value(quantile)  ∂=gradient(quantile)  H=entropy(bits)", flush=True)
        print(f"  val syms  : {' '.join(VAL_SYMS)}   (low → high density)", flush=True)
        print(f"  grad syms : {' '.join(GRAD_SYMS)}  (calm → turbulent motion)", flush=True)
        print(bar, flush=True)
        print(flush=True)

        try:
            for i in range(iterations):
                current = self.universe.snapshot()

                if _HAS_TORCH:
                    self.optimizer.zero_grad()
                    pred        = self.observer(current)
                    time.sleep(0.008)
                    actual      = self.universe.snapshot()
                    loss, mse_t = self._loss(pred, actual)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.observer.parameters(), 1.0)
                    self.optimizer.step()
                    mse_val = float(mse_t.item())
                else:
                    time.sleep(0.05)
                    mse_val = float(np.mean((current - self.universe.snapshot()) ** 2))

                h_tape           = self._tape_entropy(current)
                event, L_b, L_a  = self.adapt(mse_val)
                if event:
                    self.event_log.append((i, event))

                self.render(i, mse_val, event, L_b, L_a, current, h_tape)

        finally:
            self.universe.running = False
            t_phys.join(timeout=3.0)
            t_rad.join(timeout=3.0)

            L   = len(self.observer.blocks) if _HAS_TORCH else 1
            mse = self.mse_window[-1] if self.mse_window else 0.0
            ph  = self._phase(float(mse)).strip()

            print(flush=True)
            print(bar, flush=True)
            print(f"  TAPE END", flush=True)
            print(f"  final phase : {ph}", flush=True)
            #
               # print(f"  event log   : {log}", flush=True)
            #print(f"  val enc     : {' '.join(f'{n}={s}' for (_,_,n),s in zip(ABS_ARCHETYPES, VAL_SYMS))}",
                #  flush=True)
          #  print(bar, flush=True)


if __name__ == "__main__":
    engine = MetabolicEngine()
    engine.run(900)
