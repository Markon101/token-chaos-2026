# Token Chaos 2026 (Rust Port)

A Rust version of the `token_universe_01.py` Semantic Field Engine.

## Features
- Vectorized Cellular Automata (CA) physics via `ndarray`.
- Multi-threaded evolution and radiation (using `std::sync::{Arc, Mutex}`).
- Quantile-encoded tape codec (Value + Gradient).
- Shannon Entropy and Absolute Archetype field metrics.
- Adaptive Metabolic Engine (Growth/Pruning logic).

## Usage
Run with Cargo:
```bash
cargo run --release
```

## Performance
Optimized for performance with `ndarray` and parallel-ready architecture.
