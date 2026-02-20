use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;
use ndarray::{Array1, s};
use rand::prelude::*;
use rand_distr::{StandardNormal, Cauchy};
use std::f32::consts::E;

const WIDTH: usize = 2000;
const NUM_TOKENS: usize = 20;
const TOKEN_DIM: usize = WIDTH / NUM_TOKENS;
const CHAOS_LAMBDA: f32 = 3.99;
const GROWTH_THRESH: f32 = 0.021;
const PRUNE_THRESH: f32 = 0.002;
const ENTROPY_BETA: f32 = 0.01;
const DIVERSITY_BETA: f32 = 0.05;
const THERMAL_NOISE: f32 = 0.008;
const BASE_PATIENCE: usize = 10;
const MAX_LAYERS: usize = 60;
const LEARNING_RATE: f32 = 0.00317;
const TARGET_PRIME: &str = "EMERGENT_COMPLEXITY";
const TAPE_COLS: usize = 64;

const VAL_SYMS: [char; 8] = [' ', '·', '░', '▒', '▓', '█', '▪', '■'];
const GRAD_SYMS: [char; 8] = [' ', '˙', '·', '∘', 'o', 'O', '◎', '●'];

const ABS_ARCHETYPES: [(f32, f32, &str); 8] = [
    (0.00, 0.13, "VOID"),
    (0.13, 0.26, "LATENT"),
    (0.26, 0.40, "DRIFT"),
    (0.40, 0.52, "NEXUS"),
    (0.52, 0.65, "PULSE"),
    (0.65, 0.78, "SIGNAL"),
    (0.78, 0.90, "AXIOM"),
    (0.90, 1.00, "SINGULARITY"),
];

const PHASE_MAP: [(f32, &str); 7] = [
    (0.003, "MASTERY    "),
    (0.008, "COHERENT   "),
    (0.018, "CONVERGING "),
    (0.035, "LEARNING   "),
    (0.070, "TURBULENT  "),
    (0.140, "CHAOTIC    "),
    (1e9,   "PRIMORDIAL "),
];

struct AdaptiveUniverse {
    state: Array1<f32>,
    rad_amp: f32,
    running: bool,
}

impl AdaptiveUniverse {
    fn new() -> Self {
        let mut rng = thread_rng();
        let state = Array1::from_shape_fn(WIDTH, |_| rng.gen::<f32>());
        Self {
            state,
            rad_amp: 0.8,
            running: true,
        }
    }

    fn step(&mut self) {
        let n = self.state.len();
        let mut nb = Array1::zeros(n);
        
        // Circular convolution with [0.25, 0.5, 0.25]
        for i in 0..n {
            let left = if i == 0 { n - 1 } else { i - 1 };
            let right = if i == n - 1 { 0 } else { i + 1 };
            nb[i] = 0.25 * (self.state[left] + self.state[right]) + 0.5 * self.state[i];
        }

        let mut frac = &self.state * (1.0 - &self.state) * CHAOS_LAMBDA;
        let mut tmp = nb + frac - 1.0;
        
        // In-place sigmoid
        tmp.mapv_inplace(|x| 1.0 / (1.0 + (-x).exp()));
        
        // Thermal noise
        let mut rng = thread_rng();
        tmp.mapv_inplace(|x| {
            let noise: f32 = rng.sample(StandardNormal);
            (x + THERMAL_NOISE * noise).clamp(0.0, 1.0)
        });

        self.state = tmp;
    }

    fn radiate(&mut self) {
        let mut rng = thread_rng();
        if rng.gen_range(0..100) < 12 {
            let n = self.state.len();
            let cauchy = Cauchy::new(0.0, 1.0).unwrap();
            for i in 0..n {
                if rng.gen::<f32>() > 0.95 {
                    let step: f32 = rng.sample(cauchy);
                    self.state[i] = (self.state[i] + step * self.rad_amp).clamp(0.0, 1.0);
                }
            }
        }
    }
}

struct MetabolicEngine {
    universe: Arc<Mutex<AdaptiveUniverse>>,
    history: Vec<f32>,
    mse_window: VecDeque<f32>,
    event_log: Vec<(usize, String)>,
    depth: usize,
}

impl MetabolicEngine {
    fn new() -> Self {
        Self {
            universe: Arc::new(Mutex::new(AdaptiveUniverse::new())),
            history: Vec::new(),
            mse_window: VecDeque::with_capacity(40),
            event_log: Vec::new(),
            depth: 1,
        }
    }

    fn pool(&self, row: &Array1<f32>) -> Array1<f32> {
        let mut pooled = Array1::zeros(TAPE_COLS);
        let chunk_size = WIDTH / TAPE_COLS;
        for i in 0..TAPE_COLS {
            let start = i * chunk_size;
            let end = (i + 1) * chunk_size;
            pooled[i] = row.slice(s![start..end]).mean().unwrap_or(0.0);
        }
        pooled
    }

    fn qencode(&self, arr: &Array1<f32>, syms: &[char]) -> String {
        let mut sorted = arr.to_vec();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let n = syms.len();
        
        arr.iter().map(|&x| {
            let mut idx = 0;
            for k in 1..n {
                let p = k as f32 / n as f32;
                let q_idx = ((sorted.len() - 1) as f32 * p) as usize;
                if x > sorted[q_idx] {
                    idx = k;
                } else {
                    break;
                }
            }
            syms[idx]
        }).collect()
    }

    fn tape_entropy(&self, row: &Array1<f32>) -> f32 {
        let mut counts = [0usize; 8];
        for &x in row.iter() {
            for (i, (lo, hi, _)) in ABS_ARCHETYPES.iter().enumerate() {
                if x >= *lo && x < *hi {
                    counts[i] += 1;
                    break;
                }
                if i == 7 && x >= 0.9 { // Catch edge cases
                     counts[i] += 1;
                }
            }
        }
        let total = row.len() as f32;
        let mut entropy = 0.0;
        for &c in counts.iter() {
            if c > 0 {
                let p = c as f32 / total;
                entropy -= p * p.log2();
            }
        }
        entropy
    }

    fn phase(&self, mse: f32) -> &str {
        for (thresh, label) in PHASE_MAP.iter() {
            if mse < *thresh {
                return label;
            }
        }
        "PRIMORDIAL "
    }

    fn field_summary(&self, row: &Array1<f32>) -> String {
        let mut counts = [0usize; 8];
        for &x in row.iter() {
            for (i, (lo, hi, _)) in ABS_ARCHETYPES.iter().enumerate() {
                if x >= *lo && (x < *hi || (i == 7 && x <= 1.0)) {
                    counts[i] += 1;
                    break;
                }
            }
        }
        let total = row.len() as f32;
        let mut results = Vec::new();
        let mut indices: Vec<usize> = (0..8).collect();
        indices.sort_by_key(|&i| std::cmp::Reverse(counts[i]));
        
        for &i in indices.iter().take(4) {
            if counts[i] > 0 {
                results.push(format!("{}:{}%", ABS_ARCHETYPES[i].2, (100.0 * counts[i] as f32 / total).round()));
            }
        }
        results.join("  ")
    }

    fn adapt(&mut self, mse: f32) -> (Option<String>, usize, usize) {
        self.history.push(mse);
        self.mse_window.push_back(mse);
        if self.mse_window.len() > 40 {
            self.mse_window.pop_front();
        }

        let patience = BASE_PATIENCE + self.depth * 2;
        if self.history.len() < patience {
            return (None, self.depth, self.depth);
        }

        let avg: f32 = self.history.iter().sum::<f32>() / self.history.len() as f32;
        self.history.clear();
        let old_depth = self.depth;

        if avg > GROWTH_THRESH {
            if self.depth < MAX_LAYERS {
                self.depth += 1;
                let mut uni = self.universe.lock().unwrap();
                uni.rad_amp = (uni.rad_amp * 0.7).max(0.1);
                return (Some("NEUROGENESIS".to_string()), old_depth, self.depth);
            }
        } else if avg < PRUNE_THRESH {
            if self.depth > 1 {
                self.depth -= 1;
                let mut uni = self.universe.lock().unwrap();
                uni.rad_amp = (uni.rad_amp * 1.3).min(0.98);
                return (Some("PRUNING".to_string()), old_depth, self.depth);
            }
        }

        (None, self.depth, self.depth)
    }

    fn run(&mut self, iterations: usize) {
        let universe_clone = Arc::clone(&self.universe);
        thread::spawn(move || {
            loop {
                {
                    let mut uni = universe_clone.lock().unwrap();
                    if !uni.running { break; }
                    uni.step();
                }
                thread::sleep(Duration::from_millis(1));
            }
        });

        let universe_clone_rad = Arc::clone(&self.universe);
        thread::spawn(move || {
            loop {
                {
                    let mut uni = universe_clone_rad.lock().unwrap();
                    if !uni.running { break; }
                    uni.radiate();
                }
                thread::sleep(Duration::from_millis(2));
            }
        });

        let bar = "═".repeat(TAPE_COLS + 54);
        println!("{}", bar);
        println!("  SUBSTRATE · V8.3-PRIME (RUST)");
        println!("  protocol  : {}", TARGET_PRIME);
        println!("  field     : {} cells  ·  max depth: {}  ·  tape: {} cols", WIDTH, MAX_LAYERS, TAPE_COLS);
        println!("  codec     : v=value(quantile)  ∂=gradient(quantile)  H=entropy(bits)");
        println!("  val syms  : {}   (low → high density)", VAL_SYMS.iter().collect::<String>());
        println!("  grad syms : {}  (calm → turbulent motion)", GRAD_SYMS.iter().collect::<String>());
        println!("{}", bar);
        println!();

        for i in 0..iterations {
            let current = {
                let uni = self.universe.lock().unwrap();
                uni.state.clone()
            };

            // Simplified simulation of "Observer" update time
            thread::sleep(Duration::from_millis(8));
            
            let next = {
                let uni = self.universe.lock().unwrap();
                uni.state.clone()
            };
            
            let mse: f32 = current.iter().zip(next.iter())
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f32>() / WIDTH as f32;

            let h_tape = self.tape_entropy(&current);
            let (event, l_b, l_a) = self.adapt(mse);
            if let Some(ref e) = event {
                self.event_log.push((i, e.clone()));
            }

            self.render(i, mse, event, l_b, l_a, &current, h_tape);
        }

        {
            let mut uni = self.universe.lock().unwrap();
            uni.running = false;
        }

        println!();
        println!("{}", bar);
        println!("  TAPE END");
        let last_mse = self.mse_window.back().cloned().unwrap_or(0.0);
        println!("  final phase : {}", self.phase(last_mse).trim());
        println!("{}", bar);
    }

    fn render(&self, i: usize, mse: f32, event: Option<String>, l_b: usize, l_a: usize, state: &Array1<f32>, h_tape: f32) {
        let pooled = self.pool(state);
        let val_t = self.qencode(&pooled, &VAL_SYMS);
        
        let mut grad = Array1::zeros(TAPE_COLS);
        for j in 0..TAPE_COLS {
            let prev = if j == 0 { TAPE_COLS - 1 } else { j - 1 };
            grad[j] = (pooled[j] - pooled[prev]).abs();
        }
        let grd = self.qencode(&grad, &GRAD_SYMS);
        
        let phase = self.phase(mse);
        let field_str = self.field_summary(state);

        // Lane 1: value density (quantile) - ALWAYS PRINTED in Python
        println!(" {}  ", val_t);

        // Lane 2: spatial gradient (quantile) + entropy - Commented out in Python
        println!("// [{:04d}][{}]∂ {}  H:{:.2f}b", i, phase, grd, h_tape);
        
        // Line 3: absolute field distribution - Commented out in Python
        println!("//          field  ·  {}", field_str);

        if let Some(e) = event {
            println!("//   ◄ {} ► L:{}→L:{}", e, l_b, l_a);
        }

        if (i + 1) % 20 == 0 {
            let avg_s: f32 = self.mse_window.iter().rev().take(20).sum::<f32>() / 20.0;
            println!("//          ╌╌ epoch {:03d}  avg_S:{:.5f}  H:{:.2f}b  events:{}  depth:L{:02d} ╌╌", 
                     (i + 1) / 20, avg_s, h_tape, self.event_log.len(), l_a);
            println!("//");
        }
    }
}

fn main() {
    let mut engine = MetabolicEngine::new();
    engine.run(100);
}
