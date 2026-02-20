use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::thread;
use ndarray::{Array1, s};
use rand::prelude::*;
use rand_distr::{StandardNormal, Cauchy};
use candle_core::{Device, Tensor, DType, Result};
use candle_nn::{Linear, LayerNorm, Module, Optimizer, AdamW, ParamsAdamW, VarBuilder, VarMap};

const WIDTH: usize = 2000;
const CHAOS_LAMBDA: f32 = 3.99;
const GROWTH_THRESH: f32 = 0.021;
const PRUNE_THRESH: f32 = 0.002;
const ENTROPY_BETA: f32 = 0.01;
const THERMAL_NOISE: f32 = 0.008;
const BASE_PATIENCE: usize = 10;
const MAX_LAYERS: usize = 60;
const LEARNING_RATE: f64 = 0.00317;
const TAPE_COLS: usize = 64;

const VAL_SYMS: [char; 8] = [' ', '·', '░', '▒', '▓', '█', '▪', '■'];

enum CodecMode {
    Standard,
    Braille,
    Hex,
    Control, // Interleaves MSE and Depth into the tape
}

struct AdaptiveUniverse {
    state: Array1<f32>,
    bias: Array1<f32>, // Feedback from Observer
    rad_amp: f32,
    running: bool,
}

impl AdaptiveUniverse {
    fn new() -> Self {
        let mut rng = thread_rng();
        let state = Array1::from_shape_fn(WIDTH, |_| rng.gen::<f32>());
        Self { 
            state, 
            bias: Array1::zeros(WIDTH),
            rad_amp: 0.8, 
            running: true 
        }
    }

    fn step(&mut self) {
        let n = self.state.len();
        let mut nb = Array1::zeros(n);
        for i in 0..n {
            let left = if i == 0 { n - 1 } else { i - 1 };
            let right = if i == n - 1 { 0 } else { i + 1 };
            nb[i] = 0.25 * (self.state[left] + self.state[right]) + 0.5 * self.state[i];
        }

        // Logistic chaos influenced by the Observer's Bias
        // Higher bias = more local stability; Lower bias = more chaos
        let mut frac = &self.state * (1.0 - &self.state);
        for i in 0..n {
            let local_lambda = CHAOS_LAMBDA * (1.0 - self.bias[i] * 0.1);
            frac[i] *= local_lambda;
        }

        let mut tmp = nb + frac - 1.0 + (&self.bias * 0.05); // Inject bias
        tmp.mapv_inplace(|x| 1.0 / (1.0 + (-x).exp()));
        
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

struct ResBlock {
    linear: Linear,
    norm: LayerNorm,
}

impl ResBlock {
    fn new(vb: VarBuilder, dim: usize) -> Result<Self> {
        let linear = candle_nn::linear(dim, dim, vb.pp("linear"))?;
        let norm = candle_nn::layer_norm(dim, 1e-5, vb.pp("norm"))?;
        Ok(Self { linear, norm })
    }
}

impl Module for ResBlock {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let out = self.norm.forward(xs)?;
        let out = self.linear.forward(&out)?;
        let out = out.gelu()?;
        xs + out
    }
}

struct SculptableObserver {
    varmap: VarMap,
    attention: Linear,
    attn_norm: LayerNorm,
    blocks: Vec<ResBlock>,
    device: Device,
}

impl SculptableObserver {
    fn new(device: &Device) -> Result<Self> {
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, device);
        let attention = candle_nn::linear(WIDTH, WIDTH, vb.pp("attn"))?;
        let attn_norm = candle_nn::layer_norm(WIDTH, 1e-5, vb.pp("attn_norm"))?;
        let block_0 = ResBlock::new(vb.pp("block_0"), WIDTH)?;
        Ok(Self { varmap, attention, attn_norm, blocks: vec![block_0], device: device.clone() })
    }

    fn grow(&mut self) -> Result<()> {
        if self.blocks.len() < MAX_LAYERS {
            let vb = VarBuilder::from_varmap(&self.varmap, DType::F32, &self.device);
            let name = format!("block_{}", self.blocks.len());
            self.blocks.push(ResBlock::new(vb.pp(name), WIDTH)?);
        }
        Ok(())
    }

    fn prune(&mut self) {
        if self.blocks.len() > 1 { self.blocks.pop(); }
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let out = self.attention.forward(xs)?;
        let out = self.attn_norm.forward(&out)?;
        let mut out = out;
        for block in &self.blocks { out = block.forward(&out)?; }
        candle_nn::ops::sigmoid(&out)
    }
}

struct MetabolicEngine {
    universe: Arc<Mutex<AdaptiveUniverse>>,
    observer: SculptableObserver,
    optimizer: AdamW,
    history: Vec<f32>,
    mse_window: VecDeque<f32>,
    event_log: Vec<(usize, String)>,
    device: Device,
    codec: CodecMode,
}

impl MetabolicEngine {
    fn new(codec: CodecMode) -> Result<Self> {
        let device = if candle_core::utils::cuda_is_available() {
            Device::new_cuda(0).unwrap_or(Device::Cpu)
        } else {
            Device::Cpu
        };
        let observer = SculptableObserver::new(&device)?;
        let params = ParamsAdamW { lr: LEARNING_RATE, ..Default::default() };
        let optimizer = AdamW::new(observer.varmap.all_vars(), params)?;
        Ok(Self {
            universe: Arc::new(Mutex::new(AdaptiveUniverse::new())),
            observer,
            optimizer,
            history: Vec::new(),
            mse_window: VecDeque::with_capacity(40),
            event_log: Vec::new(),
            device,
            codec,
        })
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
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let n = syms.len();
        arr.iter().map(|&x| {
            let mut idx = 0;
            for k in 1..n {
                let q_idx = ((sorted.len() - 1) as f32 * (k as f32 / n as f32)) as usize;
                if x > sorted[q_idx] { idx = k; } else { break; }
            }
            syms[idx]
        }).collect()
    }

    fn braille_encode(&self, arr: &Array1<f32>) -> String {
        // Map 0.0-1.0 to Braille dot patterns (simplified mapping)
        arr.iter().map(|&x| {
            let code = 0x2800 + (x * 255.0) as u32;
            std::char::from_u32(code).unwrap_or(' ')
        }).collect()
    }

    fn loss(&self, pred: &Tensor, actual: &Tensor) -> Result<(Tensor, f32)> {
        let diff = (pred - actual)?;
        let mse = diff.sqr()?.mean_all()?;
        let mse_val = mse.to_scalar::<f32>()?;
        let p_log = (pred + 1e-8)?.log()?;
        let one_minus_p = (Tensor::ones_like(pred)? - pred)?;
        let one_minus_p_log = (one_minus_p.clone() + 1e-8)?.log()?;
        let h = ((pred * p_log)? + (one_minus_p * one_minus_p_log)?)?.mean_all()?;
        let loss = (mse + h.affine(ENTROPY_BETA as f64, 0.0)?)?;
        Ok((loss, mse_val))
    }

    fn adapt(&mut self, mse: f32) -> Result<(Option<String>, usize, usize)> {
        self.history.push(mse);
        self.mse_window.push_back(mse);
        if self.mse_window.len() > 40 { self.mse_window.pop_front(); }
        let patience = BASE_PATIENCE + self.observer.blocks.len() * 2;
        if self.history.len() < patience { return Ok((None, self.observer.blocks.len(), self.observer.blocks.len())); }
        let avg: f32 = self.history.iter().sum::<f32>() / self.history.len() as f32;
        self.history.clear();
        let old_depth = self.observer.blocks.len();
        if avg > GROWTH_THRESH {
            self.observer.grow()?;
            let mut uni = self.universe.lock().unwrap();
            uni.rad_amp = (uni.rad_amp * 0.7).max(0.1);
            self.optimizer = AdamW::new(self.observer.varmap.all_vars(), ParamsAdamW { lr: LEARNING_RATE, ..Default::default() })?;
            return Ok((Some("NEUROGENESIS".to_string()), old_depth, self.observer.blocks.len()));
        } else if avg < PRUNE_THRESH {
            let b_len = self.observer.blocks.len();
            self.observer.prune();
            if self.observer.blocks.len() < b_len {
                let mut uni = self.universe.lock().unwrap();
                uni.rad_amp = (uni.rad_amp * 1.3).min(0.98);
                self.optimizer = AdamW::new(self.observer.varmap.all_vars(), ParamsAdamW { lr: LEARNING_RATE, ..Default::default() })?;
                return Ok((Some("PRUNING".to_string()), old_depth, self.observer.blocks.len()));
            }
        }
        Ok((None, old_depth, self.observer.blocks.len()))
    }

    fn run(&mut self, iterations: usize) -> Result<()> {
        let universe_clone = Arc::clone(&self.universe);
        thread::spawn(move || {
            loop {
                {
                    let mut uni = universe_clone.lock().unwrap();
                    if !uni.running { break; }
                    uni.step();
                }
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
            }
        });

        for _i in 0..iterations {
            let current_np = { self.universe.lock().unwrap().state.clone() };
            let current_t = Tensor::from_slice(current_np.as_slice().unwrap(), (1, WIDTH), &self.device)?;
            let pred = self.observer.forward(&current_t)?;
            
            // FEEDBACK: Update Universe bias with Observer's predictions
            {
                let pred_np = pred.flatten_all()?.to_vec1::<f32>()?;
                let mut uni = self.universe.lock().unwrap();
                uni.bias = Array1::from_vec(pred_np);
            }

            let next_np = { self.universe.lock().unwrap().state.clone() };
            let next_t = Tensor::from_slice(next_np.as_slice().unwrap(), (1, WIDTH), &self.device)?;
            let (loss, mse) = self.loss(&pred, &next_t)?;
            self.optimizer.backward_step(&loss)?;

            let (event, _, l_a) = self.adapt(mse)?;
            self.render(mse, l_a, &current_np, event);
        }
        { self.universe.lock().unwrap().running = false; }
        Ok(())
    }

    fn render(&self, mse: f32, depth: usize, state: &Array1<f32>, event: Option<String>) {
        let pooled = self.pool(state);
        match self.codec {
            CodecMode::Standard => {
                println!("{}", self.qencode(&pooled, &VAL_SYMS));
            },
            CodecMode::Braille => {
                println!("{}", self.braille_encode(&pooled));
            },
            CodecMode::Hex => {
                let hex: String = pooled.iter().map(|&x| format!("{:02x}", (x * 255.0) as u8)).collect();
                println!("{}", hex);
            },
            CodecMode::Control => {
                let tag = if let Some(e) = event { format!("|{}|", e) } else { "".to_string() };
                println!("{}[M:{:.4} L:{:02}]{}", self.qencode(&pooled, &VAL_SYMS), mse, depth, tag);
            }
        }
    }
}

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let mode = if args.len() > 1 {
        match args[1].as_str() {
            "braille" => CodecMode::Braille,
            "hex"     => CodecMode::Hex,
            "control" => CodecMode::Control,
            _         => CodecMode::Standard,
        }
    } else {
        CodecMode::Standard
    };

    let mut engine = MetabolicEngine::new(mode).map_err(|e| anyhow::anyhow!(e))?;
    engine.run(100).map_err(|e| anyhow::anyhow!(e))?;
    Ok(())
}
