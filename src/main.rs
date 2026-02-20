use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;
use ndarray::{Array1, s};
use ndarray::parallel::prelude::*;
use rand::prelude::*;
use rand_distr::{StandardNormal, Cauchy};
use candle_core::{Device, Tensor, DType, Result};
use candle_nn::{Linear, LayerNorm, Module, Optimizer, AdamW, ParamsAdamW, VarBuilder, VarMap};
use crossbeam_channel::unbounded;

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

#[derive(Clone, Copy)]
enum CodecMode {
    Standard,
    Braille,
    Hex,
    Control,
}

struct AdaptiveUniverse {
    state: Array1<f32>,
    bias: Array1<f32>,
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
        let s_view = self.state.view();
        let b_view = self.bias.view();
        
        let mut nb = Array1::zeros(n);
        nb.as_slice_mut().unwrap().par_iter_mut().enumerate().for_each(|(i, val)| {
            let left = if i == 0 { n - 1 } else { i - 1 };
            let right = if i == n - 1 { 0 } else { i + 1 };
            *val = 0.25 * (s_view[left] + s_view[right]) + 0.5 * s_view[i];
        });

        let mut next_state = Array1::zeros(n);
        next_state.as_slice_mut().unwrap().par_iter_mut().enumerate().for_each(|(i, val)| {
            let s = s_view[i];
            let b = b_view[i];
            let local_lambda = CHAOS_LAMBDA * (1.0 - b * 0.1);
            let frac = s * (1.0 - s) * local_lambda;
            
            let mut tmp = nb[i] + frac - 1.0 + (b * 0.05);
            tmp = 1.0 / (1.0 + (-tmp).exp());
            
            let mut rng = thread_rng();
            let noise: f32 = rng.sample(StandardNormal);
            *val = (tmp + THERMAL_NOISE * noise).clamp(0.0, 1.0);
        });
        
        self.state = next_state;
    }

    fn radiate(&mut self) {
        let mut rng = thread_rng();
        if rng.gen_range(0..100) < 12 {
            let rad_amp = self.rad_amp;
            self.state.as_slice_mut().unwrap().par_iter_mut().for_each(|val| {
                let mut rng = thread_rng();
                if rng.gen::<f32>() > 0.95 {
                    let cauchy = Cauchy::new(0.0, 1.0).unwrap();
                    let step: f32 = rng.sample(cauchy);
                    *val = (*val + step * rad_amp).clamp(0.0, 1.0);
                }
            });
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

struct RenderData {
    mse: f32,
    depth: usize,
    state: Array1<f32>,
    event: Option<String>,
}

struct MetabolicEngine {
    universe: Arc<Mutex<AdaptiveUniverse>>,
    observer: SculptableObserver,
    optimizer: AdamW,
    history: Vec<f32>,
    mse_window: VecDeque<f32>,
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
            device,
            codec,
        })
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

    fn run(self, iterations: usize) -> Result<()> {
        let (tx_render, rx_render) = unbounded::<RenderData>();
        let (tx_bias, rx_bias) = unbounded::<Array1<f32>>();
        
        // Wrap Engine in Arc<Mutex> to share it between Trainer and Renderer
        let engine = Arc::new(Mutex::new(self));
        
        // 1. UNIVERSE THREAD
        let universe_clone = Arc::clone(&engine.lock().unwrap().universe);
        thread::spawn(move || {
            loop {
                {
                    let mut uni = universe_clone.lock().unwrap();
                    if !uni.running { break; }
                    uni.step();
                    uni.radiate();
                    
                    if let Ok(new_bias) = rx_bias.try_recv() {
                        uni.bias = new_bias;
                    }
                }
                thread::sleep(Duration::from_millis(1));
            }
        });

        // 2. TRAINING THREAD
        let engine_for_train = Arc::clone(&engine);
        thread::spawn(move || {
            for _ in 0..iterations {
                let current_np = {
                    let eng = engine_for_train.lock().unwrap();
                    let uni = eng.universe.lock().unwrap();
                    uni.state.clone()
                };
                
                let (pred, mse, event, l_a) = {
                    let mut eng = engine_for_train.lock().unwrap();
                    let current_t = Tensor::from_slice(current_np.as_slice().unwrap(), (1, WIDTH), &eng.device).unwrap();
                    let pred = eng.observer.forward(&current_t).unwrap();
                    
                    // Send bias update back to universe
                    let pred_np = pred.flatten_all().unwrap().to_vec1::<f32>().unwrap();
                    tx_bias.send(Array1::from_vec(pred_np)).unwrap();

                    thread::sleep(Duration::from_millis(10));
                    
                    let next_np = {
                        let uni = eng.universe.lock().unwrap();
                        uni.state.clone()
                    };
                    let next_t = Tensor::from_slice(next_np.as_slice().unwrap(), (1, WIDTH), &eng.device).unwrap();
                    
                    let (loss, mse) = eng.loss(&pred, &next_t).unwrap();
                    eng.optimizer.backward_step(&loss).unwrap();

                    let (event, _, l_a) = eng.adapt(mse).unwrap();
                    (pred, mse, event, l_a)
                };
                
                tx_render.send(RenderData {
                    mse,
                    depth: l_a,
                    state: current_np,
                    event,
                }).unwrap();
            }
            
            {
                let eng = engine_for_train.lock().unwrap();
                let mut uni = eng.universe.lock().unwrap();
                uni.running = false;
            }
        });

        // 3. RENDERING LOOP (Main Thread)
        for _ in 0..iterations {
            if let Ok(data) = rx_render.recv() {
                let eng = engine.lock().unwrap();
                eng.render(data.mse, data.depth, &data.state, data.event);
            } else {
                break;
            }
        }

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
        arr.iter().map(|&x| {
            let code = 0x2800 + (x * 255.0) as u32;
            std::char::from_u32(code).unwrap_or(' ')
        }).collect()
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

    let engine = MetabolicEngine::new(mode).map_err(|e| anyhow::anyhow!(e))?;
    engine.run(100).map_err(|e| anyhow::anyhow!(e))?;
    Ok(())
}
