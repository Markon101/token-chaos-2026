use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};
use std::path::Path;
use ndarray::{Array1, Array2, s};
use ndarray::parallel::prelude::*;
use rand::prelude::*;
use rand_distr::{StandardNormal, Cauchy};
use candle_core::{Device, Tensor, DType, Result};
use candle_nn::{Linear, LayerNorm, Module, Optimizer, AdamW, ParamsAdamW, VarBuilder, VarMap};
use crossbeam_channel::unbounded;

// -- Performance Tuned Constants --
const WIDTH: usize = 1200;      
const NUM_TOKENS: usize = 20;
const TOKEN_DIM: usize = WIDTH / NUM_TOKENS; // 60
const GROWTH_THRESH: f32 = 0.025;
const PRUNE_THRESH: f32 = 0.0015;
const ENTROPY_BETA: f32 = 0.012;
const BASE_PATIENCE: usize = 12;
const MAX_LAYERS: usize = 40;   
const LEARNING_RATE: f64 = 0.0035;
const TAPE_COLS: usize = 64;

// -- Titans Memory Constants --
const MEM_DIM: usize = 64;      
const MEM_DECAY: f32 = 0.005;   
const SURPRISE_ALPHA: f32 = 0.15; 

const MODEL_FILE: &str = "model.safetensors";

const VAL_SYMS: [char; 8] = [' ', '·', '░', '▒', '▓', '█', '▪', '■'];
const ATTN_SYMS: [char; 8] = [' ', '˙', '·', '∘', 'o', 'O', '◎', '●'];
const AGENCY_SYMS: [char; 8] = [' ', '>', '»', '→', '⇒', '≡', '⚡', '🔥'];

#[derive(Clone, Copy, PartialEq)]
enum CodecMode {
    Standard,
    Braille,
    Hex,
    Control,
    Creativity,
}

#[derive(Clone, Copy)]
enum InjectionStrategy {
    Start,
    Middle,
    End,
    Scatter,
    Anchor,
}

struct AdaptiveUniverse {
    state: Array1<f32>,
    bias: Array1<f32>,
    attn_map: Array1<f32>,
    chaos_lambda: f32,
    thermal_noise: f32,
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
            attn_map: Array1::ones(WIDTH) * 0.5,
            chaos_lambda: 3.98,
            thermal_noise: 0.008,
            rad_amp: 0.8, 
            running: true 
        }
    }

    fn step(&mut self) {
        let n = self.state.len();
        let s_view = self.state.view();
        let b_view = self.bias.view();
        let a_view = self.attn_map.view();
        let lambda = self.chaos_lambda;
        let t_noise = self.thermal_noise;
        
        let mut nb = Array1::zeros(n);
        nb.as_slice_mut().unwrap().par_iter_mut().enumerate().for_each(|(i, val)| {
            let left = if i == 0 { n - 1 } else { i - 1 };
            let right = if i == n - 1 { 0 } else { i + 1 };
            let attn_influence = 0.22 + (a_view[i] * 0.15); 
            *val = attn_influence * (s_view[left] + s_view[right]) + (1.0 - 2.0 * attn_influence) * s_view[i];
        });

        let mut next_state = Array1::zeros(n);
        next_state.as_slice_mut().unwrap().par_iter_mut().enumerate().for_each(|(i, val)| {
            let s = s_view[i];
            let b = b_view[i];
            let a = a_view[i];
            
            let local_lambda = lambda * (1.0 - b * 0.08 + a * 0.04);
            let frac = s * (1.0 - s) * local_lambda;
            
            let mut tmp = nb[i] + frac - 0.95 + (b * 0.06) - (a * 0.03);
            tmp = 1.0 / (1.0 + (-tmp).exp());
            
            let mut rng = thread_rng();
            let noise_scale = t_noise * (1.8 - a); 
            let noise: f32 = rng.sample(StandardNormal);
            *val = (tmp + noise_scale * noise).clamp(0.0, 1.0);
        });
        
        self.state = next_state;
    }

    fn radiate(&mut self) {
        let mut rng = thread_rng();
        if rng.gen_range(0..100) < 15 {
            let rad_amp = self.rad_amp;
            let a_view = self.attn_map.view();
            self.state.as_slice_mut().unwrap().par_iter_mut().enumerate().for_each(|(i, val)| {
                let mut rng = thread_rng();
                let prob = 0.04 * (1.25 - a_view[i]);
                if rng.gen::<f32>() < prob {
                    let cauchy = Cauchy::new(0.0, 1.0).unwrap();
                    let step: f32 = rng.sample(cauchy);
                    *val = (*val + step * rad_amp).clamp(0.0, 1.0);
                }
            });
        }
    }

    fn drift(&mut self) {
        let mut rng = thread_rng();
        self.chaos_lambda = (self.chaos_lambda + rng.gen_range(-0.06..0.06)).clamp(3.6, 4.0);
        self.thermal_noise = (self.thermal_noise + rng.gen_range(-0.002..0.002)).clamp(0.002, 0.04);
    }
}

// --- Titans Neural Memory Module ---
struct NeuralMemory {
    matrix: Array2<f32>, 
    k_proj: Linear,
    v_proj: Linear,
    q_proj: Linear,
}

impl NeuralMemory {
    fn new(vb: VarBuilder) -> Result<Self> {
        let k_proj = candle_nn::linear(TOKEN_DIM, MEM_DIM, vb.pp("k_proj"))?;
        let v_proj = candle_nn::linear(TOKEN_DIM, MEM_DIM, vb.pp("v_proj"))?;
        let q_proj = candle_nn::linear(TOKEN_DIM, MEM_DIM, vb.pp("q_proj"))?;
        
        let mut matrix = Array2::zeros((MEM_DIM, MEM_DIM));
        
        if let Ok(m_tensor) = vb.get((MEM_DIM, MEM_DIM), "matrix") {
            if let Ok(m_vec) = m_tensor.flatten_all()?.to_vec1::<f32>() {
                if let Ok(m_arr) = Array2::from_shape_vec((MEM_DIM, MEM_DIM), m_vec) {
                    matrix = m_arr;
                    println!("[SYSTEM] Restored Long-Term Neural Memory matrix.");
                }
            }
        }

        Ok(Self {
            matrix,
            k_proj,
            v_proj,
            q_proj,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let q = self.q_proj.forward(&xs.reshape((1, TOKEN_DIM))?)?; 
        let q_np = q.to_vec2::<f32>()?[0].clone();
        
        let mut out_vec = vec![0.0f32; MEM_DIM];
        for i in 0..MEM_DIM {
            for j in 0..MEM_DIM {
                out_vec[i] += q_np[j] * self.matrix[[j, i]];
            }
        }
        
        Tensor::from_slice(&out_vec, (1, MEM_DIM), xs.device())
    }

    fn update(&mut self, xs: &Tensor, surprise: f32) -> Result<()> {
        let k = self.k_proj.forward(&xs.reshape((1, TOKEN_DIM))?)?;
        let v = self.v_proj.forward(&xs.reshape((1, TOKEN_DIM))?)?;
        let k_np = k.to_vec2::<f32>()?[0].clone();
        let v_np = v.to_vec2::<f32>()?[0].clone();
        
        let eta = surprise * SURPRISE_ALPHA;
        
        for i in 0..MEM_DIM {
            for j in 0..MEM_DIM {
                self.matrix[[i, j]] = (1.0 - MEM_DECAY) * self.matrix[[i, j]] + eta * (k_np[i] * v_np[j]);
            }
        }
        Ok(())
    }
}

struct MultiHeadAttention {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    n_heads: usize,
    d_head: usize,
}

impl MultiHeadAttention {
    fn new(vb: VarBuilder, n_heads: usize, d_model: usize) -> Result<Self> {
        let d_head = d_model / n_heads;
        let q_proj = candle_nn::linear(d_model, d_model, vb.pp("q_proj"))?;
        let k_proj = candle_nn::linear(d_model, d_model, vb.pp("k_proj"))?;
        let v_proj = candle_nn::linear(d_model, d_model, vb.pp("v_proj"))?;
        let o_proj = candle_nn::linear(d_model, d_model, vb.pp("o_proj"))?;
        Ok(Self { q_proj, k_proj, v_proj, o_proj, n_heads, d_head })
    }

    fn forward(&self, xs: &Tensor) -> Result<(Tensor, Tensor)> {
        let (b, n, d) = xs.dims3()?;
        let q = self.q_proj.forward(xs)?;
        let k = self.k_proj.forward(xs)?;
        let v = self.v_proj.forward(xs)?;

        let q = q.reshape((b, n, self.n_heads, self.d_head))?.transpose(1, 2)?;
        let k = k.reshape((b, n, self.n_heads, self.d_head))?.transpose(1, 2)?;
        let v = v.reshape((b, n, self.n_heads, self.d_head))?.transpose(1, 2)?;

        let scores = (q.matmul(&k.transpose(2, 3)?)? / (self.d_head as f64).sqrt())?;
        let attn_weights = candle_nn::ops::softmax(&scores, 3)?;
        
        let out = attn_weights.matmul(&v)?;
        let out = out.transpose(1, 2)?.reshape((b, n, d))?;
        let out = self.o_proj.forward(&out)?;
        
        let mean_attn = attn_weights.mean(1)?;
        Ok((out, mean_attn))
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
    mha: MultiHeadAttention,
    memory: NeuralMemory,
    mem_gate: Linear,
    attn_norm: LayerNorm,
    blocks: Vec<ResBlock>,
    device: Device,
}

impl SculptableObserver {
    fn new(device: &Device) -> Result<Self> {
        let mut varmap = VarMap::new();
        
        if Path::new(MODEL_FILE).exists() {
            println!("[SYSTEM] Loading persistent weights from {}...", MODEL_FILE);
            let _ = varmap.load(MODEL_FILE);
        }

        let vb = VarBuilder::from_varmap(&varmap, DType::F32, device);
        let mha = MultiHeadAttention::new(vb.pp("mha"), 5, TOKEN_DIM)?;
        let memory = NeuralMemory::new(vb.pp("memory"))?;
        let mem_gate = candle_nn::linear(MEM_DIM, TOKEN_DIM, vb.pp("mem_gate"))?;
        let attn_norm = candle_nn::layer_norm(WIDTH, 1e-5, vb.pp("attn_norm"))?;
        
        let mut depth = 1;
        let data = varmap.data().lock().unwrap();
        for name in data.keys() {
            if name.starts_with("block_") {
                let parts: Vec<&str> = name.split('.').collect();
                if let Ok(idx) = parts[0][6..].parse::<usize>() {
                    depth = depth.max(idx + 1);
                }
            }
        }
        drop(data);
        
        let mut blocks = Vec::new();
        for i in 0..depth {
            let name = format!("block_{}", i);
            blocks.push(ResBlock::new(vb.pp(name), WIDTH)?);
        }
        
        if depth > 1 {
            println!("[SYSTEM] Restored architecture depth: L{:02}", depth);
        }

        Ok(Self { 
            varmap, mha, memory, mem_gate, attn_norm, blocks, device: device.clone() 
        })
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

    fn save(&self) -> Result<()> {
        let mut tensors = std::collections::HashMap::new();
        let data = self.varmap.data().lock().unwrap();
        for (name, var) in data.iter() {
            tensors.insert(name.clone(), var.as_tensor().clone());
        }
        drop(data);
        
        let m_tensor = Tensor::from_slice(self.memory.matrix.as_slice().unwrap(), (MEM_DIM, MEM_DIM), &self.device)?;
        tensors.insert("memory.matrix".to_string(), m_tensor);
        
        candle_core::safetensors::save(&tensors, MODEL_FILE)?;
        Ok(())
    }

    fn forward_with_memory(&mut self, xs: &Tensor, surprise: f32) -> Result<(Tensor, Tensor)> {
        let tokens = xs.reshape((1, NUM_TOKENS, TOKEN_DIM))?;
        let (attn_out, attn_map) = self.mha.forward(&tokens)?;
        
        let last_token = tokens.narrow(1, NUM_TOKENS - 1, 1)?;
        let mem_retrieval = self.memory.forward(&last_token)?; 
        let mem_signal = self.mem_gate.forward(&mem_retrieval)?; 
        
        self.memory.update(&last_token, surprise)?;
        
        let combined = (attn_out.clone() + mem_signal.reshape((1, 1, TOKEN_DIM))?.broadcast_as(attn_out.shape())?)?;
        
        let mut out = combined.reshape((1, WIDTH))?;
        out = self.attn_norm.forward(&out)?;
        for block in &self.blocks { out = block.forward(&out)?; }
        Ok((candle_nn::ops::sigmoid(&out)?, attn_map))
    }
}

struct RenderData {
    mse: f32,
    h_bits: f32,
    depth: usize,
    state: Array1<f32>,
    attn_map: Array1<f32>,
    agency_map: Array1<f32>,
    event: Option<String>,
}

struct MetabolicEngine {
    universe: Arc<Mutex<AdaptiveUniverse>>,
    observer: SculptableObserver,
    optimizer: AdamW,
    history: Vec<f32>,
    complexity_history: VecDeque<f32>,
    mse_window: VecDeque<f32>,
    device: Device,
    codec: CodecMode,
    ladder_rung: usize,
    user_prompt: Option<String>,
    injection_strategy: InjectionStrategy,
    last_surprise: f32,
}

impl MetabolicEngine {
    fn new(codec: CodecMode, prompt: Option<String>, strategy: InjectionStrategy) -> Result<Self> {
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
            complexity_history: VecDeque::with_capacity(50),
            mse_window: VecDeque::with_capacity(40),
            device,
            codec,
            ladder_rung: 1,
            user_prompt: prompt,
            injection_strategy: strategy,
            last_surprise: 0.1,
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

    fn adapt(&mut self, mse: f32, complexity: f32) -> Result<(Option<String>, usize, usize)> {
        self.history.push(mse);
        self.mse_window.push_back(mse);
        self.complexity_history.push_back(complexity);
        if self.mse_window.len() > 40 { self.mse_window.pop_front(); }
        if self.complexity_history.len() > 50 { self.complexity_history.pop_front(); }
        
        let patience = BASE_PATIENCE + self.observer.blocks.len() * 2;
        if self.history.len() < patience { return Ok((None, self.observer.blocks.len(), self.observer.blocks.len())); }
        
        let avg_mse: f32 = self.history.iter().sum::<f32>() / self.history.len() as f32;
        self.history.clear();
        let old_depth = self.observer.blocks.len();
        
        if avg_mse > GROWTH_THRESH {
            self.observer.grow()?;
            let mut uni = self.universe.lock().unwrap();
            uni.rad_amp = (uni.rad_amp * 0.72).max(0.12);
            self.optimizer = AdamW::new(self.observer.varmap.all_vars(), ParamsAdamW { lr: LEARNING_RATE, ..Default::default() })?;
            self.ladder_rung += 1;
            let _ = self.observer.save();
            return Ok((Some("NEUROGENESIS".to_string()), old_depth, self.observer.blocks.len()));
        } else if avg_mse < PRUNE_THRESH {
            let b_len = self.observer.blocks.len();
            self.observer.prune();
            if self.observer.blocks.len() < b_len {
                let mut uni = self.universe.lock().unwrap();
                uni.rad_amp = (uni.rad_amp * 1.25).min(0.95);
                self.optimizer = AdamW::new(self.observer.varmap.all_vars(), ParamsAdamW { lr: LEARNING_RATE, ..Default::default() })?;
                let _ = self.observer.save();
                return Ok((Some("PRUNING".to_string()), old_depth, self.observer.blocks.len()));
            }
        }
        
        if self.complexity_history.len() >= 50 {
            let recent_avg: f32 = self.complexity_history.iter().skip(40).sum::<f32>() / 10.0;
            let older_avg: f32 = self.complexity_history.iter().take(10).sum::<f32>() / 10.0;
            if (recent_avg - older_avg).abs() < 0.0035 {
                let mut uni = self.universe.lock().unwrap();
                uni.drift();
                return Ok((Some("META-DRIFT".to_string()), old_depth, old_depth));
            }
        }
        Ok((None, old_depth, self.observer.blocks.len()))
    }

    fn run(self, iterations: usize, timeout_secs: Option<u64>) -> Result<()> {
        let (tx_render, rx_render) = unbounded::<RenderData>();
        let (tx_feedback, rx_feedback) = unbounded::<(Array1<f32>, Array1<f32>)>();
        
        let engine = Arc::new(Mutex::new(self));
        let global_start = Instant::now();
        
        let universe_clone = Arc::clone(&engine.lock().unwrap().universe);
        thread::spawn(move || {
            loop {
                {
                    let mut uni = universe_clone.lock().unwrap();
                    if !uni.running { break; }
                    uni.step();
                    uni.radiate();
                    if let Ok((new_bias, new_attn)) = rx_feedback.try_recv() {
                        uni.bias = new_bias;
                        uni.attn_map = new_attn;
                    }
                }
                thread::sleep(Duration::from_millis(3));
            }
        });

        let engine_for_train = Arc::clone(&engine);
        thread::spawn(move || {
            for i in 0..iterations {
                let start_time = Instant::now();
                
                if let Some(t) = timeout_secs {
                    if global_start.elapsed().as_secs() >= t {
                        println!("[SYSTEM] Timeout reached ({:?}s). Shutting down...", t);
                        break;
                    }
                }

                let current_np = {
                    let eng = engine_for_train.lock().unwrap();
                    let uni = eng.universe.lock().unwrap();
                    uni.state.clone()
                };
                
                let (mse, h_bits, event, l_a, attn_map_np, agency_map_np) = {
                    let mut eng = engine_for_train.lock().unwrap();
                    let current_t = Tensor::from_slice(current_np.as_slice().unwrap(), (1, WIDTH), &eng.device).unwrap();
                    
                    let surprise = eng.last_surprise;
                    let (pred, attn_map) = eng.observer.forward_with_memory(&current_t, surprise).unwrap();
                    
                    let attn_weights = attn_map.sum(1).unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap();
                    let mut spatial_attn = Array1::zeros(WIDTH);
                    for (i, &w) in attn_weights.iter().enumerate() {
                        let start = i * TOKEN_DIM;
                        let end = (i + 1) * TOKEN_DIM;
                        spatial_attn.slice_mut(s![start..end]).fill(w);
                    }
                    let max_w = spatial_attn.fold(0.0f32, |m, &x| m.max(x)) + 1e-9;
                    spatial_attn /= max_w;

                    let pred_np = pred.flatten_all().unwrap().to_vec1::<f32>().unwrap();
                    tx_feedback.send((Array1::from_vec(pred_np.clone()), spatial_attn.clone())).unwrap();

                    thread::sleep(Duration::from_millis(5));
                    
                    let next_np = {
                        let uni = eng.universe.lock().unwrap();
                        uni.state.clone()
                    };
                    let next_t = Tensor::from_slice(next_np.as_slice().unwrap(), (1, WIDTH), &eng.device).unwrap();
                    
                    let (loss, mse) = eng.loss(&pred, &next_t).unwrap();
                    eng.optimizer.backward_step(&loss).unwrap();

                    let h_bits = eng.calculate_entropy(&current_np);
                    let complexity = h_bits * (1.0 - (mse * 5.0).min(1.0));
                    let (event, _, l_a) = eng.adapt(mse, complexity).unwrap();
                    
                    let agency_raw: Vec<f32> = pred_np.iter().zip(next_np.iter())
                        .map(|(p, n)| (p - n).abs()).collect();
                    let mut agency_map = Array1::from_vec(agency_raw);
                    let max_a = agency_map.fold(0.0f32, |m, &x| m.max(x)) + 1e-9;
                    agency_map /= max_a;
                    
                    eng.last_surprise = mse;
                    
                    if i % 100 == 0 {
                        let _ = eng.observer.save();
                    }

                    (mse, h_bits, event, l_a, spatial_attn, agency_map)
                };
                
                tx_render.send(RenderData {
                    mse,
                    h_bits,
                    depth: l_a,
                    state: current_np,
                    attn_map: attn_map_np,
                    agency_map: agency_map_np,
                    event,
                }).unwrap();

                let elapsed = start_time.elapsed();
                if elapsed < Duration::from_millis(40) {
                    thread::sleep(Duration::from_millis(40) - elapsed);
                }
            }
            
            {
                let eng = engine_for_train.lock().unwrap();
                println!("[SYSTEM] Final weight save before exit...");
                let _ = eng.observer.save();
                let mut uni = eng.universe.lock().unwrap();
                uni.running = false;
            }
        });

        loop {
            if let Ok(data) = rx_render.recv() {
                let eng = engine.lock().unwrap();
                eng.render(data.mse, data.h_bits, data.depth, &data.state, &data.attn_map, &data.agency_map, data.event);
            } else {
                break;
            }
        }

        Ok(())
    }

    fn calculate_entropy(&self, state: &Array1<f32>) -> f32 {
        let n_bins = 10;
        let mut counts = vec![0usize; n_bins];
        for &x in state {
            let bin = ((x * n_bins as f32) as usize).min(n_bins - 1);
            counts[bin] += 1;
        }
        let total = state.len() as f32;
        let mut h = 0.0;
        for c in counts {
            if c > 0 {
                let p = c as f32 / total;
                h -= p * p.log2();
            }
        }
        h
    }

    fn render(&self, mse: f32, h: f32, depth: usize, state: &Array1<f32>, attn: &Array1<f32>, agency: &Array1<f32>, event: Option<String>) {
        let pooled_state = self.pool(state);
        let pooled_attn = self.pool(attn);
        let pooled_agency = self.pool(agency);
        
        match self.codec {
            CodecMode::Creativity => {
                let state_str = self.qencode(&pooled_state, &VAL_SYMS);
                let attn_str = self.qencode(&pooled_attn, &ATTN_SYMS);
                let agency_str = self.qencode(&pooled_agency, &AGENCY_SYMS);
                let complexity = h * (1.0 - (mse * 8.0).min(1.0));
                let tag = if let Some(ref e) = event { format!("!{}!", e) } else { ".".to_string() };
                
                println!("S: {}  C:{:.2} {}", state_str, complexity, tag);
                println!("A: {}  L:{:02}  R:{:02}", attn_str, depth, self.ladder_rung);
                println!("G: {}", agency_str);
                
                if event.is_some() {
                    self.print_prompt_prefix(complexity, depth, &state_str, &attn_str);
                }
            },
            CodecMode::Control => {
                let tag = if let Some(ref e) = event { format!("|{}|", e) } else { "".to_string() };
                println!("{}[M:{:.4} H:{:.2} L:{:02}]{}", self.qencode(&pooled_state, &VAL_SYMS), mse, h, depth, tag);
            },
            _ => {
                println!("{}", self.qencode(&pooled_state, &VAL_SYMS));
            }
        }
    }

    fn print_prompt_prefix(&self, complexity: f32, depth: usize, stimulus: &str, attention: &str) {
        let prompt = self.user_prompt.as_deref().unwrap_or("IDENTIFY_TITAN_NOVELTY");
        let rung = self.ladder_rung;
        
        println!("\n[TITANS_MEM_TAPE: RUNG {}]", rung);
        println!("--------------------------------------------------");
        println!("1. Short-term Attention aligns with <ATTENTION>.");
        println!("2. Long-term Neural Memory is encoded in <STIMULUS>.");
        println!("3. Creative Variance: {:.2} | Depth: L{:02}", complexity, depth);
        println!("--------------------------------------------------");
        
        match self.injection_strategy {
            InjectionStrategy::Start => {
                println!("<TITAN_LADDER rung=\"{}\" complexity=\"{:.2}\">", rung, complexity);
                println!("<SEED>{}</SEED>", prompt);
                println!("<STIMULUS>{}</STIMULUS>", stimulus);
                println!("<ATTN>{}</ATTN>", attention);
                println!("</TITAN_LADDER>\n");
            },
            InjectionStrategy::Scatter => {
                let words: Vec<&str> = prompt.split_whitespace().collect();
                println!("<TITAN_LADDER rung=\"{}\" complexity=\"{:.2}\">", rung, complexity);
                print!("<SCATTERED_SEED>");
                let stimulus_chars: Vec<char> = stimulus.chars().collect();
                let chunk_size = stimulus_chars.len() / (words.len() + 1);
                for (i, word) in words.iter().enumerate() {
                    let start = i * chunk_size;
                    let end = ((i + 1) * chunk_size).min(stimulus_chars.len());
                    let chunk: String = stimulus_chars[start..end].iter().collect();
                    print!("{}{}", chunk, word);
                }
                let final_start = (words.len() * chunk_size).min(stimulus_chars.len());
                let final_chunk: String = stimulus_chars[final_start..].iter().collect();
                println!("{}</SCATTERED_SEED>", final_chunk);
                println!("<ATTN>{}</ATTN>", attention);
                println!("</TITAN_LADDER>\n");
            },
            _ => {
                println!("<TITAN_LADDER rung=\"{}\">", rung);
                println!("<STIMULUS>{}</STIMULUS>", stimulus);
                println!("<SEED>{}</SEED>", prompt);
                println!("</TITAN_LADDER>\n");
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
    let mut mode = CodecMode::Standard;
    let mut prompt = None;
    let mut strategy = InjectionStrategy::Start;
    let mut timeout = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "braille" => mode = CodecMode::Braille,
            "hex"     => mode = CodecMode::Hex,
            "control" => mode = CodecMode::Control,
            "creative" => mode = CodecMode::Creativity,
            "--prompt" if i + 1 < args.len() => {
                prompt = Some(args[i+1].clone());
                i += 1;
            },
            "--strategy" if i + 1 < args.len() => {
                strategy = match args[i+1].as_str() {
                    "start" => InjectionStrategy::Start,
                    "scatter" => InjectionStrategy::Scatter,
                    _ => InjectionStrategy::Start,
                };
                i += 1;
            },
            "--timeout" if i + 1 < args.len() => {
                if let Ok(t) = args[i+1].parse::<u64>() {
                    timeout = Some(t);
                }
                i += 1;
            },
            _ => {}
        }
        i += 1;
    }

    let engine = MetabolicEngine::new(mode, prompt, strategy).map_err(|e| anyhow::anyhow!(e))?;
    engine.run(100000, timeout).map_err(|e| anyhow::anyhow!(e))?;
    Ok(())
}
