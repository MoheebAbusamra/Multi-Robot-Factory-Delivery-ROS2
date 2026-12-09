//! Random numbers, the 29-64-64-n networks (evaluation, backpropagation, initialisation) and Adam.
//! A port of factory_navigation_c/src/network.c with the same operation order.

use std::f64::consts::PI;

pub const INPUTS: usize = 29;
pub const HIDDEN: usize = 64;
pub const RELU: i32 = 0;
pub const TANH: i32 = 1;
const H: usize = HIDDEN;

/// xorshift128+ seeded with splitmix64, as in the C library.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Random {
    pub s: [u64; 2],
}

fn splitmix(x: &mut u64) -> u64 {
    *x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

impl Random {
    pub fn seeded(mut seed: u64) -> Random {
        let a = splitmix(&mut seed);
        let b = splitmix(&mut seed);
        Random { s: [a, b] }
    }

    fn next_bits(&mut self) -> u64 {
        let mut a = self.s[0];
        let b = self.s[1];
        self.s[0] = b;
        a ^= a << 23;
        self.s[1] = a ^ b ^ (a >> 17) ^ (b >> 26);
        self.s[1].wrapping_add(b)
    }

    /// Uniform in [0, 1).
    pub fn uniform(&mut self) -> f64 {
        (self.next_bits() >> 11) as f64 * (1.0 / 9_007_199_254_740_992.0)
    }

    pub fn normal(&mut self) -> f64 {
        let u = self.uniform();
        let v = self.uniform();
        (-2.0 * (1.0 - u).ln()).sqrt() * (2.0 * PI * v).cos()
    }
}

pub fn parameter_count(outputs: usize) -> usize {
    INPUTS * H + H + H * H + H + H * outputs + outputs
}

/// Start offsets of w1, b1, w2, b2, w3, b3 and the end, in a packed parameter buffer.
pub fn offsets(outputs: usize) -> [usize; 7] {
    let b1 = INPUTS * H;
    let w2 = b1 + H;
    let b2 = w2 + H * H;
    let w3 = b2 + H;
    let b3 = w3 + H * outputs;
    [0, b1, w2, b2, w3, b3, b3 + outputs]
}

/// A read-only view of a 29-64-64-n network.
#[derive(Clone, Copy)]
pub struct Net<'a> {
    pub outputs: usize,
    pub activation: i32,
    pub w1: &'a [f32],
    pub b1: &'a [f32],
    pub w2: &'a [f32],
    pub b2: &'a [f32],
    pub w3: &'a [f32],
    pub b3: &'a [f32],
}

impl<'a> Net<'a> {
    pub fn packed(p: &'a [f32], outputs: usize, activation: i32) -> Net<'a> {
        let o = offsets(outputs);
        Net {
            outputs,
            activation,
            w1: &p[o[0]..o[1]],
            b1: &p[o[1]..o[2]],
            w2: &p[o[2]..o[3]],
            b2: &p[o[3]..o[4]],
            w3: &p[o[4]..o[5]],
            b3: &p[o[5]..o[6]],
        }
    }
}

pub struct Cache {
    pub h1: [f32; H],
    pub h2: [f32; H],
}

impl Cache {
    pub fn new() -> Cache {
        Cache { h1: [0.0; H], h2: [0.0; H] }
    }
}

fn activate(activation: i32, x: f32) -> f32 {
    if activation == TANH {
        x.tanh()
    } else if x > 0.0 {
        x
    } else {
        0.0
    }
}

fn slope(activation: i32, y: f32) -> f32 {
    if activation == TANH {
        1.0 - y * y
    } else if y > 0.0 {
        1.0
    } else {
        0.0
    }
}

pub fn forward_one(net: &Net, x: &[f32], out: &mut [f32], cache: Option<&mut Cache>) {
    let mut h1 = [0f32; H];
    let mut h2 = [0f32; H];
    for j in 0..H {
        let mut s = net.b1[j];
        for i in 0..INPUTS {
            s += x[i] * net.w1[i * H + j];
        }
        h1[j] = activate(net.activation, s);
    }
    for j in 0..H {
        let mut s = net.b2[j];
        for i in 0..H {
            s += h1[i] * net.w2[i * H + j];
        }
        h2[j] = activate(net.activation, s);
    }
    for k in 0..net.outputs {
        let mut s = net.b3[k];
        for i in 0..H {
            s += h2[i] * net.w3[i * net.outputs + k];
        }
        out[k] = s;
    }
    if let Some(c) = cache {
        c.h1 = h1;
        c.h2 = h2;
    }
}

/// Accumulate the gradient of a loss with derivative d_out (w.r.t. the outputs) into grad.
pub fn backward_one(net: &Net, x: &[f32], cache: &Cache, d_out: &[f32], grad: &mut [f32]) {
    let o = offsets(net.outputs);
    let n = net.outputs;
    let mut d2 = [0f32; H];
    let mut d1 = [0f32; H];
    for i in 0..H {
        let mut s = 0f32;
        for k in 0..n {
            s += d_out[k] * net.w3[i * n + k];
            grad[o[4] + i * n + k] += cache.h2[i] * d_out[k];
        }
        d2[i] = s * slope(net.activation, cache.h2[i]);
    }
    for k in 0..n {
        grad[o[5] + k] += d_out[k];
    }
    for i in 0..H {
        let mut s = 0f32;
        for j in 0..H {
            s += d2[j] * net.w2[i * H + j];
            grad[o[2] + i * H + j] += cache.h1[i] * d2[j];
        }
        d1[i] = s * slope(net.activation, cache.h1[i]);
    }
    for j in 0..H {
        grad[o[3] + j] += d2[j];
    }
    for i in 0..INPUTS {
        for j in 0..H {
            grad[o[0] + i * H + j] += x[i] * d1[j];
        }
    }
    for j in 0..H {
        grad[o[1] + j] += d1[j];
    }
}

/// PyTorch's nn.Linear default: weights and biases uniform in +-1/sqrt(fan_in).
fn uniform_layer(w: &mut [f32], b: &mut [f32], inputs: usize, random: &mut Random) {
    let bound = 1.0 / (inputs as f64).sqrt();
    for value in w.iter_mut() {
        *value = ((2.0 * random.uniform() - 1.0) * bound) as f32;
    }
    for value in b.iter_mut() {
        *value = ((2.0 * random.uniform() - 1.0) * bound) as f32;
    }
}

pub fn init_uniform(p: &mut [f32], outputs: usize, random: &mut Random) {
    let o = offsets(outputs);
    let (w1, rest) = p.split_at_mut(o[1]);
    let (b1, rest) = rest.split_at_mut(o[2] - o[1]);
    let (w2, rest) = rest.split_at_mut(o[3] - o[2]);
    let (b2, rest) = rest.split_at_mut(o[4] - o[3]);
    let (w3, b3) = rest.split_at_mut(o[5] - o[4]);
    uniform_layer(w1, b1, INPUTS, random);
    uniform_layer(w2, b2, H, random);
    uniform_layer(w3, &mut b3[..outputs], H, random);
}

/// torch.nn.init.orthogonal_ on an (out, in) weight, stored transposed as w[in][out]; zero bias.
fn orthogonal_layer(w: &mut [f32], b: &mut [f32], inputs: usize, outputs: usize, gain: f64,
                    random: &mut Random) {
    let length = if outputs > inputs { outputs } else { inputs };
    let vectors = if outputs > inputs { inputs } else { outputs };
    let mut v: Vec<f64> = (0..length * vectors).map(|_| random.normal()).collect();
    for a in 0..vectors {
        for c in 0..a {
            let mut dot = 0.0;
            for k in 0..length {
                dot += v[a * length + k] * v[c * length + k];
            }
            for k in 0..length {
                v[a * length + k] -= dot * v[c * length + k];
            }
        }
        let mut norm = 0.0;
        for k in 0..length {
            norm += v[a * length + k] * v[a * length + k];
        }
        norm = norm.sqrt();
        for k in 0..length {
            v[a * length + k] /= norm;
        }
    }
    for o in 0..outputs {
        for i in 0..inputs {
            let value = if outputs >= inputs { v[i * length + o] } else { v[o * length + i] };
            w[i * outputs + o] = (gain * value) as f32;
        }
    }
    for value in b.iter_mut() {
        *value = 0.0;
    }
}

pub fn init_orthogonal(p: &mut [f32], outputs: usize, random: &mut Random, hidden_gain: f64,
                       output_gain: f64) {
    let o = offsets(outputs);
    let (w1, rest) = p.split_at_mut(o[1]);
    let (b1, rest) = rest.split_at_mut(o[2] - o[1]);
    let (w2, rest) = rest.split_at_mut(o[3] - o[2]);
    let (b2, rest) = rest.split_at_mut(o[4] - o[3]);
    let (w3, b3) = rest.split_at_mut(o[5] - o[4]);
    orthogonal_layer(w1, b1, INPUTS, H, hidden_gain, random);
    orthogonal_layer(w2, b2, H, H, hidden_gain, random);
    orthogonal_layer(w3, &mut b3[..outputs], H, outputs, output_gain, random);
}

/// torch.optim.Adam with betas (0.9, 0.999).
pub struct Adam {
    m: Vec<f32>,
    v: Vec<f32>,
    steps: i32,
}

impl Adam {
    pub fn new(count: usize) -> Adam {
        Adam { m: vec![0.0; count], v: vec![0.0; count], steps: 0 }
    }

    pub fn step(&mut self, p: &mut [f32], grad: &[f32], rate: f64, eps: f64) {
        self.steps += 1;
        let correction1 = 1.0 - 0.9f64.powf(self.steps as f64);
        let correction2 = 1.0 - 0.999f64.powf(self.steps as f64);
        let step = rate / correction1;
        let root2 = correction2.sqrt();
        for i in 0..p.len() {
            self.m[i] = 0.9f32 * self.m[i] + 0.1f32 * grad[i];
            self.v[i] = 0.999f32 * self.v[i] + 0.001f32 * grad[i] * grad[i];
            p[i] -= (step * self.m[i] as f64 / ((self.v[i] as f64).sqrt() / root2 + eps)) as f32;
        }
    }
}

pub fn square_norm(grad: &[f32]) -> f64 {
    grad.iter().map(|&g| g as f64 * g as f64).sum()
}

pub fn scale(grad: &mut [f32], factor: f64) {
    for g in grad.iter_mut() {
        *g = (*g as f64 * factor) as f32;
    }
}
