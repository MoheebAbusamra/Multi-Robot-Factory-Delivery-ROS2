//! The arena simulator of navigation_env.ArenaEpisodes: a port of
//! factory_navigation_c/src/environment.c with the same step order and floating-point operations.

use std::f64::consts::PI;
use std::os::raw::c_int;
use std::slice;

use crate::network::{Random, INPUTS};

pub const BEAMS: usize = 24;
pub const RAYS_PER_BEAM: usize = 3;
pub const MAX_SEGMENTS: usize = 72;
pub const MAX_CIRCLES: usize = 8;
pub const MAX_MOVERS: usize = 2;
pub const PAIRS: usize = 64;
pub const LIDAR_MIN: f64 = 0.12;
pub const LIDAR_MAX: f64 = 12.0;
pub const BEAM_SCALE: f64 = 4.0;
pub const MAX_GOAL_DISTANCE: f64 = 20.0;
pub const V_MAX: f64 = 0.5;
pub const V_REVERSE: f64 = 0.125;
pub const W_MAX: f64 = 1.8;
pub const FLEET_SPEED: f64 = 0.25;
pub const FLEET_TURN: f64 = 1.5;
pub const SLOW_RADIUS: f64 = 0.5;
pub const GOAL_TOLERANCE: f64 = 0.10;
pub const DT: f64 = 0.1;
pub const MAX_STEPS: c_int = 600;
pub const LASER_X: f64 = 0.10;
pub const ROBOT_RADIUS: f64 = 0.25;

/// The course's Lab 7 discrete actions as normalised (forward, turn) pairs.
pub const DQN_ACTIONS: [[f64; 2]; 6] = [[0.6, 0.0], [0.3, 0.5], [0.3, -0.5], [0.0, 0.7], [0.0, -0.7], [-0.4, 0.0]];

/// Packed arenas (navigation_arenas.packed); the arrays are owned by the caller.
#[repr(C)]
pub struct NavArenas {
    pub count: c_int,
    segments: *const f64,
    kinds: *const i32,
    segment_count: *const i32,
    circles: *const f64,
    circle_count: *const i32,
    movers: *const f64,
    mover_count: *const i32,
    pairs: *const f64,
}

// The caller guarantees (see factory_navigation.h) that every pointer covers `count` arenas.
impl NavArenas {
    fn segments(&self, arena: usize) -> &[f64] {
        unsafe { slice::from_raw_parts(self.segments.add(arena * MAX_SEGMENTS * 4), MAX_SEGMENTS * 4) }
    }
    fn kinds(&self, arena: usize) -> &[i32] {
        unsafe { slice::from_raw_parts(self.kinds.add(arena * MAX_SEGMENTS), MAX_SEGMENTS) }
    }
    fn segment_count(&self, arena: usize) -> usize {
        unsafe { *self.segment_count.add(arena) as usize }
    }
    fn circles(&self, arena: usize) -> &[f64] {
        unsafe { slice::from_raw_parts(self.circles.add(arena * MAX_CIRCLES * 3), MAX_CIRCLES * 3) }
    }
    fn circle_count(&self, arena: usize) -> usize {
        unsafe { *self.circle_count.add(arena) as usize }
    }
    fn movers(&self, arena: usize) -> &[f64] {
        unsafe { slice::from_raw_parts(self.movers.add(arena * MAX_MOVERS * 6), MAX_MOVERS * 6) }
    }
    fn mover_count(&self, arena: usize) -> usize {
        unsafe { *self.mover_count.add(arena) as usize }
    }
    fn pair(&self, arena: usize, pair: usize) -> &[f64] {
        unsafe { slice::from_raw_parts(self.pairs.add((arena * PAIRS + pair) * 4), 4) }
    }
}

/// One episode: robot pose and measured velocity, goal, walker phases, steps taken.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Episode {
    pub arena: c_int,
    pub steps: c_int,
    pub x: f64,
    pub y: f64,
    pub theta: f64,
    pub v: f64,
    pub w: f64,
    pub gx: f64,
    pub gy: f64,
    pub phase: [f64; MAX_MOVERS],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Outcome {
    pub reached: c_int,
    pub collision: c_int,
    pub zone: c_int,
    pub terminated: c_int,
    pub truncated: c_int,
}

pub fn clip(value: f64, low: f64, high: f64) -> f64 {
    if value < low {
        low
    } else if value > high {
        high
    } else {
        value
    }
}

pub fn wrap(angle: f64) -> f64 {
    angle.sin().atan2(angle.cos())
}

/// Normalised (forward, turn) -> (v, w): course scale_action, then the fleet limits.
pub fn scale_action(forward: f64, turn: f64, distance: f64, speed: f64, max_turn: f64) -> (f64, f64) {
    let a0 = clip(forward, -1.0, 1.0);
    let a1 = clip(turn, -1.0, 1.0);
    let velocity = if a0 >= 0.0 { a0 * V_MAX } else { a0 * V_REVERSE };
    let rate = a1 * W_MAX;
    let cap = speed * clip(distance / SLOW_RADIUS, 0.25, 1.0);
    let reverse = if V_REVERSE < cap { V_REVERSE } else { cap };
    (clip(velocity, -reverse, cap), clip(rate, -max_turn, max_turn))
}

/// Static circles followed by the walkers at their current positions; returns how many.
fn world_circles(a: &NavArenas, e: &Episode, circles: &mut [[f64; 3]; MAX_CIRCLES + MAX_MOVERS]) -> usize {
    let arena = e.arena as usize;
    let c = a.circles(arena);
    let m = a.movers(arena);
    let mut n = 0;
    for k in 0..a.circle_count(arena) {
        circles[n] = [c[3 * k], c[3 * k + 1], c[3 * k + 2]];
        n += 1;
    }
    for k in 0..a.mover_count(arena) {
        let mk = &m[6 * k..6 * k + 6];
        let phase = e.phase[k];
        let tri = if phase < 1.0 { phase } else { 2.0 - phase };
        circles[n] = [mk[0] + (mk[2] - mk[0]) * tri, mk[1] + (mk[3] - mk[1]) * tri, mk[4]];
        n += 1;
    }
    n
}

pub fn beams(a: &NavArenas, e: &Episode) -> [f64; BEAMS] {
    let arena = e.arena as usize;
    let segs = a.segments(arena);
    let segment_count = a.segment_count(arena);
    let mut circles = [[0.0; 3]; MAX_CIRCLES + MAX_MOVERS];
    let circle_count = world_circles(a, e, &mut circles);
    let ox = e.x + LASER_X * e.theta.cos();
    let oy = e.y + LASER_X * e.theta.sin();
    let mut out = [0.0; BEAMS];
    for i in 0..BEAMS {
        let mut beam = f64::INFINITY;
        for k in 0..RAYS_PER_BEAM {
            let offset = -PI + (i as f64 + (k as f64 + 0.5) / RAYS_PER_BEAM as f64) * (2.0 * PI / BEAMS as f64);
            let angle = e.theta + offset;
            let dx = angle.cos();
            let dy = angle.sin();
            let mut best = f64::INFINITY;
            for s in 0..segment_count {
                let sg = &segs[4 * s..4 * s + 4];
                let (x1, y1) = (sg[0], sg[1]);
                let (ex, ey) = (sg[2] - x1, sg[3] - y1);
                let (qx, qy) = (x1 - ox, y1 - oy);
                let denom = dx * ey - dy * ex;
                if !(denom.abs() > 1e-12) {
                    continue;
                }
                let t = (qx * ey - qy * ex) / denom;
                let u = (qx * dy - qy * dx) / denom;
                if t > 0.0 && u >= 0.0 && u <= 1.0 && t < best {
                    best = t;
                }
            }
            for c in circles.iter().take(circle_count) {
                let fx = c[0] - ox;
                let fy = c[1] - oy;
                let r = c[2];
                let along = fx * dx + fy * dy;
                let gap = r * r - (fx * fx + fy * fy - along * along);
                let t = along - (if gap > 0.0 { gap } else { 0.0 }).sqrt();
                if gap >= 0.0 && t > 0.0 && t < best {
                    best = t;
                }
            }
            if best < beam {
                beam = best;
            }
        }
        out[i] = clip(if beam.is_finite() { beam } else { LIDAR_MAX }, LIDAR_MIN, LIDAR_MAX);
    }
    out
}

pub fn observation_from_beams(e: &Episode, beams: &[f64; BEAMS], obs: &mut [f32]) {
    for i in 0..BEAMS {
        obs[i] = ((clip(beams[i], LIDAR_MIN, BEAM_SCALE) - LIDAR_MIN) / (BEAM_SCALE - LIDAR_MIN)) as f32;
    }
    let dx = e.gx - e.x;
    let dy = e.gy - e.y;
    let distance = dx.hypot(dy);
    let bearing = wrap(dy.atan2(dx) - e.theta);
    obs[BEAMS] = ((if distance < MAX_GOAL_DISTANCE { distance } else { MAX_GOAL_DISTANCE }) / MAX_GOAL_DISTANCE) as f32;
    obs[BEAMS + 1] = bearing.sin() as f32;
    obs[BEAMS + 2] = bearing.cos() as f32;
    obs[BEAMS + 3] = (e.v / V_MAX) as f32;
    obs[BEAMS + 4] = (e.w / W_MAX) as f32;
}

pub fn observation(a: &NavArenas, e: &Episode, obs: &mut [f32]) {
    let b = beams(a, e);
    observation_from_beams(e, &b, &mut obs[..INPUTS]);
}

pub fn place(a: &NavArenas, e: &mut Episode, arena: usize, pair: usize, heading: f64, phases: &[f64]) {
    let p = a.pair(arena, pair);
    e.arena = arena as c_int;
    e.x = p[0];
    e.y = p[1];
    e.theta = heading;
    e.gx = p[2];
    e.gy = p[3];
    e.v = 0.0;
    e.w = 0.0;
    for k in 0..MAX_MOVERS {
        e.phase[k] = phases[k];
    }
    e.steps = 0;
}

pub fn reset(a: &NavArenas, e: &mut Episode, random: &mut Random) {
    let arena = (random.uniform() * a.count as f64) as usize;
    let pair = (random.uniform() * PAIRS as f64) as usize;
    let heading = -PI + 2.0 * PI * random.uniform();
    let mut phases = [0.0; MAX_MOVERS];
    for phase in phases.iter_mut() {
        *phase = 2.0 * random.uniform();
    }
    place(a, e, arena, pair, heading, &phases);
}

/// One 0.1 s step with a normalised action: (reward, outcome).
pub fn step(a: &NavArenas, e: &mut Episode, forward: f64, turn: f64) -> (f64, Outcome) {
    let d0 = (e.gx - e.x).hypot(e.gy - e.y);
    let (v, w) = scale_action(forward, turn, d0, FLEET_SPEED, FLEET_TURN);
    let th = e.theta;
    e.x = e.x + v * th.cos() * DT;
    e.y = e.y + v * th.sin() * DT;
    e.theta = (th + w * DT).sin().atan2((th + w * DT).cos());
    e.v = v;
    e.w = w;
    let arena = e.arena as usize;
    let m = a.movers(arena);
    for k in 0..MAX_MOVERS {
        let mk = &m[6 * k..6 * k + 6];
        let length = (mk[2] - mk[0]).hypot(mk[3] - mk[1]);
        let phase = e.phase[k] + mk[5] * DT / (if length > 0.0 { length } else { 1.0 });
        e.phase[k] = if phase >= 2.0 { phase - 2.0 } else { phase };
    }
    e.steps += 1;

    let segs = a.segments(arena);
    let kinds = a.kinds(arena);
    let mut wall = f64::INFINITY;
    let mut zone = f64::INFINITY;
    for s in 0..a.segment_count(arena) {
        let sg = &segs[4 * s..4 * s + 4];
        let (x1, y1) = (sg[0], sg[1]);
        let (ex, ey) = (sg[2] - x1, sg[3] - y1);
        let length = ex * ex + ey * ey;
        let t = clip(((e.x - x1) * ex + (e.y - y1) * ey) / (if length > 0.0 { length } else { 1.0 }), 0.0, 1.0);
        let d = (e.x - (x1 + t * ex)).hypot(e.y - (y1 + t * ey));
        if d < wall {
            wall = d;
        }
        if kinds[s] == 1 && d < zone {
            zone = d;
        }
    }
    let mut circles = [[0.0; 3]; MAX_CIRCLES + MAX_MOVERS];
    let circle_count = world_circles(a, e, &mut circles);
    let mut closest = f64::INFINITY;
    for c in circles.iter().take(circle_count) {
        let gap = (e.x - c[0]).hypot(e.y - c[1]) - c[2];
        if gap < closest {
            closest = gap;
        }
    }
    let collision = wall < ROBOT_RADIUS || closest < ROBOT_RADIUS;
    let d1 = (e.gx - e.x).hypot(e.gy - e.y);
    let reached = d1 <= GOAL_TOLERANCE && !collision;
    let b = beams(a, e);
    let mut nearest = f64::INFINITY;
    for &beam in b.iter() {
        if beam < nearest {
            nearest = beam;
        }
    }
    let mut reward = 3.0 * (d0 - d1) - 0.01 - 0.15 * (0.5 - nearest).max(0.0) - 0.005 * w.abs();
    reward = reward + 60.0 * reached as i32 as f64 - 60.0 * collision as i32 as f64;
    let terminated = reached || collision;
    let outcome = Outcome {
        reached: reached as c_int,
        collision: collision as c_int,
        zone: (collision && zone < ROBOT_RADIUS) as c_int,
        terminated: terminated as c_int,
        truncated: (!terminated && e.steps >= MAX_STEPS) as c_int,
    };
    (reward, outcome)
}
