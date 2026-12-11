//! Global-best particle swarm over the normalised (forward, turn) box, run every control cycle. A
//! port of factory_navigation_c/src/pso.c: same cost, coefficients, gap target and random-number use.

use std::f64::consts::PI;

use crate::environment::{
    clip, scale_action, BEAMS, BEAM_SCALE, DQN_ACTIONS, DT, FLEET_SPEED, FLEET_TURN, LASER_X, LIDAR_MIN,
    MAX_GOAL_DISTANCE, ROBOT_RADIUS,
};
use crate::network::Random;

const PARTICLES: usize = 16;
const ITERATIONS: usize = 6;
const INERTIA: f64 = 0.52;
const COGNITIVE: f64 = 1.35;
const SOCIAL: f64 = 1.35;
const CLAMP: f64 = 0.5;
const HORIZON: usize = 10;
const REACH: f64 = 4.0;
const GAP_REACH: f64 = 2.0;
const LOOK: f64 = 2.0;

fn centre(i: usize) -> f64 {
    -PI + (i as f64 + 0.5) * (2.0 * PI / BEAMS as f64)
}

pub struct Problem {
    beams: [f64; BEAMS],
    distance: f64,
    gx: f64,
    gy: f64,
    px: [f64; BEAMS],
    py: [f64; BEAMS],
    points: usize,
}

impl Problem {
    pub fn new(obs: &[f32]) -> Problem {
        let mut p = Problem { beams: [0.0; BEAMS], distance: 0.0, gx: 0.0, gy: 0.0, px: [0.0; BEAMS], py: [0.0; BEAMS], points: 0 };
        for i in 0..BEAMS {
            p.beams[i] = obs[i] as f64 * (BEAM_SCALE - LIDAR_MIN) + LIDAR_MIN;
        }
        p.distance = obs[BEAMS] as f64 * MAX_GOAL_DISTANCE;
        p.target((obs[BEAMS + 1] as f64).atan2(obs[BEAMS + 2] as f64));
        for i in 0..BEAMS {
            if p.beams[i] < REACH {
                p.px[p.points] = LASER_X + p.beams[i] * centre(i).cos();
                p.py[p.points] = p.beams[i] * centre(i).sin();
                p.points += 1;
            }
        }
        p
    }

    /// The goal when the way to it is open, otherwise the open gap nearest the goal's bearing.
    fn target(&mut self, bearing: f64) {
        let b = self.beams;
        let sector = 2.0 * PI / BEAMS as f64;
        let k = (((bearing + PI) / sector).floor() as i64).rem_euclid(BEAMS as i64) as usize;
        let near = if self.distance < 1.0 { self.distance } else { 1.0 };
        if b[k] >= self.distance && b[(k + 1) % BEAMS] >= near && b[(k + BEAMS - 1) % BEAMS] >= near {
            self.gx = self.distance * bearing.cos();
            self.gy = self.distance * bearing.sin();
            return;
        }
        let reach = if self.distance < GAP_REACH { self.distance } else { GAP_REACH };
        let mut open = [false; BEAMS];
        for i in 0..BEAMS {
            open[i] = b[i] > reach;
        }
        let mut best: Option<usize> = None;
        let mut widest = 0;
        let mut best_error = f64::INFINITY;
        for i in 0..BEAMS {
            if b[i] > b[widest] {
                widest = i;
            }
            if !(open[i] && open[(i + BEAMS - 1) % BEAMS] && open[(i + 1) % BEAMS]) {
                continue;
            }
            let error = (centre(i) - bearing).sin().atan2((centre(i) - bearing).cos()).abs();
            if error < best_error {
                best_error = error;
                best = Some(i);
            }
        }
        let best = best.unwrap_or(widest);
        let r = if b[best] < LOOK { b[best] } else { LOOK };
        self.gx = LASER_X + r * centre(best).cos();
        self.gy = r * centre(best).sin();
    }
}

/// Roll the action out for one second against the beam end points and score it (lower is better).
pub fn cost(p: &Problem, forward: f64, turn: f64) -> f64 {
    let (v, w) = scale_action(forward, turn, p.distance, FLEET_SPEED, FLEET_TURN);
    let (mut x, mut y, mut th) = (0.0f64, 0.0f64, 0.0f64);
    let mut clearance = f64::INFINITY;
    for _ in 0..HORIZON {
        x = x + v * th.cos() * DT;
        y = y + v * th.sin() * DT;
        th = th + w * DT;
        if p.points > 0 {
            let mut gap = f64::INFINITY;
            for j in 0..p.points {
                let d = (x - p.px[j]).hypot(y - p.py[j]);
                if d < gap {
                    gap = d;
                }
            }
            gap -= ROBOT_RADIUS;
            if gap < clearance {
                clearance = gap;
            }
        }
    }
    let remaining = (p.gx - x).hypot(p.gy - y);
    let angle = (p.gy - y).atan2(p.gx - x) - th;
    let facing = angle.sin().atan2(angle.cos()).abs();
    let a0 = clip(forward, -1.0, 1.0);
    remaining + 0.4 * facing * (if p.distance < 1.0 { p.distance } else { 1.0 })
        + 40.0 * ((clearance < 0.03) as i32 as f64)
        + 2.5 * (0.30 - clearance).max(0.0)
        + 0.3 * (-a0).max(0.0)
}

/// The best normalised action for one observation.
pub fn search(random: &mut Random, obs: &[f32]) -> [f64; 2] {
    let p = Problem::new(obs);
    let mut position = [[0.0f64; 2]; PARTICLES];
    let mut velocity = [[0.0f64; 2]; PARTICLES];
    let mut best = [[0.0f64; 2]; PARTICLES];
    let mut best_cost = [f64::INFINITY; PARTICLES];
    for i in 0..PARTICLES {
        for d in 0..2 {
            position[i][d] = if i < DQN_ACTIONS.len() { DQN_ACTIONS[i][d] } else { -1.0 + 2.0 * random.uniform() };
            velocity[i][d] = -CLAMP + 2.0 * CLAMP * random.uniform();
        }
    }
    for _ in 0..ITERATIONS {
        for i in 0..PARTICLES {
            let value = cost(&p, position[i][0], position[i][1]);
            if value < best_cost[i] {
                best_cost[i] = value;
                best[i] = position[i];
            }
        }
        let mut social = 0;
        for i in 1..PARTICLES {
            if best_cost[i] < best_cost[social] {
                social = i;
            }
        }
        for i in 0..PARTICLES {
            for d in 0..2 {
                let r1 = random.uniform();
                let r2 = random.uniform(); // fixed draw order
                let update = INERTIA * velocity[i][d] + COGNITIVE * r1 * (best[i][d] - position[i][d])
                    + SOCIAL * r2 * (best[social][d] - position[i][d]);
                velocity[i][d] = clip(update, -CLAMP, CLAMP);
                position[i][d] = clip(position[i][d] + velocity[i][d], -1.0, 1.0);
            }
        }
    }
    // Candidates: every personal best, then the DQN actions; the first with the lowest cost wins.
    let mut chosen = best[0];
    let mut chosen_cost = f64::INFINITY;
    for i in 0..PARTICLES + DQN_ACTIONS.len() {
        let c = if i < PARTICLES { best[i] } else { DQN_ACTIONS[i - PARTICLES] };
        let value = cost(&p, c[0], c[1]);
        if value < chosen_cost {
            chosen_cost = value;
            chosen = c;
        }
    }
    chosen
}
