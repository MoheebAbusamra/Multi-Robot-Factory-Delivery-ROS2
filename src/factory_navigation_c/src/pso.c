/* Global-best particle swarm over the normalised (forward, turn) box, run every control cycle.
 * Same cost, swarm size, coefficients, velocity clamp and boundary handling as the Python mode
 * (navigation_policies.swarm_cost with pyswarms GlobalBestPSO: w 0.52, c1 = c2 = 1.35, velocity
 * clamp +-0.5, nearest boundary, 16 particles, 6 iterations, six particles on the DQN actions). */
#include <math.h>

#include "internal.h"

#define ITERATIONS 6
#define INERTIA 0.52
#define COGNITIVE 1.35
#define SOCIAL 1.35
#define CLAMP 0.5
#define HORIZON 10
#define REACH 4.0
#define GAP_REACH 2.0
#define LOOK 2.0
#define CANDIDATES (NAV_PSO_PARTICLES + NAV_DQN_ACTIONS)

typedef struct {
    double beams[NAV_BEAMS], distance, gx, gy, px[NAV_BEAMS], py[NAV_BEAMS];
    int points;
} Problem;

static double clip(double value, double low, double high)
{
    return value < low ? low : (value > high ? high : value);
}

static double centre(int i) { return -M_PI + (i + 0.5) * (2.0 * M_PI / NAV_BEAMS); }

/* Where to steer: the goal when the way to it is open, otherwise the open gap (three neighbouring
 * sectors free beyond GAP_REACH or the goal distance) nearest the goal's bearing. */
static void target(Problem *p, double bearing)
{
    const double *b = p->beams;
    const double sector = 2.0 * M_PI / NAV_BEAMS;
    int k = ((int)floor((bearing + M_PI) / sector) % NAV_BEAMS + NAV_BEAMS) % NAV_BEAMS;
    double near = p->distance < 1.0 ? p->distance : 1.0;
    if (b[k] >= p->distance && b[(k + 1) % NAV_BEAMS] >= near && b[(k + NAV_BEAMS - 1) % NAV_BEAMS] >= near) {
        p->gx = p->distance * cos(bearing);
        p->gy = p->distance * sin(bearing);
        return;
    }
    double reach = p->distance < GAP_REACH ? p->distance : GAP_REACH;
    int open[NAV_BEAMS], best = -1, widest = 0;
    double best_error = INFINITY;
    for (int i = 0; i < NAV_BEAMS; ++i) open[i] = b[i] > reach;
    for (int i = 0; i < NAV_BEAMS; ++i) {
        if (b[i] > b[widest]) widest = i;
        if (!(open[i] && open[(i + NAV_BEAMS - 1) % NAV_BEAMS] && open[(i + 1) % NAV_BEAMS])) continue;
        double error = fabs(atan2(sin(centre(i) - bearing), cos(centre(i) - bearing)));
        if (error < best_error) {
            best_error = error;
            best = i;
        }
    }
    if (best < 0) best = widest;
    double r = b[best] < LOOK ? b[best] : LOOK;
    p->gx = NAV_LASER_X + r * cos(centre(best));
    p->gy = r * sin(centre(best));
}

static void prepare(Problem *p, const float *obs)
{
    for (int i = 0; i < NAV_BEAMS; ++i) p->beams[i] = (double)obs[i] * (NAV_BEAM_SCALE - NAV_LIDAR_MIN) + NAV_LIDAR_MIN;
    p->distance = (double)obs[NAV_BEAMS] * NAV_MAX_GOAL_DISTANCE;
    target(p, atan2((double)obs[NAV_BEAMS + 1], (double)obs[NAV_BEAMS + 2]));
    p->points = 0;
    for (int i = 0; i < NAV_BEAMS; ++i)
        if (p->beams[i] < REACH) {
            p->px[p->points] = NAV_LASER_X + p->beams[i] * cos(centre(i));
            p->py[p->points] = p->beams[i] * sin(centre(i));
            p->points += 1;
        }
}

/* Roll the action out for one second with the simulator's motion model and limits, against the
 * beam end points; score distance left to the target, facing it, clearance and reversing. */
static double cost(const Problem *p, double forward, double turn)
{
    double v, w, x = 0.0, y = 0.0, th = 0.0, clearance = INFINITY;
    nav_scale_action(forward, turn, p->distance, NAV_FLEET_SPEED, NAV_FLEET_TURN, &v, &w);
    for (int step = 0; step < HORIZON; ++step) {
        x = x + v * cos(th) * NAV_DT;
        y = y + v * sin(th) * NAV_DT;
        th = th + w * NAV_DT;
        if (p->points) {
            double gap = INFINITY;
            for (int j = 0; j < p->points; ++j) {
                double d = hypot(x - p->px[j], y - p->py[j]);
                if (d < gap) gap = d;
            }
            gap -= NAV_ROBOT_RADIUS;
            if (gap < clearance) clearance = gap;
        }
    }
    double remaining = hypot(p->gx - x, p->gy - y);
    double angle = atan2(p->gy - y, p->gx - x) - th;
    double facing = fabs(atan2(sin(angle), cos(angle)));
    double a0 = clip(forward, -1.0, 1.0);
    return remaining + 0.4 * facing * (p->distance < 1.0 ? p->distance : 1.0) + 40.0 * (clearance < 0.03)
           + 2.5 * fmax(0.0, 0.30 - clearance) + 0.3 * fmax(0.0, -a0);
}

double nav_pso_cost(const float *observation, double forward, double turn)
{
    Problem p;
    prepare(&p, observation);
    return cost(&p, forward, turn);
}

void nav_pso(NavRandom *random, const float *observation, double *action)
{
    Problem p;
    prepare(&p, observation);
    double position[NAV_PSO_PARTICLES][2], velocity[NAV_PSO_PARTICLES][2];
    double best[NAV_PSO_PARTICLES][2], best_cost[NAV_PSO_PARTICLES];
    for (int i = 0; i < NAV_PSO_PARTICLES; ++i) {
        for (int d = 0; d < 2; ++d) {
            position[i][d] = i < NAV_DQN_ACTIONS ? nav_dqn_actions[i][d] : -1.0 + 2.0 * nav_uniform(random);
            velocity[i][d] = -CLAMP + 2.0 * CLAMP * nav_uniform(random);
        }
        best_cost[i] = INFINITY;
    }
    for (int iteration = 0; iteration < ITERATIONS; ++iteration) {
        int social = 0;
        for (int i = 0; i < NAV_PSO_PARTICLES; ++i) {
            double value = cost(&p, position[i][0], position[i][1]);
            if (value < best_cost[i]) {
                best_cost[i] = value;
                best[i][0] = position[i][0];
                best[i][1] = position[i][1];
            }
        }
        for (int i = 1; i < NAV_PSO_PARTICLES; ++i)
            if (best_cost[i] < best_cost[social]) social = i;
        for (int i = 0; i < NAV_PSO_PARTICLES; ++i)
            for (int d = 0; d < 2; ++d) {
                double r1 = nav_uniform(random), r2 = nav_uniform(random);   /* fixed draw order */
                double update = INERTIA * velocity[i][d] + COGNITIVE * r1 * (best[i][d] - position[i][d])
                                + SOCIAL * r2 * (best[social][d] - position[i][d]);
                velocity[i][d] = clip(update, -CLAMP, CLAMP);
                position[i][d] = clip(position[i][d] + velocity[i][d], -1.0, 1.0);
            }
    }
    /* Candidates: every personal best, then the DQN actions; the first with the lowest cost wins. */
    int chosen = 0;
    double chosen_cost = INFINITY;
    for (int i = 0; i < CANDIDATES; ++i) {
        const double *c = i < NAV_PSO_PARTICLES ? best[i] : nav_dqn_actions[i - NAV_PSO_PARTICLES];
        double value = cost(&p, c[0], c[1]);
        if (value < chosen_cost) {
            chosen_cost = value;
            chosen = i;
        }
    }
    const double *c = chosen < NAV_PSO_PARTICLES ? best[chosen] : nav_dqn_actions[chosen - NAV_PSO_PARTICLES];
    action[0] = c[0];
    action[1] = c[1];
}
