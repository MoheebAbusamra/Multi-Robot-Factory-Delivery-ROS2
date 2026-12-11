/* The arena simulator of navigation_env.ArenaEpisodes, one episode at a time, with the same step
 * order and the same floating-point operations: kinematic robot, 24-beam lidar (three rays per
 * 15-degree sector), walkers going back and forth, the course's dense progress reward. */
#include <math.h>

#include "internal.h"

/* The course's Lab 7 discrete actions as normalised (forward, turn) pairs. */
const double nav_dqn_actions[NAV_DQN_ACTIONS][2] = {
    {0.6, 0.0}, {0.3, 0.5}, {0.3, -0.5}, {0.0, 0.7}, {0.0, -0.7}, {-0.4, 0.0}};

double nav_beam_scale(void) { return NAV_BEAM_SCALE; }

double nav_wrap(double angle) { return atan2(sin(angle), cos(angle)); }

static double clip(double value, double low, double high)
{
    return value < low ? low : (value > high ? high : value);
}

void nav_scale_action(double forward, double turn, double distance, double speed, double max_turn,
                      double *v, double *w)
{
    double a0 = clip(forward, -1.0, 1.0), a1 = clip(turn, -1.0, 1.0);
    double velocity = a0 >= 0.0 ? a0 * NAV_V_MAX : a0 * NAV_V_REVERSE;
    double rate = a1 * NAV_W_MAX;
    double cap = speed * clip(distance / NAV_SLOW_RADIUS, 0.25, 1.0);
    double reverse = NAV_V_REVERSE < cap ? NAV_V_REVERSE : cap;
    *v = clip(velocity, -reverse, cap);
    *w = clip(rate, -max_turn, max_turn);
}

/* ------------------------------------------------------------------ world */

static const double *segments_of(const NavArenas *a, int arena) { return a->segments + (long)arena * NAV_MAX_SEGMENTS * 4; }
static const int32_t *kinds_of(const NavArenas *a, int arena) { return a->kinds + (long)arena * NAV_MAX_SEGMENTS; }
static const double *circles_of(const NavArenas *a, int arena) { return a->circles + (long)arena * NAV_MAX_CIRCLES * 3; }
static const double *movers_of(const NavArenas *a, int arena) { return a->movers + (long)arena * NAV_MAX_MOVERS * 6; }

/* Static circles followed by the walkers at their current positions; returns how many. */
static int world_circles(const NavArenas *a, const NavEpisode *e, double circles[][3])
{
    const double *c = circles_of(a, e->arena), *m = movers_of(a, e->arena);
    int n = 0;
    for (int k = 0; k < a->circle_count[e->arena]; ++k, ++n) {
        circles[n][0] = c[3 * k];
        circles[n][1] = c[3 * k + 1];
        circles[n][2] = c[3 * k + 2];
    }
    for (int k = 0; k < a->mover_count[e->arena]; ++k, ++n) {
        const double *mk = m + 6 * k;
        double phase = e->phase[k], tri = phase < 1.0 ? phase : 2.0 - phase;
        circles[n][0] = mk[0] + (mk[2] - mk[0]) * tri;
        circles[n][1] = mk[1] + (mk[3] - mk[1]) * tri;
        circles[n][2] = mk[4];
    }
    return n;
}

void nav_beams(const NavArenas *a, const NavEpisode *e, double *beams)
{
    const double *segs = segments_of(a, e->arena);
    int segment_count = a->segment_count[e->arena];
    double circles[NAV_MAX_CIRCLES + NAV_MAX_MOVERS][3];
    int circle_count = world_circles(a, e, circles);
    double ox = e->x + NAV_LASER_X * cos(e->theta), oy = e->y + NAV_LASER_X * sin(e->theta);
    for (int i = 0; i < NAV_BEAMS; ++i) {
        double beam = INFINITY;
        for (int k = 0; k < NAV_RAYS_PER_BEAM; ++k) {
            double offset = -M_PI + (i + (k + 0.5) / NAV_RAYS_PER_BEAM) * (2.0 * M_PI / NAV_BEAMS);
            double angle = e->theta + offset, dx = cos(angle), dy = sin(angle), best = INFINITY;
            for (int s = 0; s < segment_count; ++s) {
                const double *sg = segs + 4 * s;
                double x1 = sg[0], y1 = sg[1], ex = sg[2] - x1, ey = sg[3] - y1;
                double qx = x1 - ox, qy = y1 - oy, denom = dx * ey - dy * ex;
                if (!(fabs(denom) > 1e-12)) continue;
                double t = (qx * ey - qy * ex) / denom, u = (qx * dy - qy * dx) / denom;
                if (t > 0.0 && u >= 0.0 && u <= 1.0 && t < best) best = t;
            }
            for (int c = 0; c < circle_count; ++c) {
                double fx = circles[c][0] - ox, fy = circles[c][1] - oy, r = circles[c][2];
                double along = fx * dx + fy * dy;
                double gap = r * r - (fx * fx + fy * fy - along * along);
                double t = along - sqrt(gap > 0.0 ? gap : 0.0);
                if (gap >= 0.0 && t > 0.0 && t < best) best = t;
            }
            if (best < beam) beam = best;
        }
        beams[i] = clip(isfinite(beam) ? beam : NAV_LIDAR_MAX, NAV_LIDAR_MIN, NAV_LIDAR_MAX);
    }
}

void nav_observation_from_beams(const NavEpisode *e, const double *beams, float *obs)
{
    for (int i = 0; i < NAV_BEAMS; ++i)
        obs[i] = (float)((clip(beams[i], NAV_LIDAR_MIN, NAV_BEAM_SCALE) - NAV_LIDAR_MIN) / (NAV_BEAM_SCALE - NAV_LIDAR_MIN));
    double dx = e->gx - e->x, dy = e->gy - e->y;
    double distance = hypot(dx, dy), bearing = nav_wrap(atan2(dy, dx) - e->theta);
    obs[NAV_BEAMS] = (float)((distance < NAV_MAX_GOAL_DISTANCE ? distance : NAV_MAX_GOAL_DISTANCE) / NAV_MAX_GOAL_DISTANCE);
    obs[NAV_BEAMS + 1] = (float)sin(bearing);
    obs[NAV_BEAMS + 2] = (float)cos(bearing);
    obs[NAV_BEAMS + 3] = (float)(e->v / NAV_V_MAX);
    obs[NAV_BEAMS + 4] = (float)(e->w / NAV_W_MAX);
}

void nav_observation(const NavArenas *a, const NavEpisode *e, float *obs)
{
    double beams[NAV_BEAMS];
    nav_beams(a, e, beams);
    nav_observation_from_beams(e, beams, obs);
}

/* ------------------------------------------------------------------ episodes */

void nav_episode_place(const NavArenas *a, NavEpisode *e, int arena, int pair, double heading,
                       const double *phases)
{
    const double *p = a->pairs + ((long)arena * NAV_PAIRS + pair) * 4;
    e->arena = arena;
    e->x = p[0];
    e->y = p[1];
    e->theta = heading;
    e->gx = p[2];
    e->gy = p[3];
    e->v = e->w = 0.0;
    for (int k = 0; k < NAV_MAX_MOVERS; ++k) e->phase[k] = phases[k];
    e->steps = 0;
}

void nav_episode_reset(const NavArenas *a, NavEpisode *e, NavRandom *random)
{
    int arena = (int)(nav_uniform(random) * a->count);
    int pair = (int)(nav_uniform(random) * NAV_PAIRS);
    double heading = -M_PI + 2.0 * M_PI * nav_uniform(random), phases[NAV_MAX_MOVERS];
    for (int k = 0; k < NAV_MAX_MOVERS; ++k) phases[k] = 2.0 * nav_uniform(random);
    nav_episode_place(a, e, arena, pair, heading, phases);
}

double nav_step(const NavArenas *a, NavEpisode *e, double forward, double turn, NavOutcome *out)
{
    double d0 = hypot(e->gx - e->x, e->gy - e->y), v, w;
    nav_scale_action(forward, turn, d0, NAV_FLEET_SPEED, NAV_FLEET_TURN, &v, &w);
    double th = e->theta;
    e->x = e->x + v * cos(th) * NAV_DT;
    e->y = e->y + v * sin(th) * NAV_DT;
    e->theta = atan2(sin(th + w * NAV_DT), cos(th + w * NAV_DT));
    e->v = v;
    e->w = w;
    const double *m = movers_of(a, e->arena);
    for (int k = 0; k < NAV_MAX_MOVERS; ++k) {
        const double *mk = m + 6 * k;
        double length = hypot(mk[2] - mk[0], mk[3] - mk[1]);
        double phase = e->phase[k] + mk[5] * NAV_DT / (length > 0.0 ? length : 1.0);
        e->phase[k] = phase >= 2.0 ? phase - 2.0 : phase;
    }
    e->steps += 1;

    const double *segs = segments_of(a, e->arena);
    const int32_t *kinds = kinds_of(a, e->arena);
    double wall = INFINITY, zone = INFINITY;
    for (int s = 0; s < a->segment_count[e->arena]; ++s) {
        const double *sg = segs + 4 * s;
        double x1 = sg[0], y1 = sg[1], ex = sg[2] - x1, ey = sg[3] - y1;
        double length = ex * ex + ey * ey;
        double t = clip(((e->x - x1) * ex + (e->y - y1) * ey) / (length > 0.0 ? length : 1.0), 0.0, 1.0);
        double d = hypot(e->x - (x1 + t * ex), e->y - (y1 + t * ey));
        if (d < wall) wall = d;
        if (kinds[s] == 1 && d < zone) zone = d;
    }
    double circles[NAV_MAX_CIRCLES + NAV_MAX_MOVERS][3], closest = INFINITY;
    int circle_count = world_circles(a, e, circles);
    for (int c = 0; c < circle_count; ++c) {
        double gap = hypot(e->x - circles[c][0], e->y - circles[c][1]) - circles[c][2];
        if (gap < closest) closest = gap;
    }
    int collision = wall < NAV_ROBOT_RADIUS || closest < NAV_ROBOT_RADIUS;
    double d1 = hypot(e->gx - e->x, e->gy - e->y);
    int reached = d1 <= NAV_GOAL_TOLERANCE && !collision;
    double beams[NAV_BEAMS], nearest = INFINITY;
    nav_beams(a, e, beams);
    for (int i = 0; i < NAV_BEAMS; ++i) if (beams[i] < nearest) nearest = beams[i];
    double reward = 3.0 * (d0 - d1) - 0.01 - 0.15 * fmax(0.0, 0.5 - nearest) - 0.005 * fabs(w);
    reward = reward + 60.0 * reached - 60.0 * collision;
    out->reached = reached;
    out->collision = collision;
    out->zone = collision && zone < NAV_ROBOT_RADIUS;
    out->terminated = reached || collision;
    out->truncated = !out->terminated && e->steps >= NAV_MAX_STEPS;
    return reward;
}
