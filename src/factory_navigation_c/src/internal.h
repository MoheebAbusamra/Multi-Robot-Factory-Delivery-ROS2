#ifndef FACTORY_NAVIGATION_INTERNAL_H
#define FACTORY_NAVIGATION_INTERNAL_H

#include "factory_navigation.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* navigation_env constants */
#define NAV_LIDAR_MIN 0.12
#define NAV_LIDAR_MAX 12.0
#define NAV_BEAM_SCALE 4.0
#define NAV_MAX_GOAL_DISTANCE 20.0
#define NAV_V_MAX 0.5
#define NAV_V_REVERSE 0.125
#define NAV_W_MAX 1.8
#define NAV_FLEET_SPEED 0.25
#define NAV_FLEET_TURN 1.5
#define NAV_SLOW_RADIUS 0.5
#define NAV_GOAL_TOLERANCE 0.10
#define NAV_DT 0.1
#define NAV_MAX_STEPS 600
#define NAV_LASER_X 0.10
#define NAV_ROBOT_RADIUS 0.25
#define NAV_RAYS (NAV_BEAMS * NAV_RAYS_PER_BEAM)
#define NAV_ENVS 16

extern const double nav_dqn_actions[NAV_DQN_ACTIONS][2];

double nav_uniform(NavRandom *random);   /* [0, 1) */
double nav_normal(NavRandom *random);
double nav_wrap(double angle);
void nav_beams(const NavArenas *arenas, const NavEpisode *episode, double *beams);
void nav_observation_from_beams(const NavEpisode *episode, const double *beams, float *observation);

/* A trainable network: packed parameters and views into them. */
typedef struct {
    int outputs, activation, count;
    float *p, *w1, *b1, *w2, *b2, *w3, *b3;
} NavParams;

typedef struct { float h1[NAV_HIDDEN], h2[NAV_HIDDEN]; } NavCache;

void nav_params_bind(NavParams *net, float *p, int outputs, int activation);
NavNetwork nav_params_view(const NavParams *net);
void nav_forward_one(const NavNetwork *net, const float *x, float *out, NavCache *cache);
void nav_backward_one(const NavParams *net, const float *x, const NavCache *cache,
                      const float *d_out, float *grad);
void nav_init_uniform(NavParams *net, NavRandom *random);
void nav_init_orthogonal(NavParams *net, NavRandom *random, double hidden_gain, double output_gain);

typedef struct { int count, steps; float *m, *v; } NavAdam;
int nav_adam_create(NavAdam *adam, int count);
void nav_adam_free(NavAdam *adam);
void nav_adam_step(NavAdam *adam, float *p, const float *grad, double rate, double eps);
double nav_square_norm(const float *grad, int count);
void nav_scale(float *grad, int count, double factor);

#endif
