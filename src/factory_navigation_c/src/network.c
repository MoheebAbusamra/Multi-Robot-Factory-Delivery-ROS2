/* Random numbers, the 29-64-64-n networks (evaluation, backpropagation, initialisation) and Adam. */
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "internal.h"

#define H NAV_HIDDEN

static uint64_t splitmix(uint64_t *x)
{
    uint64_t z = (*x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

void nav_random_seed(NavRandom *random, uint64_t seed)
{
    random->s[0] = splitmix(&seed);
    random->s[1] = splitmix(&seed);
}

static uint64_t next_bits(NavRandom *random)      /* xorshift128+ */
{
    uint64_t a = random->s[0];
    const uint64_t b = random->s[1];
    random->s[0] = b;
    a ^= a << 23;
    random->s[1] = a ^ b ^ (a >> 17) ^ (b >> 26);
    return random->s[1] + b;
}

double nav_uniform(NavRandom *random)
{
    return (double)(next_bits(random) >> 11) * (1.0 / 9007199254740992.0);
}

double nav_random_uniform(NavRandom *random) { return nav_uniform(random); }

double nav_normal(NavRandom *random)
{
    double u = nav_uniform(random), v = nav_uniform(random);
    return sqrt(-2.0 * log(1.0 - u)) * cos(2.0 * M_PI * v);
}

int nav_parameter_count(int outputs)
{
    return NAV_INPUTS * H + H + H * H + H + H * outputs + outputs;
}

void nav_params_bind(NavParams *net, float *p, int outputs, int activation)
{
    net->outputs = outputs;
    net->activation = activation;
    net->count = nav_parameter_count(outputs);
    net->p = p;
    net->w1 = p;
    net->b1 = net->w1 + NAV_INPUTS * H;
    net->w2 = net->b1 + H;
    net->b2 = net->w2 + H * H;
    net->w3 = net->b2 + H;
    net->b3 = net->w3 + H * outputs;
}

NavNetwork nav_params_view(const NavParams *net)
{
    NavNetwork view = {net->outputs, net->activation, net->w1, net->b1, net->w2, net->b2,
                       net->w3, net->b3};
    return view;
}

static float activate(int activation, float x)
{
    return activation == NAV_TANH ? tanhf(x) : (x > 0.f ? x : 0.f);
}

static float slope(int activation, float y)      /* derivative from the activation's output */
{
    return activation == NAV_TANH ? 1.f - y * y : (y > 0.f ? 1.f : 0.f);
}

void nav_forward_one(const NavNetwork *net, const float *x, float *out, NavCache *cache)
{
    float h1[H], h2[H];
    for (int j = 0; j < H; ++j) {
        float s = net->b1[j];
        for (int i = 0; i < NAV_INPUTS; ++i) s += x[i] * net->w1[i * H + j];
        h1[j] = activate(net->activation, s);
    }
    for (int j = 0; j < H; ++j) {
        float s = net->b2[j];
        for (int i = 0; i < H; ++i) s += h1[i] * net->w2[i * H + j];
        h2[j] = activate(net->activation, s);
    }
    for (int k = 0; k < net->outputs; ++k) {
        float s = net->b3[k];
        for (int i = 0; i < H; ++i) s += h2[i] * net->w3[i * net->outputs + k];
        out[k] = s;
    }
    if (cache) {
        memcpy(cache->h1, h1, sizeof h1);
        memcpy(cache->h2, h2, sizeof h2);
    }
}

void nav_forward(const NavNetwork *net, const float *states, int count, float *out)
{
    for (int n = 0; n < count; ++n)
        nav_forward_one(net, states + n * NAV_INPUTS, out + n * net->outputs, NULL);
}

void nav_backward_one(const NavParams *net, const float *x, const NavCache *cache,
                      const float *d_out, float *grad)
{
    NavParams g;
    nav_params_bind(&g, grad, net->outputs, net->activation);
    float d2[H], d1[H];
    for (int i = 0; i < H; ++i) {
        float s = 0.f;
        for (int k = 0; k < net->outputs; ++k) {
            s += d_out[k] * net->w3[i * net->outputs + k];
            g.w3[i * net->outputs + k] += cache->h2[i] * d_out[k];
        }
        d2[i] = s * slope(net->activation, cache->h2[i]);
    }
    for (int k = 0; k < net->outputs; ++k) g.b3[k] += d_out[k];
    for (int i = 0; i < H; ++i) {
        float s = 0.f;
        for (int j = 0; j < H; ++j) {
            s += d2[j] * net->w2[i * H + j];
            g.w2[i * H + j] += cache->h1[i] * d2[j];
        }
        d1[i] = s * slope(net->activation, cache->h1[i]);
    }
    for (int j = 0; j < H; ++j) g.b2[j] += d2[j];
    for (int i = 0; i < NAV_INPUTS; ++i)
        for (int j = 0; j < H; ++j) g.w1[i * H + j] += x[i] * d1[j];
    for (int j = 0; j < H; ++j) g.b1[j] += d1[j];
}

/* PyTorch's nn.Linear default: weights and biases uniform in +-1/sqrt(fan_in). */
static void uniform_layer(float *w, float *b, int in, int out, NavRandom *random)
{
    double bound = 1.0 / sqrt((double)in);
    for (int i = 0; i < in * out; ++i) w[i] = (float)((2.0 * nav_uniform(random) - 1.0) * bound);
    for (int k = 0; k < out; ++k) b[k] = (float)((2.0 * nav_uniform(random) - 1.0) * bound);
}

void nav_init_uniform(NavParams *net, NavRandom *random)
{
    uniform_layer(net->w1, net->b1, NAV_INPUTS, H, random);
    uniform_layer(net->w2, net->b2, H, H, random);
    uniform_layer(net->w3, net->b3, H, net->outputs, random);
}

/* torch.nn.init.orthogonal_ on an (out, in) weight: the shorter side gets orthonormal vectors.
 * Stored transposed as w[in][out]; biases are zero (as in Stable-Baselines3). */
static void orthogonal_layer(float *w, float *b, int in, int out, double gain, NavRandom *random)
{
    int length = out > in ? out : in, vectors = out > in ? in : out;
    double *v = malloc(sizeof(double) * (size_t)(length * vectors));
    if (!v) return;
    for (int i = 0; i < length * vectors; ++i) v[i] = nav_normal(random);
    for (int a = 0; a < vectors; ++a) {
        double *va = v + a * length, norm = 0.0;
        for (int c = 0; c < a; ++c) {
            const double *vc = v + c * length;
            double dot = 0.0;
            for (int k = 0; k < length; ++k) dot += va[k] * vc[k];
            for (int k = 0; k < length; ++k) va[k] -= dot * vc[k];
        }
        for (int k = 0; k < length; ++k) norm += va[k] * va[k];
        norm = sqrt(norm);
        for (int k = 0; k < length; ++k) va[k] /= norm;
    }
    for (int o = 0; o < out; ++o)
        for (int i = 0; i < in; ++i) {
            double value = out >= in ? v[i * length + o] : v[o * length + i];
            w[i * out + o] = (float)(gain * value);
        }
    memset(b, 0, sizeof(float) * (size_t)out);
    free(v);
}

void nav_init_orthogonal(NavParams *net, NavRandom *random, double hidden_gain, double output_gain)
{
    orthogonal_layer(net->w1, net->b1, NAV_INPUTS, H, hidden_gain, random);
    orthogonal_layer(net->w2, net->b2, H, H, hidden_gain, random);
    orthogonal_layer(net->w3, net->b3, H, net->outputs, output_gain, random);
}

int nav_adam_create(NavAdam *adam, int count)
{
    adam->count = count;
    adam->steps = 0;
    adam->m = calloc((size_t)count, sizeof(float));
    adam->v = calloc((size_t)count, sizeof(float));
    return adam->m && adam->v ? 0 : -1;
}

void nav_adam_free(NavAdam *adam)
{
    free(adam->m);
    free(adam->v);
}

/* torch.optim.Adam with betas (0.9, 0.999). */
void nav_adam_step(NavAdam *adam, float *p, const float *grad, double rate, double eps)
{
    adam->steps += 1;
    double correction1 = 1.0 - pow(0.9, adam->steps), correction2 = 1.0 - pow(0.999, adam->steps);
    double step = rate / correction1, root2 = sqrt(correction2);
    for (int i = 0; i < adam->count; ++i) {
        adam->m[i] = 0.9f * adam->m[i] + 0.1f * grad[i];
        adam->v[i] = 0.999f * adam->v[i] + 0.001f * grad[i] * grad[i];
        p[i] -= (float)(step * adam->m[i] / (sqrt(adam->v[i]) / root2 + eps));
    }
}

double nav_square_norm(const float *grad, int count)
{
    double s = 0.0;
    for (int i = 0; i < count; ++i) s += (double)grad[i] * grad[i];
    return s;
}

void nav_scale(float *grad, int count, double factor)
{
    for (int i = 0; i < count; ++i) grad[i] = (float)(grad[i] * factor);
}
