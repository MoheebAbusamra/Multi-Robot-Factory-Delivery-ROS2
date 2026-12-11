#include "factory_mapping.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define MAX_HITS 96

struct FactorySlam {
    FactoryGrid *grid;
    double pose[3], previous[3], keyframe[3];
    size_t integrated;
};

typedef struct {
    double x[MAX_HITS], y[MAX_HITS];
    size_t count;
} Endpoints;

FactorySlam *slam_create(int width, int height, double res, double x, double y)
{
    FactorySlam *slam = calloc(1, sizeof(*slam));
    if (!slam) {
        return NULL;
    }
    slam->grid = grid_create(width, height, res, x, y, 12., .10, .85f, -.4f, -5.f, 5.f);
    if (!slam->grid) {
        free(slam);
        return NULL;
    }
    return slam;
}

void slam_destroy(FactorySlam *slam)
{
    if (slam) {
        grid_destroy(slam->grid);
        free(slam);
    }
}

static double wrap(double angle)
{
    return atan2(sin(angle), cos(angle));
}

static Endpoints endpoints(const FactoryScan *scan, const FactoryGrid *grid)
{
    Endpoints points = {0};
    size_t stride = (scan->size + MAX_HITS - 1) / MAX_HITS;
    double limit = fmin(scan->maximum, grid->max_range);
    for (size_t i = 0; i < scan->size; i += stride) {
        double distance = scan->ranges[i];
        if (distance > scan->minimum && distance < limit) {
            double angle = scan->angle + i * scan->increment;
            points.x[points.count] = grid->sensor_offset + distance * cos(angle);
            points.y[points.count] = distance * sin(angle);
            points.count++;
        }
    }
    return points;
}

static double cell(const FactoryGrid *grid, int col, int row)
{
    return fmin(1., fmax(-.15, grid->odds[(size_t)row * grid->width + col] * .5));
}

static double score(const FactoryGrid *grid, const Endpoints *points,
    const double candidate[3], const double prior[3])
{
    double c = cos(candidate[2]), s = sin(candidate[2]), evidence = 0.;
    for (size_t i = 0; i < points->count; i++) {
        double x = (candidate[0] + c * points->x[i] - s * points->y[i] -
            grid->origin_x) / grid->resolution - .5;
        double y = (candidate[1] + s * points->x[i] + c * points->y[i] -
            grid->origin_y) / grid->resolution - .5;
        if (x < 0 || x >= grid->width - 1 || y < 0 || y >= grid->height - 1) {
            continue;
        }
        int col = (int)x, row = (int)y;
        double fx = x - col, fy = y - row;
        evidence += (1 - fy) * ((1 - fx) * cell(grid, col, row) + fx * cell(grid, col + 1, row))
            + fy * ((1 - fx) * cell(grid, col, row + 1) + fx * cell(grid, col + 1, row + 1));
    }
    double dx = candidate[0] - prior[0], dy = candidate[1] - prior[1];
    double da = wrap(candidate[2] - prior[2]);
    return evidence / points->count - .25 * (dx * dx + dy * dy) - 1.5 * da * da;
}

static void match(const FactoryGrid *grid, const Endpoints *points, double pose[3])
{
    double prior[3];
    memcpy(prior, pose, sizeof(prior));
    double best = score(grid, points, pose, prior);
    for (double step = .16; step >= .019; step *= .5) {
        double centre[3];
        memcpy(centre, pose, sizeof(centre));
        for (int ix = -1; ix <= 1; ix++) {
            for (int iy = -1; iy <= 1; iy++) {
                for (int ia = -1; ia <= 1; ia++) {
                    double test[] = {centre[0] + step * ix, centre[1] + step * iy,
                        wrap(centre[2] + .375 * step * ia)};
                    double value = score(grid, points, test, prior);
                    if (value > best + 1e-8) {
                        best = value;
                        memcpy(pose, test, sizeof(test));
                    }
                }
            }
        }
    }
}

int slam_scan(FactorySlam *slam, const double prior[3], const FactoryScan *scan, double pose[3])
{
    double *current = slam->pose;
    if (slam->integrated) {
        double dx = prior[0] - slam->previous[0], dy = prior[1] - slam->previous[1];
        double angle = current[2] - slam->previous[2];
        current[0] += cos(angle) * dx - sin(angle) * dy;
        current[1] += sin(angle) * dx + cos(angle) * dy;
        current[2] = wrap(current[2] + prior[2] - slam->previous[2]);
    } else {
        memcpy(current, prior, sizeof(slam->pose));
    }
    memcpy(slam->previous, prior, sizeof(slam->previous));

    Endpoints points = endpoints(scan, slam->grid);
    int keyframe = points.count >= 12 &&
        (slam->integrated < 3 || hypot(current[0] - slam->keyframe[0], current[1] - slam->keyframe[1]) >= .14 ||
         fabs(wrap(current[2] - slam->keyframe[2])) >= .10);
    if (keyframe) {
        if (slam->integrated >= 3) {
            match(slam->grid, &points, current);
        }
        grid_scan(slam->grid, current, scan);
        memcpy(slam->keyframe, current, sizeof(slam->keyframe));
        slam->integrated++;
    }
    memcpy(pose, current, sizeof(slam->pose));
    return keyframe;
}

void slam_read(const FactorySlam *slam, int8_t *out)
{
    grid_read(slam->grid, out);
}
