#ifndef FACTORY_MAPPING_H
#define FACTORY_MAPPING_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
    int width, height;
    double resolution, origin_x, origin_y;
    double max_range, sensor_offset;
    float occupied, free, low, high;
    float *odds;
    uint8_t *seen, *evidence;
} FactoryGrid;

typedef struct {
    const double *ranges;
    size_t size;
    double angle, increment, minimum, maximum;
} FactoryScan;

typedef struct FactorySlam FactorySlam;

FactoryGrid *grid_create(int width, int height, double res, double x, double y,
    double max_range, double sensor_offset, float occupied, float free, float low, float high);
void grid_destroy(FactoryGrid *grid);
void grid_scan(FactoryGrid *grid, const double pose[3], const FactoryScan *scan);
void grid_read(const FactoryGrid *grid, int8_t *out);
FactorySlam *slam_create(int width, int height, double res, double x, double y);
void slam_destroy(FactorySlam *slam);
int slam_scan(FactorySlam *slam, const double prior[3], const FactoryScan *scan, double pose[3]);
void slam_read(const FactorySlam *slam, int8_t *out);

#endif
