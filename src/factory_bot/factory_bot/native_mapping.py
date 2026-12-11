"""NumPy buffers and ownership for the native C mapping library."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import weakref

import numpy as np


class Scan(ct.Structure):
    _fields_ = [('ranges', ct.POINTER(ct.c_double)), ('size', ct.c_size_t),
                ('angle', ct.c_double), ('increment', ct.c_double),
                ('minimum', ct.c_double), ('maximum', ct.c_double)]


@lru_cache(maxsize=1)
def library():
    from ament_index_python.packages import get_package_prefix

    lib = ct.CDLL(str(Path(get_package_prefix('factory_mapping_c')) /
                      'lib' / 'libfactory_mapping_c.so'))
    handle = ct.c_void_p
    pose = ct.POINTER(ct.c_double)
    scan = ct.POINTER(Scan)
    out = ct.POINTER(ct.c_int8)
    dimensions = [ct.c_int, ct.c_int, ct.c_double, ct.c_double, ct.c_double]
    signatures = {
        'grid_create': (handle, dimensions + [ct.c_double]*2 + [ct.c_float]*4),
        'grid_scan': (None, [handle, pose, scan]),
        'grid_read': (None, [handle, out]),
        'grid_destroy': (None, [handle]),
        'slam_create': (handle, dimensions),
        'slam_scan': (ct.c_int, [handle, pose, scan, pose]),
        'slam_read': (None, [handle, out]),
        'slam_destroy': (None, [handle]),
    }
    for name, (result, args) in signatures.items():
        fn = getattr(lib, name)
        fn.restype = result
        fn.argtypes = args
    return lib


def scan_buffer(ranges, angle, increment, minimum, maximum):
    data = np.ascontiguousarray(ranges, dtype=np.float64)
    scan = Scan(data.ctypes.data_as(ct.POINTER(ct.c_double)), data.size,
                angle, increment, minimum, maximum)
    return scan


class NativeMap:
    def __init__(self, width, height, resolution, origin, *, slam, options=()):
        size = (round(width/resolution), round(height/resolution))
        self.shape = size[::-1]
        kind = 'slam' if slam else 'grid'
        lib = library()
        self.handle = getattr(lib, kind+'_create')(*size, resolution, *origin, *options)
        if not self.handle:
            raise ValueError('Could not allocate the native mapping grid')
        self.read = getattr(lib, kind+'_read')
        self.add = getattr(lib, kind+'_scan')
        self.release = weakref.finalize(self, getattr(lib, kind+'_destroy'), self.handle)

    def to_occupancy(self):
        out = np.empty(self.shape, dtype=np.int8)
        self.read(self.handle, out.ctypes.data_as(ct.POINTER(ct.c_int8)))
        return out


class NativeOccupancyGrid(NativeMap):
    def __init__(self, width_m=13., height_m=13., resolution=.05, origin=(-1.5, -1.5),
                 max_range=10., sensor_offset=.10):
        super().__init__(width_m, height_m, resolution, origin, slam=False,
                         options=(max_range, sensor_offset, .85, -.4, -5., 5.))

    def update(self, x, y, yaw, *scan):
        self.add(self.handle, (ct.c_double*3)(x, y, yaw), ct.byref(scan_buffer(*scan)))


class NativeSlam(NativeMap):
    def __init__(self, width, height, resolution, origin):
        super().__init__(width, height, resolution, origin, slam=True)

    def update(self, prior, scan):
        pose = (ct.c_double*3)()
        integrated = self.add(self.handle, (ct.c_double*3)(*prior),
                              ct.byref(scan_buffer(*scan)), pose)
        return tuple(pose), bool(integrated)
