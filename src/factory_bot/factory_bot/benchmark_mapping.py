"""Compare the C and Python mapping pipelines on identical recorded ROS 2 scans."""
import argparse
from bisect import bisect_left
from dataclasses import dataclass
import json
import math
from pathlib import Path
import time

import numpy as np

from factory_bot.mapping_data import MappingData


@dataclass
class Measurement:
    stamp: int
    scan: tuple
    odometry: tuple
    truth: tuple | None


def stamped_pose(message, offset):
    p, q = message.pose.pose.position, message.pose.pose.orientation
    yaw = math.atan2(2*(q.w*q.z + q.x*q.y), 1-2*(q.y*q.y + q.z*q.z))
    return p.x-offset, p.y-offset, yaw


def read_bag(path, every, limit, offset):
    from nav_msgs.msg import Odometry
    from rclpy.serialization import deserialize_message
    from rosbag2_py import ConverterOptions, SequentialReader, StorageFilter, StorageOptions
    from sensor_msgs.msg import LaserScan
    import yaml

    scan_topic, odom_topic, truth_topic = ('/robot1/scan', '/robot1/odom', '/robot1/ground_truth')
    metadata = yaml.safe_load((path / 'metadata.yaml').read_text())
    storage = metadata['rosbag2_bagfile_information']['storage_identifier']
    reader = SequentialReader()
    reader.open(StorageOptions(uri=str(path), storage_id=storage), ConverterOptions('', ''))
    reader.set_filter(StorageFilter(topics=[scan_topic, odom_topic, truth_topic]))
    scans, odometry, truth = [], {}, {}
    scan_count = 0
    while reader.has_next():
        topic, raw, _ = reader.read_next()
        if topic == scan_topic:
            scan_count += 1
            if scan_count % every:
                continue
        msg = deserialize_message(raw, LaserScan if topic == scan_topic else Odometry)
        stamp = msg.header.stamp.sec*1_000_000_000 + msg.header.stamp.nanosec
        if topic == scan_topic:
            meta = (msg.angle_min, msg.angle_increment, msg.range_min, msg.range_max)
            if (msg.header.frame_id.lstrip('/') == 'robot1/laser_link' and len(msg.ranges) >= 20 and
                    all(math.isfinite(v) for v in meta) and 0 <= msg.range_min < msg.range_max):
                scans.append((stamp, (np.asarray(msg.ranges, dtype=float), *meta)))
        else:
            pose = stamped_pose(msg, offset if topic == truth_topic else 0.)
            if all(math.isfinite(v) for v in pose):
                (truth if topic == truth_topic else odometry)[stamp] = pose

    def closest(stamp, times, poses):
        i = bisect_left(times, stamp)
        candidate = min(times[max(0,i-1):i+1], key=lambda t: abs(t-stamp), default=None)
        return poses[candidate] if candidate is not None and abs(candidate-stamp) <= 100_000_000 else None

    odom_times, truth_times = sorted(odometry), sorted(truth)
    samples = []
    for stamp, scan in sorted(scans, key=lambda item: item[0]):
        odom = closest(stamp, odom_times, odometry)
        if odom is not None:
            samples.append(Measurement(stamp, scan, odom, closest(stamp, truth_times, truth)))
            if limit and len(samples) >= limit:
                break
    if not samples:
        raise ValueError('Bag has no timestamp-matched primary laser scans and odometry')
    return samples


def replay(backend, mode, samples, anchor):
    data = MappingData(mode, anchor, backend=backend)
    timings, estimates, errors, yaw_errors = [], [], [], []
    cpu_start = time.process_time()
    for sample in samples:
        start = time.perf_counter_ns()
        pose = data.add_scan(sample.stamp, sample.scan, sample.odometry)
        timings.append((time.perf_counter_ns()-start) / 1e6)
        estimates.append(pose)
        if sample.truth is not None:
            errors.append(math.dist(pose[:2], sample.truth[:2]))
            angle = pose[2] - sample.truth[2]
            yaw_errors.append(math.degrees(math.atan2(math.sin(angle), math.cos(angle))))
    cpu = time.process_time() - cpu_start
    values = data.datasets()['slam' if mode == 'slam' else 'ogm_odom']
    return {
        'elapsed_seconds': sum(timings)/1000, 'cpu_seconds': cpu,
        'median_scan_ms': float(np.median(timings)), 'p95_scan_ms': float(np.percentile(timings, 95)),
        'keyframes': data.slam_maps, 'truth_pairs': len(errors),
        'position_rmse_m': float(np.sqrt(np.mean(np.square(errors)))) if errors else None,
        'yaw_rmse_deg': float(np.sqrt(np.mean(np.square(yaw_errors)))) if errors else None,
        'known_percent': float(100*np.mean((values >= 65) | ((values >= 0) & (values <= 19)))),
    }, values, np.asarray(estimates)


def benchmark(samples, anchor, repeats):
    report = {}
    for mode in ('ogm', 'slam'):
        trials = {'python': [], 'c': []}
        maps, poses = {}, {}
        for repeat in range(repeats):
            order = ('c', 'python') if repeat % 2 else ('python', 'c')
            for backend in order:
                result, maps[backend], poses[backend] = replay(backend, mode, samples, anchor)
                trials[backend].append(result)
        summary = {backend: {**results[-1], **{
            key: float(np.median([trial[key] for trial in results]))
            for key in ('elapsed_seconds', 'cpu_seconds', 'median_scan_ms', 'p95_scan_ms')
        }} for backend, results in trials.items()}
        first, second = poses['python'], poses['c']
        yaw = first[:,2] - second[:,2]
        report[mode] = dict(
            summaries=summary, trials=trials,
            wall_speedup=summary['python']['elapsed_seconds']/summary['c']['elapsed_seconds'],
            equal_probability_cells_percent=float(100*np.mean(maps['python'] == maps['c'])),
            max_position_difference_m=float(np.linalg.norm(first[:,:2]-second[:,:2], axis=1).max()),
            max_yaw_difference_deg=float(np.degrees(np.abs(np.arctan2(np.sin(yaw), np.cos(yaw)))).max()),
            occupancy_comparison=MappingData.compare(maps)[0])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bag', type=Path)
    parser.add_argument('--every', type=int, default=4, help='Use every Nth recorded scan')
    parser.add_argument('--limit', type=int, default=0, help='Maximum matched scans (zero uses the whole bag)')
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--anchor', nargs=3, type=float, metavar=('X', 'Y', 'YAW'),
                        help='Initial map pose. Defaults to first matched simulator pose if available.')
    parser.add_argument('--truth-offset', type=float, default=1.,
                        help='Subtract from simulator x and y to align with the factory map frame')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.every < 1 or args.limit < 0 or args.repeats < 1 or not math.isfinite(args.truth_offset):
        parser.error('require positive --every and --repeats, nonnegative --limit and finite --truth-offset')
    samples = read_bag(args.bag, args.every, args.limit, args.truth_offset)
    anchor = args.anchor or samples[0].truth or (0., 0., 0.)
    report = {'bag': args.bag.name, 'scans': len(samples), 'every_n_scans': args.every,
              'repeats': args.repeats, 'anchor': anchor, 'truth_offset': args.truth_offset,
              'anchor_source': 'argument' if args.anchor else 'first ground truth' if samples[0].truth else 'origin',
              'modes': benchmark(samples, anchor, args.repeats)}
    output = json.dumps(report, indent=2)
    if args.output:
        args.output.write_text(output+'\n')
    print(output)


if __name__ == '__main__':
    main()
