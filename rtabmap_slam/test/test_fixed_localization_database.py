import math
import os
from pathlib import Path
import signal
import sqlite3
import struct
import subprocess
import sys
import tempfile
import time
import unittest
import zlib
from contextlib import closing, contextmanager

import rclpy
from rclpy.parameter import Parameter
from rclpy.parameter_client import AsyncParameterClient
from rclpy.qos import qos_profile_parameter_events
from rcl_interfaces.msg import ParameterEvent, ParameterType
from rtabmap_msgs.srv import GetMap, LoadDatabase


MODE = 'fixed_localization_database'
PATH = 'database_path'
MAP_MUTATORS = {
    'add_link', 'backup', 'cleanup_local_grids', 'detect_more_loop_closures',
    'global_bundle_adjustment', 'load_database', 'remove_label', 'reset',
    'set_label', 'set_mode_localization', 'set_mode_mapping', 'trigger_new_map',
}


class FixedLocalizationDatabaseTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault('ROS_AUTOMATIC_DISCOVERY_RANGE', 'LOCALHOST')
        scratch = tempfile.TemporaryDirectory()
        cls.addClassCleanup(scratch.cleanup)
        cls.work = Path(scratch.name)
        cls.mapped = cls.work / 'mapped.db'
        cls.empty = cls.work / 'empty.db'
        subprocess.run([FIXTURE, str(cls.mapped), str(cls.empty)], check=True, timeout=20)
        rclpy.init()
        cls.addClassCleanup(rclpy.shutdown)
        cls.client = rclpy.create_node('fixed_database_test', namespace='/' + cls.work.name)
        cls.addClassCleanup(cls.client.destroy_node)

    @contextmanager
    def start(self, basename, database=None, *, fixed=True, ros=(), extra=()):
        params = ['publish_tf:=false', 'subscribe_depth:=false', *ros]
        if database is not None:
            params.append(f'{PATH}:={database}')
        if fixed:
            params.append(f'{MODE}:=true')
        namespace = ('/' if basename == 'fixed' and os.getenv('RTABMAP_TEST_ROOT_NAMESPACE') == '1'
                     else f'/{self.work.name}/{basename}')
        command = [NODE, *extra, '--ros-args', '-r', f'__ns:={namespace}']
        for parameter in params:
            command.extend(['-p', parameter])
        env = {**os.environ, 'ROS_HOME': str(self.work), 'RCUTILS_LOGGING_USE_STDOUT': '1'}
        library_key = 'DYLD_LIBRARY_PATH' if sys.platform == 'darwin' else 'LD_LIBRARY_PATH'
        env[library_key] = os.pathsep.join(filter(None, (PLUGIN_DIR, env.get(library_key))))
        with tempfile.TemporaryFile(mode='w+') as log:
            proc = subprocess.Popen(command, cwd=self.work, stdout=log, stderr=log, env=env)
            try:
                yield proc, namespace.rstrip('/') + '/rtabmap', log
            finally:
                if proc.poll() is None:
                    proc.send_signal(signal.SIGINT)
                    try:
                        proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=5)
                if proc.returncode != 0:
                    log.seek(0)
                    print(log.read())

    def response(self, future):
        rclpy.spin_until_future_complete(self.client, future, timeout_sec=5)
        self.assertTrue(future.done(), 'ROS service did not respond')
        return future.result()

    def test_fixed_node_exposes_initialised_map_and_only_read_only_evidence(self):
        original = self.mapped.read_bytes()
        with self.start('fixed', self.mapped) as (proc, target, _):
            params = AsyncParameterClient(self.client, target)
            self.assertTrue(params.wait_for_services(timeout_sec=8))
            names = [PATH, MODE, 'Mem/IncrementalMemory', 'DbSqlite3/InMemory',
                     'Mem/LocalizationDataSaved', 'delete_db_on_start']
            values = self.response(params.get_parameters(names)).values
            self.assertEqual(len(values), len(names), 'no fixed database evidence')
            self.assertEqual(values[0].string_value, str(self.mapped))
            self.assertEqual(values[1].type, ParameterType.PARAMETER_BOOL,
                             'no fixed database evidence')
            self.assertTrue(values[1].bool_value)
            self.assertEqual([v.string_value for v in values[2:5]], ['false'] * 3)
            self.assertEqual(values[5].type, ParameterType.PARAMETER_BOOL)
            self.assertFalse(values[5].bool_value)
            descriptors = self.response(params.describe_parameters(names)).descriptors
            self.assertTrue(all(d.read_only for d in descriptors))
            changes = [Parameter(PATH, value=str(self.empty)), Parameter(MODE, value=False),
                       Parameter('Mem/IncrementalMemory', value='true'),
                       Parameter('DbSqlite3/InMemory', value='true'),
                       Parameter('Mem/LocalizationDataSaved', value='true'),
                       Parameter('delete_db_on_start', value=True)]
            results = self.response(params.set_parameters(changes)).results
            self.assertTrue(all(not result.successful for result in results))
            self.assertFalse(self.response(params.set_parameters_atomically(changes)).result.successful)
            get_map = self.client.create_client(GetMap, target + '/get_map_data')
            self.addCleanup(self.client.destroy_client, get_map)
            self.assertTrue(get_map.wait_for_service(timeout_sec=5))
            request = GetMap.Request(global_map=True, optimized=True, graph_only=True)
            graph = self.response(get_map.call_async(request)).data.graph
            self.assertGreater(len(graph.poses_id), 0)
            if sys.platform == 'linux':
                self.assertTrue(any(fd.resolve() == self.mapped
                                    for fd in Path(f'/proc/{proc.pid}/fd').iterdir()),
                                'RTAB-Map does not hold the requested database file open')
                self.assertIn(str(Path(PLUGIN_DIR) / 'librtabmap_slam_plugins.so'),
                              Path(f'/proc/{proc.pid}/maps').read_text())
            services = {name for name, _ in self.client.get_service_names_and_types()}
            self.assertTrue({target + '/' + name for name in MAP_MUTATORS}.isdisjoint(services))
            self.assertEqual(self.response(params.get_parameters(names)).values, values)
            print(f'{target}: {len(graph.poses_id)} map nodes; evidence read-only; '
                  f'{len(MAP_MUTATORS)} mutation services absent', flush=True)
            print(f'{target}/get_parameters: {PATH}={values[0].string_value}, '
                  f'{MODE}={values[1].bool_value}', flush=True)
        self.assertEqual(self.mapped.read_bytes(), original)

    def test_default_keeps_legacy_services_and_mutable_database_path(self):
        with self.start('legacy', self.mapped, fixed=False) as (_, target, _):
            params = AsyncParameterClient(self.client, target)
            self.assertTrue(params.wait_for_services(timeout_sec=8))
            self.assertTrue(self.response(params.set_parameters([
                Parameter(PATH, value=str(self.empty))])).results[0].successful)
            services = dict(self.client.get_service_names_and_types())
            for name in MAP_MUTATORS:
                self.assertIn(target + '/' + name, services)
            self.assertIn('rtabmap_msgs/srv/LoadDatabase', services[target + '/load_database'])
            load = self.client.create_client(LoadDatabase, target + '/load_database')
            self.addCleanup(self.client.destroy_client, load)
            self.assertTrue(load.wait_for_service(timeout_sec=5))
            self.assertIsInstance(self.response(load.call_async(
                LoadDatabase.Request(database_path=str(self.empty), clear=False))),
                LoadDatabase.Response)

    def test_default_is_false_and_cannot_be_promoted_at_runtime(self):
        with self.start('default_mode', self.mapped, fixed=False) as (_, target, _):
            params = AsyncParameterClient(self.client, target)
            self.assertTrue(params.wait_for_services(timeout_sec=8))
            values = self.response(params.get_parameters([MODE])).values
            self.assertEqual(len(values), 1)
            self.assertEqual(values[0].type, ParameterType.PARAMETER_BOOL)
            self.assertFalse(values[0].bool_value)
            self.assertFalse(self.response(params.set_parameters([
                Parameter(MODE, value=True)])).results[0].successful)

    def test_parameter_events_cannot_change_effective_fixed_mode(self):
        disposable = self.work / 'parameter_event.db'
        disposable.write_bytes(self.mapped.read_bytes())
        core_parameters = ('Mem/IncrementalMemory', 'DbSqlite3/InMemory', 'Mem/LocalizationDataSaved')
        ros = [f"{key}:='false'" for key in core_parameters]
        with self.start('parameter_event', disposable, ros=ros) as (_, target, log):
            client = AsyncParameterClient(self.client, target)
            self.assertTrue(client.wait_for_services(timeout_sec=8))
            pub = self.client.create_publisher(ParameterEvent, '/parameter_events',
                                               qos_profile_parameter_events)
            self.addCleanup(self.client.destroy_publisher, pub)
            event = ParameterEvent(node=target, changed_parameters=[
                *(Parameter(key, value='true').to_parameter_msg() for key in core_parameters),
                Parameter('Rtabmap/DetectionRate', value='7.25').to_parameter_msg(),
            ])
            marker = 'Setting RTAB-Map parameter "Rtabmap/DetectionRate"="7.25"'
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                pub.publish(event)
                time.sleep(0.1)
                output = os.pread(log.fileno(), 1048576, 0).decode(errors='replace')
                if marker in output:
                    break
            self.assertIn(marker, output)
            for key in core_parameters:
                self.assertNotIn(f'Setting RTAB-Map parameter "{key}"="true"', output)

    def expect_refusal(self, basename, database, *, ros=(), extra=(), reason=None):
        with self.start(basename, database, ros=ros, extra=extra) as (proc, target, log):
            params = AsyncParameterClient(self.client, target)
            future = None
            deadline = time.monotonic() + 5.0
            while proc.poll() is None and time.monotonic() < deadline:
                if future is None and params.services_are_ready():
                    future = params.get_parameters([PATH, MODE])
                rclpy.spin_once(self.client, timeout_sec=0.02)
            if future is not None:
                rclpy.spin_until_future_complete(self.client, future, timeout_sec=0.15)
                if future.done():
                    self.assertFalse(any(value.bool_value for value in future.result().values))
            self.assertIsNotNone(proc.returncode, f'fixed node stayed alive for {basename}')
            self.assertNotEqual(proc.returncode, 0)
            if reason:
                log.seek(0)
                self.assertIn(reason, log.read())

    def test_missing_database_is_not_created(self):
        missing = self.work / 'missing.db'
        self.expect_refusal('missing', missing, reason='existing absolute')
        self.assertFalse(missing.exists())

    def test_unspecified_database_is_not_used(self):
        self.expect_refusal('unspecified', reason='existing absolute', database=None)
        self.assertFalse((self.work / 'rtabmap.db').exists())

    def test_relative_existing_database_is_refused(self):
        self.expect_refusal('relative', self.mapped.name, reason='existing absolute')

    def test_directory_is_not_a_database(self):
        self.expect_refusal('directory', self.work, reason='existing absolute')

    def test_empty_rtabmap_database_is_refused(self):
        self.expect_refusal('empty', self.empty, reason='no usable map')

    def test_optimised_poses_without_map_nodes_are_not_evidence(self):
        no_nodes = self.work / 'no_nodes.db'
        no_nodes.write_bytes(self.mapped.read_bytes())
        with sqlite3.connect(no_nodes) as db:
            db.execute('DELETE FROM Node')
        self.expect_refusal('no_nodes', no_nodes, reason='no usable map')

    def database_with_optimized_pose_values(self, name, changes):
        path = self.work / f'{name}.db'
        path.write_bytes(self.mapped.read_bytes())
        with closing(sqlite3.connect(path)) as db, db:
            blob, = db.execute('SELECT opt_poses FROM Admin').fetchone()
            header = blob[-12:]
            self.assertEqual(struct.unpack('=3i', header), (1, 24, 5))
            values = list(struct.unpack('=24f', zlib.decompress(blob[:-12])))
            self.assertTrue(all(map(math.isfinite, values)))
            # 최적화 포즈는 행 우선 3×4 float32 배열임. 인덱스 3은 x, 11은 z임.
            for pose, element, value in changes:
                values[12 * pose + element] = value
            db.execute('UPDATE Admin SET opt_poses=?',
                       (zlib.compress(struct.pack('=24f', *values)) + header,))
        return path

    def test_nonfinite_optimized_poses_are_not_fixed_evidence(self):
        inf = math.inf
        cases = {
            'both_x_inf': [(0, 3, inf), (1, 3, inf)],
            'first_x_inf': [(0, 3, inf)],
            'last_x_inf': [(1, 3, inf)],
            'rotation_inf': [(1, 0, inf)],
            'last_element_inf': [(1, 11, inf)],
            'negative_inf': [(1, 3, -inf)],
        }
        for name, changes in cases.items():
            with self.subTest(name=name):
                path = self.database_with_optimized_pose_values(name, changes)
                self.expect_refusal(name, path, reason='no usable map')

    def test_nan_only_optimized_poses_remain_refused(self):
        path = self.database_with_optimized_pose_values(
            'both_x_nan', [(0, 3, math.nan), (1, 3, math.nan)])
        self.expect_refusal('both_x_nan', path, reason='no usable map')

    def test_mixed_nan_optimized_pose_is_not_fixed_evidence(self):
        path = self.database_with_optimized_pose_values('last_x_nan', [(1, 3, math.nan)])
        self.expect_refusal('last_x_nan', path, reason='no usable map')

    def test_finite_optimized_pose_edit_remains_fixed_evidence(self):
        path = self.database_with_optimized_pose_values('finite_edit', [(1, 11, 0.25)])
        with self.start('finite_edit', path) as (_, target, _):
            params = AsyncParameterClient(self.client, target)
            self.assertTrue(params.wait_for_services(timeout_sec=8))
            database, fixed = self.response(params.get_parameters([PATH, MODE])).values
            self.assertEqual(database.string_value, str(path))
            self.assertEqual(fixed.type, ParameterType.PARAMETER_BOOL)
            self.assertTrue(fixed.bool_value)
            get_map = self.client.create_client(GetMap, target + '/get_map_data')
            self.addCleanup(self.client.destroy_client, get_map)
            self.assertTrue(get_map.wait_for_service(timeout_sec=5))
            request = GetMap.Request(global_map=False, optimized=True, graph_only=True)
            graph = self.response(get_map.call_async(request)).data.graph
            self.assertCountEqual(graph.poses_id, [1, 2])
            self.assertEqual(len(graph.poses), 2)
            poses = dict(zip(graph.poses_id, graph.poses))
            self.assertEqual(poses[1].position.z, 0.0)
            self.assertEqual(poses[2].position.z, 0.25)

    def test_corrupt_database_is_refused(self):
        corrupt = self.work / 'corrupt.db'
        corrupt.write_bytes(b'not an RTAB-Map database')
        self.expect_refusal('corrupt', corrupt)

    def test_unsupported_version_does_not_expose_evidence(self):
        unsupported = self.work / 'unsupported.db'
        unsupported.write_bytes(self.mapped.read_bytes())
        with sqlite3.connect(unsupported) as db:
            db.execute("UPDATE Admin SET version = '99.99.99'")
        self.expect_refusal('unsupported', unsupported, reason='did not open')

    def test_startup_delete_requests_leave_existing_map_unchanged(self):
        for name, ros, extra in [('delete_param', ('delete_db_on_start:=true',), ()),
                                 ('delete_long', (), ('--delete_db_on_start',)),
                                 ('delete_short', (), ('-d',))]:
            with self.subTest(name=name):
                disposable = self.work / (name + '.db')
                original = self.mapped.read_bytes()
                disposable.write_bytes(original)
                self.expect_refusal(name, disposable, ros=ros, extra=extra,
                                    reason='delete_db_on_start')
                self.assertEqual(disposable.read_bytes(), original)

    def test_mapping_requests_are_refused(self):
        for name, ros, extra in [('mapping_param', ('Mem/IncrementalMemory:=\'true\'',), ()),
                                 ('mapping_cli', (), ('--Mem/IncrementalMemory', 'true'))]:
            with self.subTest(name=name):
                self.expect_refusal(name, self.mapped, ros=ros, extra=extra,
                                    reason='Mem/IncrementalMemory')


if __name__ == '__main__':
    NODE, FIXTURE, PLUGIN_DIR = (str(Path(arg).resolve()) for arg in sys.argv[1:4])
    unittest.main(argv=[sys.argv[0], *sys.argv[4:]], verbosity=2)
