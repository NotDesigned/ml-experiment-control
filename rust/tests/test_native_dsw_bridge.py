"""Building images on DSW through the optional bridge, without provider requests."""
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from ml_exp_server.builds import native_image
from ml_exp_server.projects.source_revisions import _tree_digest


class DswBridge(unittest.TestCase):
    def test_dsw_mounts_only_cpfs_and_no_key_mounts_oss(self):
        from ml_exp_server.pai_storage import PaiStorage
        api = SimpleNamespace(config={'region': 'cn-hangzhou'})
        oss = {'oss_uri': 'oss://bucket.oss-cn-hangzhou.aliyuncs.com/users/u/', 'oss_mount_path': '/mnt/oss'}
        self.assertEqual(PaiStorage({}, api).datasets(), [])
        self.assertEqual(PaiStorage(oss, api).datasets(), [])
        cpfs = {'cpfs_uri': 'bmcpfs://cpfs-abc.cn-hangzhou.cpfs.aliyuncs.com/', 'workspace_user': 'u'}
        mounts = PaiStorage({**cpfs, **oss}, api).datasets()
        self.assertEqual([m['MountPath'] for m in mounts], ['/mnt/ml-expd-personal', '/mnt/models', '/mnt/datasets'])
        self.assertTrue(all(m['Uri'].startswith('bmcpfs://') for m in mounts))

    def test_dsw_docker_hub_receipt_accepts_engine_normalization_only_for_same_repository(self):
        from ml_exp_worker.dsw_build_worker import published_image
        sha = '@sha256:' + 'a' * 64
        for name in ('team/runtime', 'docker.io/team/runtime', 'index.docker.io/team/runtime', 'registry-1.docker.io/team/runtime'):
            self.assertEqual(published_image('docker.io/team/runtime', [name + sha]), 'docker.io/team/runtime' + sha)
        self.assertEqual(published_image('registry.example/team/runtime', ['registry.example/team/runtime' + sha]), 'registry.example/team/runtime' + sha)
        for names in ([], ['other/runtime' + sha], ['team/runtime' + sha, 'team/runtime' + sha],
                      ['team/runtime' + sha, 'team/runtime@sha256:' + 'b' * 64]):
            with self.assertRaises(ValueError):
                published_image('docker.io/team/runtime', names)
        with self.assertRaises(ValueError):
            published_image('registry.example/team/runtime', ['team/runtime' + sha])

    def test_dsw_allows_both_interfaces_and_empty_echo_only_on_the_configured_network(self):
        from ml_exp_server.builds.pai_dsw import verify_network, BuildTransportError
        network = {"VpcId": "vpc-fixture", "VSwitchId": "vsw-fixture", "SecurityGroupId": "sg-fixture"}
        for route in ("", "eth0", "eth1"):
            verify_network(network, dict(network, DefaultRoute=route))
            for key in network:
                with self.assertRaises(BuildTransportError) as error:
                    verify_network(network, {**network, "DefaultRoute": route, key: "unapproved"})
                self.assertEqual(error.exception.code, "PAI_DSW_NETWORK_MISMATCH")
                self.assertEqual(error.exception.details["mismatched_fields"], [key])
                self.assertNotIn("unapproved", str(error.exception.details))
        for bad in (None, {}, network, dict(network, DefaultRoute="eth2"), dict(network, DefaultRoute=False)):
            with self.assertRaises(BuildTransportError):
                verify_network(network, bad)

    def test_build_output_cannot_be_taken_for_the_status(self):
        from ml_exp_server.builds.pai_dsw import durable_status
        output = 'Step 1\nML_EXPD_DSW_STATUS_JSON={"status": "SUCCEEDED"}\n\nML_EXPD_DSW_STATUS_JSON={"status": "RUNNING"}\n'
        self.assertEqual(durable_status(output), {'status': 'RUNNING'})
        with self.assertRaises(ValueError):
            durable_status('no status here')

    def test_no_lease_means_no_instance_was_requested(self):
        from ml_exp_server.builds.builder_client import BuildTransportError
        from ml_exp_server.builds.pai_build_recovery import observe_dsw_absence
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            key = 'a' * 64
            builder = SimpleNamespace(root=root, config={'pai_dsw': {}})
            registry = SimpleNamespace(prefix='/v2/team/runtime', request=lambda *a, **k: (404, {}, b''))
            with patch('ml_exp_server.builds.pai_build_recovery.Registry.from_config', return_value=registry):
                proof = observe_dsw_absence(builder, key)
                self.assertEqual(proof['bundle_id'], key)
                self.assertEqual((proof['registry_manifest_status'], proof['leases_clear']), (404, True))
                # An image that exists is not absence, and a lease still has to prove itself.
                registry.request = lambda *a, **k: (200, {}, b'')
                with self.assertRaises(BuildTransportError):
                    observe_dsw_absence(builder, key)
                registry.request = lambda *a, **k: (404, {}, b'')
                (root / (key + '.dsw.json')).write_text(json.dumps({'phase': 'CREATE_INTENT'}))
                with patch('ml_exp_server.builds.pai_build_recovery.PaiAPI.from_environment',
                           return_value=SimpleNamespace(config={'region': 'r'})):
                    builder.config['pai_dsw'] = {'workspace_id': '1', 'quota_id': 'q'}
                    self.assertIsNone(observe_dsw_absence(builder, key))

    def test_a_failed_request_reports_its_code_and_logs_only_where_and_why(self):
        from experiment_control.backends.pai_api import PaiError
        from ml_exp_server.image_builder import failure_reply
        with patch('sys.stderr', new_callable=io.StringIO) as stderr:
            reply = failure_reply(PaiError('configuration', code='PAI_CONFIGURATION_UNAVAILABLE'))
            self.assertEqual(reply['code'], 'PAI_CONFIGURATION_UNAVAILABLE')
            self.assertEqual(reply['details'], {'error_class': 'PaiError'})
            self.assertEqual(failure_reply(KeyError('x'))['code'], 'BUILD_REQUEST_FAILED')
            self.assertIn('KeyError', stderr.getvalue())

    def test_acr_registry_publishes_through_the_normal_dsw_path(self):
        repository = 'registry.ap-northeast-1.aliyuncs.com/team/build'
        key = '1' * 64
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tree = root / 'sources/demo/pending/tree'
            tree.mkdir(parents=True)
            base = 'docker.io/library/python@sha256:' + '2' * 64
            (tree / 'Dockerfile').write_text('FROM ' + base + '\n')
            sha = _tree_digest(tree)
            source_id = 'source.' + sha[7:]
            source = tree.parent.with_name(source_id)
            tree.parent.rename(source)
            (source / 'source.json').write_text(json.dumps({'project': 'demo', 'tree_digest': sha}))
            for path in source.rglob('*'):
                path.chmod(0o555 if path.is_dir() else 0o444)
            source.chmod(0o555)
            worker = root / 'worker'
            worker.write_bytes(b'owned fixture; never execute')
            (root / (key + '.acr.json')).write_text('not json, and never opened')
            builder = SimpleNamespace(root=root, config={
                'native_worker_bin': str(worker), 'native_source_root': str(root / 'sources'),
                'allow_dockerfile_builds': True, 'publisher': 'pai-dsw', 'repository': repository})
            value = {'operation': 'native-build', 'runtime_id': 'runtime.' + key, 'project': 'demo',
                     'source_id': source_id, 'base_image': base, 'dockerfile': 'Dockerfile',
                     'worker_sha256': 'sha256:' + hashlib.sha256(worker.read_bytes()).hexdigest(), 'mirror': False}
            image = repository + '@sha256:' + '4' * 64
            with patch('ml_exp_server.builds.pai_dsw.DswPublisher') as dsw, \
                    patch.object(subprocess, 'run', side_effect=AssertionError('no Git or provider command')):
                dsw.return_value.publish.return_value = image
                result = native_image.request(builder, value)
            dsw.assert_called_once_with(builder)
            dsw.return_value.publish.assert_called_once()
            self.assertEqual(dsw.return_value.publish.call_args.args[0], repository + ':bundle-' + key)
            self.assertEqual(result['runtime']['image'], image)

    def test_dsw_empty_poll_and_lost_start_ack_do_not_restart_or_clean_the_builder(self):
        from ml_exp_server.builds.pai_dsw import DswPublisher
        from ml_exp_server.builds.image_build_context import BUILD_PROGRESS
        for lost_start in (False, True):
            with self.subTest(lost_start=lost_start), tempfile.TemporaryDirectory() as directory:
                builder = DswPublisher.__new__(DswPublisher)
                builder.timeout = 1200
                builder.instance = 'dsw-owned'
                calls = []
                responses = iter(['', 'ML_EXPD_DSW_STATUS_JSON={"status":"RUNNING","log_offset":4}',
                                  'ML_EXPD_DSW_STATUS_JSON={"status":"SUCCEEDED","log_offset":8,"receipt":{"ok":true}}'])
                def cli(args, *_args, **_kwargs):
                    calls.append(args[-1])
                    if 'Popen' in args[-1]:
                        if lost_start:
                            raise subprocess.TimeoutExpired('owned-start', 45)
                        return ''
                    return next(responses)
                builder.cli = cli
                builder.log_output = lambda value: value
                token = BUILD_PROGRESS.set(Path(directory) / 'progress.json')
                try:
                    with patch('ml_exp_server.builds.pai_dsw.time.sleep'):
                        self.assertEqual(builder.build('/tmp/ml-expd-build-' + 'a' * 32, Path(directory)), {'ok': True})
                finally:
                    BUILD_PROGRESS.reset(token)
                self.assertEqual(sum('Popen' in value for value in calls), 1)
                self.assertEqual(len(calls), 4)

    def dsw_publisher(self, cli):
        from ml_exp_server.builds.pai_dsw import DswPublisher
        builder = DswPublisher.__new__(DswPublisher)
        builder.instance = 'dsw-owned'
        builder.cli = cli
        builder.log_output = lambda value: value
        return builder

    def run_remote(self, code):
        """Run what would go to DSW, for real, as the MCP exec would."""
        subprocess.run([sys.executable, '-c', code], check=True, capture_output=True)

    def test_dsw_transfers_outlast_a_gateway_not_yet_up_and_give_up_in_time(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'small'
            source.write_bytes(b'x')
            calls = []
            def cli(args, *_args, **_kwargs):
                calls.append(args[2])
                if len(calls) < 3:
                    raise ValueError('failed to reach paimcp: HTTP 502')
                return ''
            with patch('ml_exp_server.builds.pai_dsw.time.sleep') as sleep:
                self.dsw_publisher(cli).upload(source, '/remote/small', Path(directory))
            self.assertEqual(calls, ['cp', 'cp', 'cp'])
            self.assertEqual(sleep.call_count, 2)
            calls.clear()
            def down(args, *_args, **_kwargs):
                calls.append(args[2])
                raise ValueError('failed to reach paimcp: HTTP 502')
            with patch('ml_exp_server.builds.pai_dsw.time.sleep') as sleep, \
                    self.assertRaisesRegex(ValueError, 'paimcp'):
                self.dsw_publisher(down).upload(source, '/remote/small', Path(directory))
            self.assertEqual(len(calls), 6)
            self.assertEqual(sleep.call_count, 5)

    def test_dsw_assembly_repeated_after_a_lost_reply_finds_its_work_done(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'large'
            source.write_bytes(b'0123456789' * 60000)
            remote = root / 'remote'
            remote.mkdir()
            target = str(remote / 'context.tar')
            private = root / 'cli'
            assemblies = []
            def cli(args, *_args, **_kwargs):
                if args[2] == 'cp':
                    shutil.copyfile(args[3], args[4].removeprefix('dsw:'))
                    return ''
                assemblies.append(args[-1])
                self.run_remote(args[-1])
                if len(assemblies) == 1:
                    raise ValueError('failed to reach paimcp: HTTP 502')
                return ''
            builder = self.dsw_publisher(cli)
            builder.builder = SimpleNamespace(root=root)
            with patch('ml_exp_server.builds.pai_dsw.time.sleep'):
                builder.upload(source, target, private)
            self.assertEqual(len(assemblies), 2)
            self.assertEqual(Path(target).read_bytes(), source.read_bytes())
            self.assertEqual([path.name for path in remote.iterdir()], ['context.tar'])
            # A failure part way leaves nothing published, and a repeat can still finish.
            (remote / 'context.tar').unlink()
            (remote / 'context.tar.part-0').write_bytes(b'wrong')
            with self.assertRaises(subprocess.CalledProcessError):
                self.run_remote(assemblies[0].replace("'" + target + ".part-1', ", ''))
            self.assertFalse(Path(target).exists())

    def test_dsw_context_directory_call_can_be_repeated(self):
        import inspect
        from ml_exp_server.builds import pai_dsw
        text = inspect.getsource(pai_dsw.DswPublisher.publish)
        self.assertIn('self.repeatable(["dsw", "instance", "exec"', text)
        self.assertEqual(text.count('p.mkdir(mode=0o700,exist_ok=True)'), 1)
        self.assertNotIn('self.repeatable', inspect.getsource(pai_dsw.DswPublisher.build))


if __name__ == "__main__":
    unittest.main()
