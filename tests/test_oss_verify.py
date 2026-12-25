import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tarfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("oss_verify", ROOT / "rust/crates/server/src/backends/cloud/service/engine/oss_verify.py")
VERIFY = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(VERIFY)


def archive(entries):
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w", format=tarfile.PAX_FORMAT) as output:
        for name, content, kind in entries:
            entry = tarfile.TarInfo(name)
            entry.type = kind
            entry.size = len(content) if kind == tarfile.REGTYPE else 0
            entry.linkname = "outside" if kind == tarfile.SYMTYPE else ""
            output.addfile(entry, io.BytesIO(content) if kind == tarfile.REGTYPE else None)
    return stream.getvalue()


def inputs(data):
    config = {"sha256": hashlib.sha256(data).hexdigest(), "archive_bytes": len(data),
              "part_bytes": 1024, "part_count": (len(data) + 1023) // 1024, "definition_bytes": 248 * 1024}
    calls = []
    def fetch(number):
        calls.append(number)
        return data[number * 1024:(number + 1) * 1024]
    return config, fetch, calls


class Answer(io.BytesIO):
    """A response that may close before its Content-Length."""
    status = 200

    def __init__(self, body, length=None, etag=None):
        super().__init__(body)
        self.headers = {"Content-Length": str(len(body) if length is None else length), "ETag": etag}


class Verification(unittest.TestCase):
    def test_a_connection_that_closes_early_is_tried_again(self):
        body = b"x" * 1024
        ticket = {"part": 0, "bytes": 1024, "etag": "e", "headers": {},
                  "url": "https://bucket.oss-test-internal.aliyuncs.com/part"}
        answers = [Answer(b'{"part":'), Answer(json.dumps(ticket).encode()), Answer(body[:100], 1024, "e"),
                   Answer(json.dumps(ticket).encode()), Answer(body, etag="e")]
        config = {"url": "https://api.example", "token": "t", "part_bytes": 1024, "archive_bytes": 1024}
        with mock.patch.object(VERIFY.OPENER, "open", side_effect=answers) as opened, \
                mock.patch.object(VERIFY.time, "sleep"):
            self.assertEqual(VERIFY.Parts(config).download(0), body)
        self.assertEqual(opened.call_count, 5)

    def test_a_file_list_that_no_run_can_mount_stops_the_reading(self):
        data = archive([(f"f{i:03}", b"", tarfile.REGTYPE) for i in range(200)])
        config, fetch, calls = inputs(data)
        report = VERIFY.verify(config, fetch)
        size = len(json.dumps(report["definition"], separators=(",", ":")))
        config["definition_bytes"] = size
        VERIFY.verify(config, fetch)
        config["definition_bytes"] = size - 1
        with self.assertRaisesRegex(ValueError, "DATASET_MANIFESTS_TOO_LARGE"):
            VERIFY.verify(config, fetch)
        config["definition_bytes"] = 1000
        del calls[:]
        with self.assertRaisesRegex(ValueError, "DATASET_MANIFESTS_TOO_LARGE"):
            VERIFY.verify(config, fetch)
        self.assertLess(len(calls), config["part_count"] // 2)

    def test_streams_each_destination_once_and_hashes_files_across_part_boundaries(self):
        body = b"model" * 1000
        data = archive([("weights/model.bin", body, tarfile.REGTYPE), ("empty", b"", tarfile.REGTYPE)])
        config, fetch, calls = inputs(data)
        report = VERIFY.verify(config, fetch)
        self.assertEqual(calls, list(range(config["part_count"])))
        self.assertEqual(report["definition"]["sha256"], config["sha256"])
        self.assertEqual(report["definition"]["files"][1]["sha256"], hashlib.sha256(body).hexdigest())
        self.assertEqual(len(report["parts"]), config["part_count"])
        self.assertEqual(report["parts"]["0"]["sha256"], hashlib.sha256(data[:1024]).hexdigest())

    def test_hash_includes_every_byte_after_tar_end_marker(self):
        data = archive([("file", b"ok", tarfile.REGTYPE)]) + b"trailing bytes"
        config, fetch, calls = inputs(data)
        VERIFY.verify(config, fetch)
        self.assertEqual(len(calls), config["part_count"])
        config["sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "ARCHIVE_SHA256_MISMATCH"):
            VERIFY.verify(config, fetch)

    def test_rejects_duplicate_links_directories_parent_and_absolute_paths(self):
        for entries in [
            [("file", b"a", tarfile.REGTYPE), ("file", b"b", tarfile.REGTYPE)],
            [("link", b"", tarfile.SYMTYPE)], [("directory", b"", tarfile.DIRTYPE)],
            [("../escape", b"bad", tarfile.REGTYPE)], [("/escape", b"bad", tarfile.REGTYPE)],
            [("a", b"file", tarfile.REGTYPE), ("a/b", b"other", tarfile.REGTYPE)],
        ]:
            with self.subTest(entries=entries):
                config, fetch, _ = inputs(archive(entries))
                with self.assertRaises(ValueError):
                    VERIFY.verify(config, fetch)

    def test_pax_long_unicode_paths_remain_exact(self):
        path = "训练/" + "long" * 40 + ".bin"
        config, fetch, _ = inputs(archive([(path, b"content", tarfile.REGTYPE)]))
        self.assertEqual(VERIFY.verify(config, fetch)["definition"]["files"][0]["path"], path)

    def test_truncated_destination_never_produces_a_report(self):
        config, fetch, _ = inputs(archive([("file", b"ok", tarfile.REGTYPE)]))
        with self.assertRaisesRegex(ValueError, "PART_SIZE_MISMATCH"):
            VERIFY.verify(config, lambda n: fetch(n)[:-1])

    def test_empty_archive_is_refused(self):
        config, fetch, _ = inputs(archive([]))
        with self.assertRaises(ValueError):
            VERIFY.verify(config, fetch)


if __name__ == "__main__":
    unittest.main()
