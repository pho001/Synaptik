"""Run directly with Python; no wheel download or native build is performed."""
import hashlib
import importlib.util
import io
from pathlib import Path
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[3] / "src/main/resources/io/github/pho001/synaptik/xla/internal/native/prepare-metal.py"
SPEC = importlib.util.spec_from_file_location("prepare_metal", SCRIPT)
PREPARE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PREPARE)


class AtomicPublicationTest(unittest.TestCase):
    def test_bad_hash_preserves_existing_destination_and_removes_temporary(self):
        with tempfile.TemporaryDirectory() as root:
            target = Path(root) / "plugin"
            target.write_bytes(b"existing")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                PREPARE.publish(io.BytesIO(b"corrupted"), target, "0" * 64)
            self.assertEqual(target.read_bytes(), b"existing")
            self.assertEqual(list(Path(root).iterdir()), [target])

    def test_bad_size_does_not_publish(self):
        with tempfile.TemporaryDirectory() as root:
            target = Path(root) / "plugin"
            with self.assertRaisesRegex(ValueError, "Size mismatch"):
                PREPARE.publish(io.BytesIO(b"short"), target, hashlib.sha256(b"short").hexdigest(), 100)
            self.assertEqual(list(Path(root).iterdir()), [])

    def test_verified_payload_replaces_existing_destination(self):
        with tempfile.TemporaryDirectory() as root:
            target = Path(root) / "nested/plugin"
            payload = b"verified library"
            PREPARE.publish(io.BytesIO(payload), target, hashlib.sha256(payload).hexdigest(), len(payload))
            self.assertEqual(target.read_bytes(), payload)
            self.assertEqual(list(target.parent.iterdir()), [target])


if __name__ == "__main__":
    unittest.main()
