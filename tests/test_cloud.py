import hashlib
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from circuitscholar import cloud


class CloudTests(unittest.TestCase):
    def test_author_download_requires_exact_bytes(self):
        content = b"author PDF fixture"
        with TemporaryDirectory() as folder:
            path = Path(folder) / "book.pdf"
            with patch.object(cloud, "urlopen", return_value=BytesIO(content)):
                cloud.download_book("https://example.org/book.pdf", path,
                                    hashlib.sha256(content).hexdigest())
                self.assertEqual(path.read_bytes(), content)
            with patch.object(cloud, "urlopen", return_value=BytesIO(b"new edition")):
                with self.assertRaisesRegex(ValueError, "Author PDF changed"):
                    cloud.download_book("https://example.org/book.pdf", path,
                                        hashlib.sha256(content).hexdigest())

    def test_snapshot_download_and_reuse(self):
        weights, tokenizer = b"weights", b"tokenizer"
        with TemporaryDirectory() as folder:
            path = Path(folder)
            model = path / "model.safetensors"
            model.write_bytes(b"corrupt")
            downloads = []

            def download(destination):
                self.assertFalse(model.exists())
                downloads.append(destination)
                (destination / "model.safetensors").write_bytes(weights)
                (destination / "tokenizer.json").write_bytes(tokenizer)

            with patch.object(cloud, "TOKENIZER_SHA256", hashlib.sha256(tokenizer).hexdigest()):
                for _ in range(2):
                    cloud.ensure_model(path, ("model.safetensors", "tokenizer.json"),
                                       hashlib.sha256(weights).hexdigest(), download)
            self.assertEqual(downloads, [path])

    def test_application_initializes_once_and_failed_attempt_can_retry(self):
        class App:
            pass

        with (patch.object(cloud, "_application", None),
              patch.object(cloud, "provision", side_effect=[OSError("offline"), "config"]) as provision,
              patch.object(cloud, "get_application", return_value=App()) as load,
              self.assertLogs(cloud.LOGGER, level="WARNING")):
            with self.assertRaisesRegex(cloud.ResourceError, "reload to retry"):
                cloud.get_cloud_application()
            first = cloud.get_cloud_application()
            self.assertIs(cloud.get_cloud_application(), first)
            self.assertEqual(provision.call_count, 2)
            load.assert_called_once_with("config")
