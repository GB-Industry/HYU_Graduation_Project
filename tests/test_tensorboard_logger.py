"""Unit tests for the pure-Python TensorBoard TFRecord scalar logger."""
from pathlib import Path
import tempfile
import unittest

from boulder_v1.tensorboard_logger import TensorBoardLogger, crc32c, masked_crc32c, read_tfevents


class TensorBoardLoggerTests(unittest.TestCase):
    def test_crc32c_known_vector_and_masking(self):
        self.assertEqual(crc32c(b"123456789"), 0xE3069283)
        self.assertNotEqual(masked_crc32c(b"123456789"), crc32c(b"123456789"))

    def test_round_trip_scalars_and_nonfinite_filtering(self):
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as tmpdir:
            log_dir = Path(tmpdir) / "tb"
            with TensorBoardLogger(log_dir) as logger:
                logger.log_scalars(
                    128,
                    {
                        "throughput/ppo_transitions_per_s": 12.5,
                        "physical/transfer_success_rate": 0.25,
                        "physical/release_fraction": 1.0,
                        "skip/nan": float("nan"),
                        "skip/inf": float("inf"),
                        "flag/active": True,
                    },
                    wall_time=1700000100.25,
                )
                logger.log_scalars(
                    256,
                    {"throughput/ppo_transitions_per_s": 13.75},
                    wall_time=1700000110.5,
                )
                event_path = logger.path

            records = read_tfevents(event_path)
            self.assertEqual(len(records), 3)
            self.assertEqual(records[0]["file_version"], "brain.Event:2")
            self.assertEqual(records[1]["step"], 128)
            self.assertAlmostEqual(records[1]["wall_time"], 1700000100.25)
            self.assertAlmostEqual(records[1]["scalars"]["throughput/ppo_transitions_per_s"], 12.5, places=5)
            self.assertAlmostEqual(records[1]["scalars"]["physical/transfer_success_rate"], 0.25, places=5)
            self.assertAlmostEqual(records[1]["scalars"]["flag/active"], 1.0, places=5)
            self.assertNotIn("skip/nan", records[1]["scalars"])
            self.assertNotIn("skip/inf", records[1]["scalars"])
            self.assertEqual(records[2]["step"], 256)
            self.assertAlmostEqual(records[2]["scalars"]["throughput/ppo_transitions_per_s"], 13.75, places=5)

    def test_corrupt_crc_rejected(self):
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as tmpdir:
            log_dir = Path(tmpdir) / "tb"
            with TensorBoardLogger(log_dir) as logger:
                logger.log_scalars(1, {"a": 2.0})
                event_path = logger.path
            raw = bytearray(event_path.read_bytes())
            raw[-5] ^= 0x01  # Flip one bit in payload
            event_path.write_bytes(bytes(raw))
            with self.assertRaisesRegex(ValueError, "CRC32C mismatch"):
                read_tfevents(event_path)


if __name__ == "__main__":
    unittest.main()
