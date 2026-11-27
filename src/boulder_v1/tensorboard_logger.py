"""Zero-dependency pure-Python TensorBoard TFRecord (.tfevents) scalar logger."""
from __future__ import annotations

import math
import os
from pathlib import Path
import socket
import struct
import time

_CRC32C_POLY = 0x82F63B78


def _make_crc32c_table() -> tuple[int, ...]:
    table = []
    for i in range(256):
        crc = i
        for _ in range(8):
            if crc & 1:
                crc = (crc >> 1) ^ _CRC32C_POLY
            else:
                crc >>= 1
        table.append(crc)
    return tuple(table)


_CRC32C_TABLE = _make_crc32c_table()


def crc32c(data: bytes) -> int:
    """Compute Castagnoli CRC32C checksum over raw bytes."""
    crc = 0xFFFFFFFF
    table = _CRC32C_TABLE
    for byte in data:
        crc = table[(crc ^ byte) & 0xFF] ^ (crc >> 8)
    return crc ^ 0xFFFFFFFF


def masked_crc32c(data: bytes) -> int:
    """Compute TensorFlow TFRecord masked CRC32C checksum."""
    crc = crc32c(data)
    return (((crc >> 15) | (crc << 17)) + 0xA282EAD8) & 0xFFFFFFFF


def _encode_varint(value: int) -> bytes:
    if value < 0:
        raise ValueError("Negative varint values are unsupported for non-negative step/lengths")
    out = bytearray()
    while value >= 0x80:
        out.append((value & 0x7F) | 0x80)
        value >>= 7
    out.append(value)
    return bytes(out)


def _decode_varint(buf: bytes, pos: int) -> tuple[int, int]:
    shift = 0
    result = 0
    while True:
        if pos >= len(buf):
            raise ValueError("Truncated varint in protobuf payload")
        byte = buf[pos]
        pos += 1
        result |= (byte & 0x7F) << shift
        if not (byte & 0x80):
            return result, pos
        shift += 7
        if shift > 63:
            raise ValueError("Varint overflow in protobuf payload")


def _encode_bytes_field(field_number: int, payload: bytes) -> bytes:
    tag = _encode_varint((field_number << 3) | 2)
    return tag + _encode_varint(len(payload)) + payload


def _encode_summary(scalars: dict[str, float]) -> bytes:
    values = bytearray()
    for tag_name, raw_val in scalars.items():
        if isinstance(raw_val, bool):
            val = 1.0 if raw_val else 0.0
        else:
            val = float(raw_val)
        if not math.isfinite(val):
            continue
        tag_bytes = tag_name.encode("utf-8")
        # Summary.Value: field 1 = tag (bytes/string), field 2 = simple_value (float32, wire_type=5)
        entry = _encode_bytes_field(1, tag_bytes) + b"\x15" + struct.pack("<f", val)
        # Summary: field 1 = repeated Value (bytes)
        values.extend(_encode_bytes_field(1, entry))
    return bytes(values)


def _encode_event(*, wall_time: float, step: int, file_version: str | None = None, summary: bytes | None = None) -> bytes:
    # Event: field 1 = wall_time (double, wire_type=1 -> 0x09), field 2 = step (int64, wire_type=0 -> 0x10)
    out = bytearray()
    out.append(0x09)
    out.extend(struct.pack("<d", float(wall_time)))
    out.append(0x10)
    out.extend(_encode_varint(int(step)))
    if file_version is not None:
        out.extend(_encode_bytes_field(3, file_version.encode("utf-8")))
    if summary is not None:
        out.extend(_encode_bytes_field(5, summary))
    return bytes(out)


def _tfrecord_frame(payload: bytes) -> bytes:
    length_bytes = struct.pack("<Q", len(payload))
    return (
        length_bytes
        + struct.pack("<I", masked_crc32c(length_bytes))
        + payload
        + struct.pack("<I", masked_crc32c(payload))
    )


def _decode_summary(payload: bytes) -> list[tuple[str, float]]:
    items: list[tuple[str, float]] = []
    pos = 0
    while pos < len(payload):
        tag_key, pos = _decode_varint(payload, pos)
        field_num = tag_key >> 3
        wire_type = tag_key & 0x7
        if field_num == 1 and wire_type == 2:
            length, pos = _decode_varint(payload, pos)
            entry = payload[pos : pos + length]
            pos += length
            epos = 0
            tag_name = ""
            simple_value = None
            while epos < len(entry):
                ekey, epos = _decode_varint(entry, epos)
                efield = ekey >> 3
                ewire = ekey & 0x7
                if efield == 1 and ewire == 2:
                    tlen, epos = _decode_varint(entry, epos)
                    tag_name = entry[epos : epos + tlen].decode("utf-8")
                    epos += tlen
                elif efield == 2 and ewire == 5:
                    simple_value = struct.unpack("<f", entry[epos : epos + 4])[0]
                    epos += 4
                elif ewire == 0:
                    _, epos = _decode_varint(entry, epos)
                elif ewire == 1:
                    epos += 8
                elif ewire == 2:
                    slen, epos = _decode_varint(entry, epos)
                    epos += slen
                elif ewire == 5:
                    epos += 4
                else:
                    raise ValueError(f"Unsupported wire type in Summary.Value: {ewire}")
            if tag_name and simple_value is not None:
                items.append((tag_name, simple_value))
        elif wire_type == 2:
            length, pos = _decode_varint(payload, pos)
            pos += length
        elif wire_type == 0:
            _, pos = _decode_varint(payload, pos)
        elif wire_type == 1:
            pos += 8
        elif wire_type == 5:
            pos += 4
        else:
            raise ValueError(f"Unsupported wire type in Summary: {wire_type}")
    return items


def read_tfevents(path: Path | str) -> list[dict]:
    """Read and CRC-verify all TensorBoard events in a .tfevents file."""
    data = Path(path).read_bytes()
    pos = 0
    events: list[dict] = []
    while pos < len(data):
        if pos + 12 > len(data):
            raise ValueError("Truncated TFRecord header")
        length_bytes = data[pos : pos + 8]
        length = struct.unpack("<Q", length_bytes)[0]
        length_crc = struct.unpack("<I", data[pos + 8 : pos + 12])[0]
        if masked_crc32c(length_bytes) != length_crc:
            raise ValueError("TFRecord length CRC32C mismatch")
        pos += 12
        if pos + length + 4 > len(data):
            raise ValueError("Truncated TFRecord payload")
        payload = data[pos : pos + length]
        payload_crc = struct.unpack("<I", data[pos + length : pos + length + 4])[0]
        if masked_crc32c(payload) != payload_crc:
            raise ValueError("TFRecord payload CRC32C mismatch")
        pos += length + 4

        epos = 0
        wall_time = 0.0
        step = 0
        file_version = None
        scalars: dict[str, float] = {}
        while epos < len(payload):
            key, epos = _decode_varint(payload, epos)
            field_num = key >> 3
            wire_type = key & 0x7
            if field_num == 1 and wire_type == 1:
                wall_time = struct.unpack("<d", payload[epos : epos + 8])[0]
                epos += 8
            elif field_num == 2 and wire_type == 0:
                step, epos = _decode_varint(payload, epos)
            elif field_num == 3 and wire_type == 2:
                slen, epos = _decode_varint(payload, epos)
                file_version = payload[epos : epos + slen].decode("utf-8")
                epos += slen
            elif field_num == 5 and wire_type == 2:
                slen, epos = _decode_varint(payload, epos)
                for tag_name, val in _decode_summary(payload[epos : epos + slen]):
                    scalars[tag_name] = val
                epos += slen
            elif wire_type == 0:
                _, epos = _decode_varint(payload, epos)
            elif wire_type == 1:
                epos += 8
            elif wire_type == 2:
                slen, epos = _decode_varint(payload, epos)
                epos += slen
            elif wire_type == 5:
                epos += 4
            else:
                raise ValueError(f"Unsupported wire type in Event: {wire_type}")
        events.append(
            dict(
                wall_time=wall_time,
                step=step,
                file_version=file_version,
                scalars=scalars,
            )
        )
    return events


class TensorBoardLogger:
    """Writes CRC-verified TensorBoard scalar events without TensorFlow."""

    def __init__(self, log_dir: Path | str, *, prefix: str = "events.out.tfevents"):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        now = time.time()
        host = socket.gethostname() or "localhost"
        pid = os.getpid()
        unique = int((time.monotonic_ns() // 1000) & 0xFFFFFFFF)
        self.path = self.log_dir / f"{prefix}.{int(now)}.{host}.{pid}.{unique}"
        self._stream = self.path.open("wb")
        header = _encode_event(wall_time=now, step=0, file_version="brain.Event:2")
        self._stream.write(_tfrecord_frame(header))
        self._stream.flush()

    def log_scalars(self, step: int, scalars: dict[str, float], *, wall_time: float | None = None) -> None:
        if self._stream.closed:
            return
        summary_bytes = _encode_summary(scalars)
        if not summary_bytes:
            return
        event = _encode_event(
            wall_time=time.time() if wall_time is None else float(wall_time),
            step=int(step),
            summary=summary_bytes,
        )
        self._stream.write(_tfrecord_frame(event))
        self._stream.flush()

    def flush(self) -> None:
        if not self._stream.closed:
            self._stream.flush()

    def close(self) -> None:
        if not self._stream.closed:
            self._stream.flush()
            self._stream.close()

    def __enter__(self) -> TensorBoardLogger:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
