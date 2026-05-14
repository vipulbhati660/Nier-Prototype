"""
NIER Network Packet Protocol
-----------------------------
Two packet types are used over UDP:

  KEYPOINT packet  (type=0x01):
    [1B type][4B seq][4B timestamp_ms][1B flags][N bytes payload]

  REFRESH packet   (type=0x02):
    [1B type][4B seq][4B timestamp_ms][1B flags][2B chunk_idx][2B total_chunks][N bytes jpeg_data]

Flags byte:
  bit 0: has_jacobians
  bit 1: has_occlusion
  bit 2: is_reference_refresh
  bit 3: request_refresh (receiver → sender, piggybacked)
"""

import struct
import time
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Optional


class PacketType(IntEnum):
    KEYPOINT = 0x01
    REFRESH  = 0x02
    ACK      = 0x03   # receiver → sender feedback


class PacketFlags(IntEnum):
    HAS_JACOBIANS   = 0x01
    HAS_OCCLUSION   = 0x02
    IS_REFRESH      = 0x04
    REQUEST_REFRESH = 0x08


KEYPOINT_HEADER = struct.Struct("!BIIBxx")  # type, seq, ts_ms, flags, 2 pad
REFRESH_HEADER  = struct.Struct("!BIIBHH")  # type, seq, ts_ms, flags, chunk_idx, total_chunks
ACK_HEADER      = struct.Struct("!BIIB")    # type, seq, ts_ms, flags


@dataclass
class KeypointPacket:
    seq:         int
    timestamp_ms: int
    flags:       int
    payload:     bytes          # encoded keypoint bytes

    type: int = field(default=PacketType.KEYPOINT, init=False)

    def serialize(self) -> bytes:
        header = KEYPOINT_HEADER.pack(
            self.type, self.seq, self.timestamp_ms, self.flags
        )
        return header + self.payload

    @classmethod
    def deserialize(cls, data: bytes) -> "KeypointPacket":
        hdr_size = KEYPOINT_HEADER.size
        ptype, seq, ts, flags, *_ = KEYPOINT_HEADER.unpack(data[:hdr_size])
        assert ptype == PacketType.KEYPOINT
        return cls(seq=seq, timestamp_ms=ts, flags=flags, payload=data[hdr_size:])


@dataclass
class RefreshPacket:
    seq:          int
    timestamp_ms: int
    flags:        int
    chunk_idx:    int
    total_chunks: int
    jpeg_data:    bytes

    type: int = field(default=PacketType.REFRESH, init=False)

    def serialize(self) -> bytes:
        header = REFRESH_HEADER.pack(
            self.type, self.seq, self.timestamp_ms, self.flags,
            self.chunk_idx, self.total_chunks
        )
        return header + self.jpeg_data

    @classmethod
    def deserialize(cls, data: bytes) -> "RefreshPacket":
        hdr_size = REFRESH_HEADER.size
        ptype, seq, ts, flags, cidx, total = REFRESH_HEADER.unpack(data[:hdr_size])
        assert ptype == PacketType.REFRESH
        return cls(seq=seq, timestamp_ms=ts, flags=flags,
                   chunk_idx=cidx, total_chunks=total,
                   jpeg_data=data[hdr_size:])


@dataclass
class AckPacket:
    seq:          int
    timestamp_ms: int
    flags:        int           # REQUEST_REFRESH bit piggybacks here

    type: int = field(default=PacketType.ACK, init=False)

    def serialize(self) -> bytes:
        return ACK_HEADER.pack(self.type, self.seq, self.timestamp_ms, self.flags)

    @classmethod
    def deserialize(cls, data: bytes) -> "AckPacket":
        ptype, seq, ts, flags = ACK_HEADER.unpack(data[:ACK_HEADER.size])
        assert ptype == PacketType.ACK
        return cls(seq=seq, timestamp_ms=ts, flags=flags)


def parse_packet(data: bytes):
    """Auto-dispatch to correct packet type."""
    if not data:
        return None
    ptype = data[0]
    if ptype == PacketType.KEYPOINT:
        return KeypointPacket.deserialize(data)
    elif ptype == PacketType.REFRESH:
        return RefreshPacket.deserialize(data)
    elif ptype == PacketType.ACK:
        return AckPacket.deserialize(data)
    else:
        raise ValueError(f"Unknown packet type: {ptype:#x}")


def now_ms() -> int:
    return int(time.monotonic() * 1000)


class LossDetector:
    """
    Tracks received sequence numbers and detects gaps.
    NIER uses this to decide when to interpolate or freeze.
    """

    def __init__(self, window: int = 64):
        self.window = window
        self._received: set[int] = set()
        self._last_seq: Optional[int] = None
        self.total_received = 0
        self.total_lost = 0

    def record(self, seq: int) -> list[int]:
        """
        Record a received packet. Returns list of lost sequence numbers
        detected in the gap (if any).
        """
        lost = []
        if self._last_seq is not None:
            if seq > self._last_seq:
                gap = seq - self._last_seq - 1
            else:
            # Wrapped around 2^32
                gap = (seq + 2**32) - self._last_seq - 1
        
            if 0 < gap < self.window:
                for s in range(self._last_seq + 1, seq):
                    lost.append(s % (2**32))
                self.total_lost += len(lost)
    
        self._received.add(seq)
        self._last_seq = seq
        self.total_received += 1
        #     gap = (seq - self._last_seq - 1) % (2**32)
        #     if 0 < gap < self.window:
        #         lost = list(range(self._last_seq + 1, seq))
        #         self.total_lost += len(lost)
        # self._received.add(seq)
        # self._last_seq = seq
        # self.total_received += 1
        # Trim set
        if len(self._received) > self.window * 2:
            cutoff = seq - self.window
            self._received = {s for s in self._received if s >= cutoff}
        return lost

    @property
    def loss_rate(self) -> float:
        total = self.total_received + self.total_lost
        return self.total_lost / total if total > 0 else 0.0


class RefreshReassembler:
    """
    Reassembles chunked REFRESH packets back into a full JPEG frame.
    NIER chunks large reference frames to stay under UDP MTU (~1400 bytes).
    """

    def __init__(self):
        self._chunks: dict[int, dict[int, bytes]] = {}   # seq → {chunk_idx: data}
        self._totals: dict[int, int] = {}

    def add_chunk(self, pkt: RefreshPacket) -> Optional[bytes]:
        """
        Add a chunk. Returns the complete JPEG bytes when all chunks
        for this seq have arrived, otherwise None.
        """
        seq = pkt.seq
        if seq not in self._chunks:
            self._chunks[seq] = {}
            self._totals[seq] = pkt.total_chunks

        self._chunks[seq][pkt.chunk_idx] = pkt.jpeg_data

        if len(self._chunks[seq]) == self._totals[seq]:
            # All chunks received — assemble
            jpeg = b"".join(
                self._chunks[seq][i] for i in range(self._totals[seq])
            )
            del self._chunks[seq]
            del self._totals[seq]
            return jpeg

        return None

    def has_pending(self) -> bool:
        return bool(self._chunks)
