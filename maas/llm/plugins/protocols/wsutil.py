"""Minimal RFC6455 server-side WebSocket connection over an http.server handler socket."""
from __future__ import annotations

import base64
import hashlib
import json
import struct
import threading

_WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


class WSConn:
    def __init__(self, handler):
        self.handler = handler
        self.rfile = handler.rfile
        self.wfile = handler.wfile
        self._send_lock = threading.Lock()

    @classmethod
    def upgrade(cls, handler) -> "WSConn | None":
        key = handler.headers.get("Sec-WebSocket-Key")
        if not key:
            return None
        accept = base64.b64encode(hashlib.sha1((key + _WS_GUID).encode()).digest()).decode()
        resp = ("HTTP/1.1 101 Switching Protocols\r\n"
                "Upgrade: websocket\r\n"
                "Connection: Upgrade\r\n"
                f"Sec-WebSocket-Accept: {accept}\r\n\r\n").encode()
        handler.wfile.write(resp)
        handler.wfile.flush()
        handler.close_connection = True
        return cls(handler)

    def _read_exact(self, n: int) -> bytes:
        buf = b""
        while len(buf) < n:
            chunk = self.rfile.read(n - len(buf))
            if not chunk:
                raise EOFError
            buf += chunk
        return buf

    def recv(self) -> tuple[int, bytes]:
        b = self._read_exact(2)
        b1, b2 = b[0], b[1]
        fin = (b1 & 0x80) != 0
        opcode = b1 & 0x0F
        masked = (b2 & 0x80) != 0
        ln = b2 & 0x7F
        if ln == 126:
            ln = struct.unpack("!H", self._read_exact(2))[0]
        elif ln == 127:
            ln = struct.unpack("!Q", self._read_exact(8))[0]
        mask = self._read_exact(4) if masked else b""
        data = self._read_exact(ln)
        if masked:
            data = bytes(c ^ mask[i % 4] for i, c in enumerate(data))
        # client frames must be unfragmented for the small JSON protocol; handle continuation minimally
        while not fin:
            fin2, data2 = self.recv()
            data += data2
            if fin2:
                break
        return opcode, data

    def send(self, opcode: int, payload: bytes):
        with self._send_lock:
            self._send_unlocked(opcode, payload)

    def _send_unlocked(self, opcode: int, payload: bytes):
        b1 = 0x80 | (opcode & 0x0F)
        ln = len(payload)
        if ln < 126:
            hdr = struct.pack("!BB", b1, ln)
        elif ln < 65536:
            hdr = struct.pack("!BBH", b1, 126, ln)
        else:
            hdr = struct.pack("!BBQ", b1, 127, ln)
        self.wfile.write(hdr + payload)
        self.wfile.flush()

    def send_json(self, obj: dict):
        self.send(1, json.dumps(obj, ensure_ascii=False).encode("utf-8"))

    def recv_json(self, timeout: float | None = None):
        try:
            sock = self.handler.connection
            if timeout is not None:
                sock.settimeout(timeout)
            while True:
                op, data = self.recv()
                if op == 8:       # close
                    return None
                if op == 9:       # ping
                    self.send(10, data)
                    continue
                if op == 10:
                    continue
                if op in (1, 2):
                    try:
                        obj = json.loads(data.decode("utf-8", "replace"))
                        return obj if isinstance(obj, dict) else None
                    except Exception:
                        return None
        except (EOFError, OSError, ConnectionError, ValueError):
            return None
