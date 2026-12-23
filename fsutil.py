"""Streaming reader for huge top-level JSON arrays (stdlib only)."""
import json


def iter_json_array(path, chunk_size=1 << 22, max_obj_bytes=64 << 20):
    """Yield the objects of a very large JSON array without loading it all.

    Handles the '[ {..}, {..}, ... ]' layout (compact or pretty-printed).
    """
    dec = json.JSONDecoder()
    with open(path, "r", encoding="utf-8-sig", errors="replace") as f:
        buf = ""
        started = False
        pos = 0
        eof = False
        while True:
            if not eof:
                chunk = f.read(chunk_size)
                if chunk:
                    buf += chunk
                else:
                    eof = True
            if not started:
                while pos < len(buf) and buf[pos] in " \r\n\t":
                    pos += 1
                if pos >= len(buf):
                    if eof:
                        return
                    buf, pos = "", 0
                    continue
                if buf[pos] != "[":
                    raise ValueError("input is not a JSON array")
                started = True
                pos += 1
            while True:
                n = len(buf)
                while pos < n and buf[pos] in " \r\n\t,":
                    pos += 1
                if pos >= n:
                    break
                if buf[pos] == "]":
                    return
                try:
                    obj, end = dec.raw_decode(buf, pos)
                except json.JSONDecodeError:
                    if len(buf) - pos > max_obj_bytes:
                        raise ValueError(
                            "unparseable object at buffer offset %d (%.1f MB pending)"
                            % (pos, (len(buf) - pos) / 1e6)
                        )
                    break
                yield obj
                pos = end
            if eof:
                return
            if pos > (1 << 22):
                buf = buf[pos:]
                pos = 0
