"""Parser/serializer roundtrips and edge cases."""
import pytest

from miniredis.resp import (
    Error, ProtocolError, RespParser, SimpleString, encode,
)


def test_simple_string_roundtrip():
    assert encode(SimpleString("OK")) == b"+OK\r\n"


def test_error_encoding():
    assert encode(Error("ERR bad")) == b"-ERR bad\r\n"


def test_integer():
    assert encode(0) == b":0\r\n"
    assert encode(-42) == b":-42\r\n"


def test_bool_treated_as_int():
    # Guard: Python bool is subclass of int; must not emit as bulk.
    assert encode(True) == b":1\r\n"
    assert encode(False) == b":0\r\n"


def test_bulk_string():
    assert encode(b"foo") == b"$3\r\nfoo\r\n"
    assert encode(b"") == b"$0\r\n\r\n"


def test_nil_bulk():
    assert encode(None) == b"$-1\r\n"


def test_array():
    assert encode([b"SET", b"k", b"v"]) == b"*3\r\n$3\r\nSET\r\n$1\r\nk\r\n$1\r\nv\r\n"


def test_parse_simple_set():
    p = RespParser()
    p.feed(b"*3\r\n$3\r\nSET\r\n$1\r\nk\r\n$1\r\nv\r\n")
    assert p.try_parse() == [b"SET", b"k", b"v"]
    assert p.try_parse() is None  # buffer now empty


def test_parse_incremental():
    """Bytes trickle in one at a time; parser must never yield until complete."""
    frame = b"*2\r\n$4\r\nPING\r\n$5\r\nhello\r\n"
    p = RespParser()
    for i, byte in enumerate(frame):
        p.feed(bytes([byte]))
        got = p.try_parse()
        if i < len(frame) - 1:
            assert got is None, f"early yield at byte {i}"
        else:
            assert got == [b"PING", b"hello"]


def test_parse_pipelined():
    p = RespParser()
    p.feed(b"*1\r\n$4\r\nPING\r\n*1\r\n$4\r\nPING\r\n")
    assert p.try_parse() == [b"PING"]
    assert p.try_parse() == [b"PING"]
    assert p.try_parse() is None


def test_parse_bulk_with_binary_value():
    """Values may contain arbitrary bytes including CRLF."""
    body = b"\x00\r\n\xff\x01"
    frame = b"*3\r\n$3\r\nSET\r\n$1\r\nk\r\n$" + str(len(body)).encode() + b"\r\n" + body + b"\r\n"
    p = RespParser()
    p.feed(frame)
    assert p.try_parse() == [b"SET", b"k", body]


def test_reject_negative_bulk_length():
    p = RespParser()
    p.feed(b"*1\r\n$-2\r\n")
    with pytest.raises(ProtocolError):
        p.try_parse()


def test_reject_non_array_top_level():
    p = RespParser()
    p.feed(b"+OK\r\n")
    with pytest.raises(ProtocolError):
        p.try_parse()
