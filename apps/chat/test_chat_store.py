#!/usr/bin/env python3
"""Unit tests for apps.chat.store."""
import sys
import tempfile
import unittest

if "/home/cloud" not in sys.path:
    sys.path.insert(0, "/home/cloud")

from apps.chat.store import ChatStore, chat_key


class _FakeMinioObj:
    def __init__(self, data: bytes):
        self._data = data
        self.closed = False
        self.released = False

    def read(self) -> bytes:
        return self._data

    def close(self):
        self.closed = True

    def release_conn(self):
        self.released = True


class _FakeMinioClient:
    def __init__(self):
        self.buckets = set()
        self.objects = {}

    def bucket_exists(self, bucket):
        return bucket in self.buckets

    def make_bucket(self, bucket):
        self.buckets.add(bucket)

    def put_object(self, bucket, key, data, length, content_type=None):
        self.objects[(bucket, key)] = data.read()

    def get_object(self, bucket, key):
        if (bucket, key) not in self.objects:
            raise KeyError(key)
        return _FakeMinioObj(self.objects[(bucket, key)])


class TestChatStore(unittest.TestCase):
    def test_chat_key_sanitizes(self):
        self.assertEqual(chat_key("user/1:2"), "chats/user_1_2.json")

    def test_local_fallback_roundtrip_and_size_limit(self):
        with tempfile.TemporaryDirectory() as td:
            store = ChatStore(lambda: (None, None), store_dir=td, max_bytes=256)
            empty = store.load("alice")
            self.assertEqual(empty, {"chats": [], "activeId": None, "store": "local"})
            used = store.save("alice", {"chats": [{"id": "c1", "title": "你好"}], "activeId": "c1"})
            self.assertEqual(used, "local")
            loaded = store.load("alice")
            self.assertEqual(loaded["activeId"], "c1")
            self.assertEqual(loaded["chats"][0]["title"], "你好")
            with self.assertRaises(ValueError):
                store.save("alice", {"chats": ["x" * 300], "activeId": None})

    def test_minio_roundtrip_and_bucket_creation(self):
        cli = _FakeMinioClient()
        store = ChatStore(lambda: (cli, "sse-chats"))
        empty = store.load("bob")
        self.assertEqual(empty, {"chats": [], "activeId": None, "store": "minio"})
        self.assertIn("sse-chats", cli.buckets)
        used = store.save("bob", {"chats": [{"id": "m1"}], "activeId": "m1"})
        self.assertEqual(used, "minio")
        self.assertEqual(store.load("bob")["activeId"], "m1")


if __name__ == "__main__":
    unittest.main()
