# SPDX-License-Identifier: Apache-2.0
"""
Unit tests for FS-native startup adoption (``scan_adoptable_files``).

Adoption re-seeds byte accounting and eviction from object files a previous
server lifetime left on disk. The scan must accept exactly the completed
object files (atomically renamed to their final ``.data`` names), skip temp
and foreign files, and report results in mtime order (oldest first) so the
caller seeds LRU age correctly.
"""

# Standard
import os
import select

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.distributed.api import ObjectKey
from lmcache.v1.distributed.internal_api import L2AdapterListener
from lmcache.v1.distributed.key_codec import encode_fs_filename
from lmcache.v1.distributed.l2_adapters import create_l2_adapter
from lmcache.v1.distributed.l2_adapters.fs_native_l2_adapter import (
    FSNativeL2AdapterConfig,
    scan_adoptable_files,
)
from lmcache.v1.memory_management import (
    MemoryFormat,
    MemoryObjMetadata,
    TensorMemoryObj,
)

try:
    # First Party
    from lmcache.lmcache_fs import LMCacheFSClient
except ImportError:
    LMCacheFSClient = None  # type: ignore[assignment,misc]


def _make_key(chunk_hash: bytes, cache_salt: str = "") -> ObjectKey:
    return ObjectKey(
        chunk_hash=chunk_hash,
        model_name="meta-llama/Llama-3",
        kv_rank=42,
        object_group_id=1,
        cache_salt=cache_salt,
    )


def _write(path, payload: bytes, mtime: float) -> None:
    with open(path, "wb") as f:
        f.write(payload)
    os.utime(path, (mtime, mtime))


class TestScanAdoptableFiles:
    def test_adopts_only_complete_objects_in_mtime_order(self, tmp_path):
        old_key = _make_key(b"\x01" * 4)
        new_key = _make_key(b"\x02" * 4, cache_salt="alice")
        _write(tmp_path / encode_fs_filename(old_key), b"x" * 10, mtime=100.0)
        _write(tmp_path / encode_fs_filename(new_key), b"y" * 20, mtime=200.0)

        # Skipped: foreign file, in-progress temp file, temp sub-dir contents.
        _write(tmp_path / "notes.txt", b"junk", mtime=50.0)
        _write(tmp_path / "partial.data.tmp", b"junk", mtime=50.0)
        tmp_dir = tmp_path / "tmp"
        tmp_dir.mkdir()
        _write(tmp_dir / encode_fs_filename(old_key), b"junk", mtime=50.0)

        found = scan_adoptable_files(str(tmp_path))

        assert [(key, size) for key, size, _mtime in found] == [
            (old_key, 10),
            (new_key, 20),
        ]
        mtimes = [mtime for _key, _size, mtime in found]
        assert mtimes == sorted(mtimes)

    def test_missing_directory_adopts_nothing(self, tmp_path):
        assert scan_adoptable_files(str(tmp_path / "absent")) == []

    def test_undecodable_data_file_is_skipped(self, tmp_path):
        _write(tmp_path / "just-one-field.data", b"junk", mtime=10.0)
        assert scan_adoptable_files(str(tmp_path)) == []


def _make_memory_obj(num_floats: int) -> TensorMemoryObj:
    metadata = MemoryObjMetadata(
        shape=torch.Size([num_floats]),
        dtype=torch.float32,
        address=0,
        phy_size=num_floats * 4,
        fmt=MemoryFormat.KV_2LTD,
        ref_count=1,
    )
    return TensorMemoryObj(
        torch.zeros(num_floats, dtype=torch.float32), metadata, parent_allocator=None
    )


class _Tracker(L2AdapterListener):
    """Tracks the keys an eviction policy would still offer for eviction."""

    def __init__(self) -> None:
        self.keys: set[ObjectKey] = set()

    def on_l2_keys_stored(self, keys: list[ObjectKey], sizes: list[int]) -> None:
        self.keys.update(keys)

    def on_l2_keys_accessed(self, keys: list[ObjectKey]) -> None:
        pass

    def on_l2_keys_deleted(self, keys: list[ObjectKey]) -> None:
        self.keys.difference_update(keys)


@pytest.mark.skipif(LMCacheFSClient is None, reason="native FS extension is not built")
class TestAdoptedKeyAccounting:
    """Adopted keys must behave like keys this process stored: deleting one
    frees its bytes, and storing one again does not count it twice. Otherwise
    usage stays above the eviction watermark however much is evicted."""

    _SIZES = (256, 512, 1024)

    @pytest.fixture
    def adopted(self, tmp_path):
        config = FSNativeL2AdapterConfig(
            str(tmp_path), num_workers=1, max_capacity_gb=1
        )
        keys = [_make_key(bytes([i]) * 4) for i in range(len(self._SIZES))]
        writer = create_l2_adapter(config)
        try:
            writer.submit_store_task(keys, [_make_memory_obj(n) for n in self._SIZES])
            assert select.select([writer.get_store_event_fd()], [], [], 5.0)[0]
        finally:
            writer.close()
        adapter = create_l2_adapter(config)
        tracker = _Tracker()
        adapter.register_listener(tracker)
        try:
            assert adapter.adopt_existing_keys() == len(keys)
            yield adapter, tracker, keys
        finally:
            adapter.close()

    def test_deleting_adopted_key_frees_its_bytes(self, adopted):
        adapter, tracker, keys = adopted
        total = sum(self._SIZES) * 4
        assert adapter.get_usage().total_bytes_used == total
        assert tracker.keys == set(keys)

        adapter.delete([keys[1]])

        assert adapter.get_usage().total_bytes_used == total - self._SIZES[1] * 4
        assert tracker.keys == {keys[0], keys[2]}

    def test_adopted_key_is_counted_once(self, adopted):
        adapter, _tracker, keys = adopted
        total = sum(self._SIZES) * 4

        adapter.submit_store_task([keys[0]], [_make_memory_obj(self._SIZES[0])])
        assert select.select([adapter.get_store_event_fd()], [], [], 5.0)[0]
        assert adapter.get_usage().total_bytes_used == total

        assert adapter.adopt_existing_keys() == 0
        assert adapter.get_usage().total_bytes_used == total
