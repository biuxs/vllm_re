"""通过真实的 MPClient、ZeroMQ 和两个 EngineCore 进程验证路由，只替换 GPU 执行器。"""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from src.data import KVManager, Sequence
from src.sampling_params import SamplingParams


class _CPUExecutor:
    def init_kv(self):
        return KVManager(num_blocks=5, block_size=4, prefix_backend="hash")

    def run(self, batch):
        return len(batch.prefills), len(batch.decodes)

    def read_samples(self, n_p, n_d):
        return [7] * n_p, [7] * n_d

    def destroy(self):
        pass


def _run_cpu_replica(**kwargs):
    from src.control.mp_client import run_engine_core_proc

    with patch("src.control.core.create_executor", return_value=_CPUExecutor()):
        run_engine_core_proc(**kwargs)


def test_mp_routes_to_reporting_rank_and_tracks_eviction(monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    if not pytest.importorskip("zmq").has("ipc"):
        pytest.skip("ZeroMQ build lacks IPC support")
    from src.control import mp_client

    monkeypatch.setattr(mp_client, "run_engine_core_proc", _run_cpu_replica)
    config = SimpleNamespace(
        dp_size=2,
        tp_size=1,
        pp_size=1,
        device_ids=None,
        nccl_port=29500,
        dp_routing="prefix",
        dp_routing_load_weight=0.5,
        dp_routing_max_imbalance=16,
        block_size=4,
        prefix_backend="hash",
        max_num_seqs=4,
        max_num_batched_tokens=8,
        mix_prefill_decode=True,
        enable_zos=False,
    )
    client = mp_client.MPClient(
        config, eos_token_id=-1, device=torch.device("cpu"), dtype=torch.float32
    )
    try:
        # 先分别预热两个副本，再倒序访问，最后用新前缀挤掉副本 1 的缓存。
        for i, group in enumerate([0, 1, 1, 0, 2, 1]):
            seq = Sequence.from_prompt(
                [group] * 16 + [i], block_size=4, sampling=SamplingParams(max_tokens=2)
            )
            client.add_request(seq)
            outputs = []
            while client.has_unfinished():
                batch, _ = client.step()
                outputs.extend(batch)
            assert outputs[-1].is_finished and outputs[-1].seq_id == seq.seq_id
            assert [t for out in outputs for t in out.new_token_ids] == [7, 7]
            if i == 2:
                assert [r["routed"] for r in client.stats()["replicas"]] == [1, 2]

        stats = client.stats()
        assert stats["actual_query_tokens"] == 6 * 17
        assert stats["actual_hit_tokens"] == stats["predicted_hit_tokens"] == 32
        assert [r["actual_hit_tokens"] for r in stats["replicas"]] == [16, 16]
        assert [r["cached_blocks"] for r in stats["replicas"]] == [4, 4]
        assert [r["routed"] for r in stats["replicas"]] == [3, 3]
    finally:
        client.destroy()
