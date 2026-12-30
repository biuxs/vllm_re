import pytest

from src.control.scheduler import Scheduler
from src.data import KVManager, Sequence
from src.sampling_params import SamplingParams


@pytest.fixture
def scheduler():
    return Scheduler(
        KVManager(num_blocks=8, block_size=4, prefix_backend="hash"),
        max_num_seqs=4,
        max_num_batched_tokens=8,
        eos_token_id=-1,
    )


def test_mixed_batch_fills_budget_across_prompts(scheduler):
    active = Sequence.from_prompt([10, 11, 12], block_size=4)
    scheduler.add(active)
    scheduler.update(scheduler.schedule(), [13], [])

    for length in (2, 3, 7):
        scheduler.add(Sequence.from_prompt(list(range(length)), block_size=4))

    batch = scheduler.schedule()
    assert batch.decodes == [active]
    assert active.num_scheduled_tokens == 1
    assert [s.num_scheduled_tokens for s in batch.prefills] == [2, 3, 2]
    assert [s.need_sample for s in batch.prefills] == [True, True, False]

    scheduler.update(batch, [20, 21, -1], [14])
    tail = batch.prefills[-1]
    assert tail.num_cached_tokens == 2
    assert tail.num_completion_tokens == 0
    assert scheduler.schedule().to_wire().prefills[0].token_ids == [2, 3, 4, 5, 6]


@pytest.mark.parametrize("prompt_length, expected_hit", [(3, 0), (4, 4)])
def test_prefix_requires_a_full_page_of_computed_kv(scheduler, prompt_length, expected_hit):
    # 3 个输入加 1 个采样结果刚好占满一页，但最后一个 token 尚未做前向。
    first = Sequence.from_prompt(
        list(range(prompt_length)), block_size=4, sampling=SamplingParams(max_tokens=1)
    )
    scheduler.add(first)
    scheduler.update(scheduler.schedule(), [prompt_length], [])
    assert first.is_finished

    second = Sequence.from_prompt([0, 1, 2, 3, 4], block_size=4)
    scheduler.add(second)
    batch = scheduler.schedule()
    assert second.num_cached_tokens == expected_hit
    assert batch.to_wire().prefills[0].token_ids == second.token_ids[expected_hit:]
