"""Policy fixtures and array transfers shared by scalar and Etude evaluation."""

import numpy as np
import pytest
import torch

from manabot.backends.torch.arrays import array_fields, transfer
from manabot.backends.torch.policy import sample_rows
from tests.fixtures.layouts import layout
from tests.model.test_inference import _policy


def test_row_sampling_is_independent_of_neighbors_and_preserves_rng() -> None:
    logits = torch.tensor([[1.0, 2.0, -1e8], [3.0, 4.0, -1e8]])
    masks = torch.tensor([[1.0, 1.0, 0.0], [1.0, 1.0, 0.0]])
    before = torch.random.get_rng_state()
    batched = sample_rows((logits).numpy(), (masks).numpy(), [5, 7], False)
    assert batched == [
        sample_rows(
            (logits[i : i + 1]).numpy(), (masks[i : i + 1]).numpy(), [seed], False
        )[0]
        for i, seed in enumerate([5, 7])
    ]
    assert torch.equal(before, torch.random.get_rng_state())
    assert batched[::-1] == sample_rows(
        (logits.flip(0)).numpy(), (masks.flip(0)).numpy(), [7, 5], False
    )
    with pytest.raises(ValueError, match="invalid legal"):
        sample_rows((logits).numpy(), (torch.zeros_like(masks)).numpy(), [5, 7], False)


@pytest.mark.parametrize("semantic", [False, True])
@pytest.mark.parametrize("live_tokens", [False, True])
def test_packed_transfer_copies_slabs_and_grouped_extras(
    semantic: bool, live_tokens: bool
) -> None:
    case = _policy(semantic=semantic)
    host = case.agent.prepare(
        case.obs, layout=layout(bucketed=True, live_tokens=live_tokens)
    )
    arrays = array_fields(host, np.ndarray)
    device, transferred, copies = transfer(host, "meta")
    assert host.bucket_needs is not None and device.bucket_needs is host.bucket_needs
    for batch in (host, device):
        assert (batch.live_index is not None) == live_tokens
        assert (batch.live_offsets is not None) == live_tokens
    assert (host.programs is not None) == semantic
    slab_type = host.slab_type
    assert slab_type is not None
    slabs: dict[int, int] = {}
    extra_bytes = 0
    for value in arrays.values():
        if isinstance(value.base, slab_type):
            slabs[id(value.base)] = memoryview(value.base).nbytes
        else:
            extra_bytes += value.nbytes
    assert transferred == sum(slabs.values()) + extra_bytes
    moved = array_fields(device, torch.Tensor)
    assert {
        key: (value.shape, value.dtype, value.device.type)
        for key, value in moved.items()
    } == {
        key: (torch.Size(value.shape), torch.from_numpy(value).dtype, "meta")
        for key, value in arrays.items()
    }
    # The native slab and Python program arrays have independent dtype groups.
    groups: dict[tuple[bool, torch.dtype], set[int]] = {}
    for key, value in moved.items():
        if value.numel():
            group = (key.startswith("/programs/"), value.dtype)
            groups.setdefault(group, set()).add(value.untyped_storage()._cdata)
    assert copies == len(groups)
    assert all(len(storages) == 1 for storages in groups.values())
    assert copies == len(set().union(*groups.values()))
    shared, transferred, copies = transfer(host, "cpu")
    assert (transferred, copies) == (0, 0)
    cpu = array_fields(shared, torch.Tensor)
    for key, value in cpu.items():
        source = arrays[key]
        np.testing.assert_array_equal(value.numpy(), source)
        if source.size:
            if value.is_floating_point():
                assert value.data_ptr() % 64 == 0
            if isinstance(source.base, slab_type):
                assert source.flags.writeable
                assert np.shares_memory(value.numpy(), source)
