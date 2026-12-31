import numpy as np
import pytest
from color16.raw_episode import RawEpisode, read, FIELDS


def test_round_trip(tmp_path):
    path = tmp_path / "raw"
    writer = RawEpisode(path, 3)
    batch = {k: np.zeros((1,*shape), dtype) for k,(dtype,shape) in FIELDS.items()}
    for step in range(3):
        for x in batch.values():
            x.fill(step)
        writer.append(step, batch, batch["action"])
    writer.close(complete=True)
    rows = read(path, 3)
    for x in rows.values():
        assert all((x[i] == i).all() for i in range(3))
    with pytest.raises(ValueError):
        read(path, 2)
    with (path/"front.bin").open("ab") as f:
        f.write(b"x")
    with pytest.raises(ValueError, match="size"):
        read(path, 3)


def test_reject_reset_and_missing_frames(tmp_path):
    path = tmp_path / "raw"
    writer = RawEpisode(path, 3)
    with pytest.raises(ValueError):
        writer.append(1, {}, None)
    writer.close(complete=False)
    assert not (path/"manifest.json").exists()
    with pytest.raises(FileExistsError):
        RawEpisode(path, 3)
