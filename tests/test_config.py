import pandas as pd

from src import config


def _save_fake(tmp_path, monkeypatch):
    # 실제 data/ 대신 임시 폴더를 쓰도록 바꾼다
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    idx = pd.bdate_range("2023-12-25", "2024-01-10")
    pd.DataFrame({"005930": range(len(idx))}, index=idx).to_parquet(tmp_path / "close.parquet")


def test_load_cuts_test_period(tmp_path, monkeypatch):
    _save_fake(tmp_path, monkeypatch)
    df = config.load("close")
    assert df.index.max() <= pd.Timestamp(config.RESEARCH_END)


def test_load_allow_test_keeps_everything(tmp_path, monkeypatch):
    _save_fake(tmp_path, monkeypatch)
    df = config.load("close", allow_test=True)
    assert df.index.max() == pd.Timestamp("2024-01-10")
