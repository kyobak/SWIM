"""최종 테스트 스크립트의 안전장치 테스트 (테스트 구간은 열지 않는다)."""
import pytest

from experiments import final_test


def test_refuses_without_frozen(monkeypatch):
    monkeypatch.setattr(final_test, "FROZEN", None)
    monkeypatch.setattr("sys.argv", ["final_test"])
    with pytest.raises(SystemExit):
        final_test.main()


def test_refuses_second_run(monkeypatch, tmp_path):
    done = tmp_path / "test_result.json"
    done.write_text("{}")
    monkeypatch.setattr(final_test, "OUT", done)
    monkeypatch.setattr(final_test, "FROZEN", {"strategy": "low_vol_252", "rebalance": 21,
                                               "band": 0.2, "cost": 0.002})
    monkeypatch.setattr("sys.argv", ["final_test", "--open-test"])
    with pytest.raises(SystemExit, match="이미 실행"):
        final_test.main()


def test_unknown_strategy(monkeypatch):
    monkeypatch.setattr(final_test, "FROZEN", {"strategy": "없음", "rebalance": 21,
                                               "band": 0.2, "cost": 0.002})
    monkeypatch.setattr("sys.argv", ["final_test"])
    with pytest.raises(SystemExit, match="알 수 없는 전략"):
        final_test.main()
