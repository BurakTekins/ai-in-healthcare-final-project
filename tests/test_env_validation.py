"""Check setup diagnostics and the upper terminal boundary without training."""

from pathlib import Path

import pytest

from bgp.simglucose.analysis.risk import magni_risk_index

from src.env import BGEnv


def test_missing_upstream_root_has_setup_instructions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Explain how to load local settings instead of exposing a bare KeyError."""
    monkeypatch.delenv("RL4BG_ROOT", raising=False)
    with pytest.raises(RuntimeError, match="RL4BG_ROOT.*env-file.*README"):
        BGEnv("adult#001", 0, None).reset()


@pytest.mark.parametrize("root", ["", " ", "\t"])
def test_blank_upstream_root_has_setup_instructions(
    monkeypatch: pytest.MonkeyPatch, root: str
) -> None:
    """Do not interpret an empty root as the current working directory."""
    monkeypatch.setenv("RL4BG_ROOT", root)
    with pytest.raises(RuntimeError, match="RL4BG_ROOT.*env-file.*README"):
        BGEnv("adult#001", 0, None).reset()


@pytest.mark.parametrize("root_kind", ["missing", "file", "empty_directory"])
def test_invalid_upstream_root_has_setup_instructions(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, root_kind: str
) -> None:
    """Reject missing paths and directories without the bundled patient table."""
    root = tmp_path / "upstream"
    if root_kind == "file":
        root.write_text("not a checkout", encoding="utf-8")
    elif root_kind == "empty_directory":
        root.mkdir()
    monkeypatch.setenv("RL4BG_ROOT", str(root))
    with pytest.raises(FileNotFoundError, match="RL4BG_ROOT.*README"):
        BGEnv("adult#001", 0, None).reset()


@pytest.mark.parametrize("mode", ["training", "evaluation", "transfer"])
@pytest.mark.parametrize("bg", [999.0, 1000.0, 1001.0])
def test_upper_terminal_boundary_and_rewards(
    monkeypatch: pytest.MonkeyPatch, mode: str, bg: float
) -> None:
    """Feed synthetic minute samples through real aggregation/reward logic."""
    env = BGEnv("adult#001", 0, None)
    env.set_reward_mode(mode)
    env.reset()

    def synthetic_minute(
        action: object, cho: object
    ) -> tuple[float, float, float, float]:
        """Supply a boundary sample; this is not a physiological rollout."""
        return 0.0, 0.0, bg, bg

    monkeypatch.setattr(env.upstream.env, "mini_step", synthetic_minute)
    _, reward, terminated, truncated, info = env.step(0.0)
    assert info["bg"] == pytest.approx(bg)
    assert terminated is (bg > 1000)
    assert truncated is False
    expected = -magni_risk_index([info["bg"]])
    if mode == "training" and terminated:
        expected -= 100000
    elif mode == "transfer":
        expected += 100
    assert reward == pytest.approx(expected)
    if mode == "evaluation" and terminated:
        _, following_reward, following_done, _, following_info = env.step(0.0)
        assert following_done is True
        assert following_info["bg"] == pytest.approx(bg)
        assert following_reward == pytest.approx(expected)
