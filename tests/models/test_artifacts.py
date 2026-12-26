"""模型工件持久化的单元测试（对齐计划 P0-3）。

验收点（对应计划表 P0-3 行）：
- 工件落盘 ``data/models/<name>_<window>.pkl`` 且可原样加载（roundtrip）；
- 返回的追溯信息含文件名、sha256（与文件实际内容一致）、训练窗口；
- 窗口不匹配 / 工件不存在时 ``load_artifact`` 返回 None（调用方退回重训），
  绝不抛异常 —— 复用路径必须「静默降级为训练」而不是崩。
"""
import hashlib

from retailinsight.models.artifacts import load_artifact, save_artifact
from retailinsight.settings import MODELS_DIR


def _sha256_of(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_save_load_roundtrip():
    payload = {"model": {"fake": "estimator"}, "params": {"lr": 0.05},
               "train_window": ["2021-04-01", "2021-10-01"]}
    info = save_artifact("test_roundtrip", "20210401-20211001", payload)

    assert info["file"] == "test_roundtrip_20210401-20211001.pkl"
    assert info["train_window"] == ["2021-04-01", "2021-10-01"]
    path = MODELS_DIR / info["file"]
    assert path.exists()
    assert info["sha256"] == _sha256_of(path)

    loaded = load_artifact("test_roundtrip", "20210401-20211001")
    assert loaded == payload


def test_load_missing_returns_none():
    assert load_artifact("no_such_model", "19990101-19990101") is None


def test_sha256_changes_with_content():
    """哈希是追溯的核心：内容变了哈希必须变（工件被覆盖时能发现）。"""
    info1 = save_artifact("test_hash", "w1", {"v": 1})
    info2 = save_artifact("test_hash", "w1", {"v": 2})
    assert info1["sha256"] != info2["sha256"]
