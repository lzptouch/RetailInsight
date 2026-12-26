"""模型工件持久化（对齐计划 P0-3）：训练 → 落盘 → 可追溯 → 可复用。

对齐工业基线「模型注册/版本」的最小实现（40 行内，刻意不引 MLflow ——
当前 4 个模型、规则化选型，重框架是负资产，见对齐计划 §六）：

- 工件落盘 ``data/models/<name>_<window>.pkl``（joblib），window = 训练数据窗口，
  文件名本身即版本号 —— 窗口不变则复用，窗口变了自然产生新工件；
- ``save_artifact`` 返回 ``{"file", "sha256", "train_window"}``，
  调用方写入 metrics json 的 ``model_artifact`` 块 —— 「这次 dashboard 里的分数
  是哪个模型算的」从此可回答（文件名 + 哈希 + 训练窗口三要素）；
- ``load_artifact`` 供 ``--reuse-model`` 复用：窗口匹配才加载，不匹配返回 None
  走重训，避免「数据变了模型没变」的静默错位。

注意：``data/models/`` 在 .gitignore 中（同 raw/interim/marts），
工件是**可复现产物**，可追溯性靠 metrics json 里的哈希而非 git。
"""
import hashlib

import joblib

from retailinsight.settings import MODELS_DIR


def _sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_artifact(name: str, window: str, payload: dict) -> dict:
    """落盘模型工件，返回可写入 metrics 的追溯信息。

    参数
    ----
    name:   工件名（如 ``churn_gbdt`` / ``cluster_kmeans``）
    window: 训练数据窗口标识（如 ``20210401-20211001`` / ``20220731``）
    payload: 任意可 pickle 的 dict，约定含 ``model`` 与 ``train_window`` 键
    """
    path = MODELS_DIR / f"{name}_{window}.pkl"
    joblib.dump(payload, path)
    return {"file": path.name, "sha256": _sha256(path),
            "train_window": payload.get("train_window")}


def load_artifact(name: str, window: str) -> dict | None:
    """加载工件；文件不存在返回 None（调用方退回重训路径）。"""
    path = MODELS_DIR / f"{name}_{window}.pkl"
    if not path.exists():
        return None
    return joblib.load(path)
