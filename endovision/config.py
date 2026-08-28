"""설정 로딩·run 디렉터리 관리.

계약(구현계획 §5):
  runs/<exp_id>/
    00_frames/  01_topology/  02_lesion/  03_geometry/
    04_lesion_db/  05_report/  06_depth_eval/(T1 정량 — 독립 실행 가능)
    config.yaml(스냅샷)  state.json

run 단위 재현성: init_run() 이 병합 완료된 설정 전체를 run 디렉터리에
스냅샷으로 기록하고, 이후 모든 스테이지는 스냅샷만 읽는다.
"""

from __future__ import annotations

import copy
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

STAGE_DIRS = {
    "s00_frames": "00_frames",
    "s01_topology": "01_topology",
    "s02_lesion": "02_lesion",
    "s03_geometry": "03_geometry",
    "s04_lesion_db": "04_lesion_db",
    "s05_report": "05_report",
    # 평가 오버레이 — 레지스트리 의존 없음, s05 는 요약이 있으면 반영
    "s06_depth_eval": "06_depth_eval",
    # SCI 병변 구간 3D 오차(트레이드오프 곡선 y축) — s03 산출물 의존
    "s07_lesion3d_eval": "07_lesion3d_eval",
}
STAGE_ORDER = list(STAGE_DIRS)


def code_root() -> Path:
    """research/code/ 디렉터리(이 패키지의 상위)."""
    return Path(__file__).resolve().parent.parent


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(config_path: str | Path) -> dict:
    """default.yaml (+ include 체인) 을 병합한 실험 설정.

    실험 yaml 의 최상위 `include: <파일명>` 은 configs/ 기준 부모 실험 설정을
    가리킨다(변형 config 가 분할·프롬프트를 중복 기술하지 않게 — #41).
    병합 우선순위: default < …include 부모 < 실험 파일 자신. 순환 감지 포함.
    경로는 code_root 기준 절대경로로 정규화.
    """
    path = Path(config_path)
    if not path.is_absolute():
        path = code_root() / path
    with open(code_root() / "configs" / "default.yaml", encoding="utf-8") as f:
        default = yaml.safe_load(f) or {}

    layers: list[dict] = []
    seen: set[Path] = set()
    cur: Path | None = path
    while cur is not None:
        rp = cur.resolve()
        if rp in seen:
            raise ValueError(f"include 순환 감지: {cur}")
        seen.add(rp)
        with open(cur, encoding="utf-8") as f:
            layer = yaml.safe_load(f) or {}
        inc = layer.pop("include", None)
        layers.append(layer)
        cur = (code_root() / "configs" / str(inc)) if inc else None

    merged = default
    for layer in reversed(layers):  # include 부모 먼저, 실험 파일이 최우선
        merged = deep_merge(merged, layer)

    for key in ("data_root", "weights_root", "externals_root", "runs_root"):
        p = Path(merged["paths"][key])
        merged["paths"][key] = p if p.is_absolute() else code_root() / p
    _resolve_weight_paths(merged)
    return merged


def _resolve_weight_paths(cfg: dict) -> None:
    """설정 내 ckpt 상대경로를 code_root 기준 절대경로로 정규화."""
    ckpt_keys = [
        ("topology", "colonmapper", "ckpt"),
        ("lesion", "sam2", "ckpt"),
        ("geometry", "endo3r", "ckpt"),
        ("geometry", "vggt", "ckpt"),
        ("embedding", "endofm", "ckpt"),
    ]
    for a, b, c in ckpt_keys:
        try:
            p = Path(cfg[a][b][c])
        except (KeyError, TypeError):
            continue
        if not p.is_absolute():
            cfg[a][b][c] = str(code_root() / p)


@dataclass
class RunContext:
    """하나의 실험 실행(run) 컨텍스트."""

    run_dir: Path
    cfg: dict
    state: dict = field(default_factory=dict)

    def stage_dir(self, stage: str) -> Path:
        d = self.run_dir / STAGE_DIRS[stage]
        d.mkdir(parents=True, exist_ok=True)
        return d

    def stage_done(self, stage: str) -> bool:
        return self.state.get("stages", {}).get(stage, {}).get("status") == "done"

    def mark_stage(self, stage: str, status: str, **extra) -> None:
        self.state.setdefault("stages", {}).setdefault(stage, {})
        self.state["stages"][stage].update({"status": status, "wall": time.time()}, **extra)
        save_state(self)

    def videos(self) -> list[dict]:
        return self.cfg.get("videos", [])


def _stringify(obj):
    """Path → str 재귀 변환(YAML 스냅샷 직렬화용)."""
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {k: _stringify(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_stringify(v) for v in obj]
    return obj


def _snapshot_path(run_dir: Path) -> Path:
    return run_dir / "config.yaml"


def init_run(exp_id: str, cfg: dict, runs_root: Path | None = None) -> RunContext:
    """run 생성(또는 미완료 run 재개). 설정 스냅샷을 기록한다."""
    root = Path(runs_root) if runs_root else cfg["paths"]["runs_root"]
    run_dir = root / exp_id
    existing = _snapshot_path(run_dir).exists()
    run_dir.mkdir(parents=True, exist_ok=True)
    if existing:
        return open_run(run_dir)
    with open(_snapshot_path(run_dir), "w", encoding="utf-8") as f:
        yaml.safe_dump(_stringify(cfg), f, allow_unicode=True, sort_keys=False)
    state = {
        "exp_id": exp_id,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "endovision_version": _pkg_version(),
        "python": _python_version(),
        "stages": {},
    }
    run = RunContext(run_dir=run_dir, cfg=cfg, state=state)
    save_state(run)
    return run


def open_run(run_dir: str | Path) -> RunContext:
    """기존 run 열기 — 스냅샷 config를 읽는다(원본 config 변형 영향 차단)."""
    run_dir = Path(run_dir)
    with open(_snapshot_path(run_dir), encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    state_path = run_dir / "state.json"
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {
        "exp_id": run_dir.name, "stages": {}
    }
    return RunContext(run_dir=run_dir, cfg=cfg, state=state)


def save_state(run: RunContext) -> None:
    path = run.run_dir / "state.json"
    path.write_text(json.dumps(run.state, ensure_ascii=False, indent=2), encoding="utf-8")


def _pkg_version() -> str:
    from . import __version__

    return __version__


def _python_version() -> str:
    import platform

    return platform.python_version()


def resolve_video_path(cfg: dict, video: dict) -> Path:
    """video.path 를 data_root 기준 절대경로로 정규화. 미확정(빈 값)이면 None."""
    raw = (video.get("path") or "").strip()
    if not raw:
        return None
    p = Path(raw)
    return p if p.is_absolute() else Path(cfg["paths"]["data_root"]) / p
