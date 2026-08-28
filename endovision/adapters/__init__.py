"""외부 레포 어댑터 — 무수정 원칙의 실행 단.

모든 외부 의존성(torch 등)은 함수 내 지연 임포트로만 로드된다.
그래야 목(mock) 모드·단위 테스트가 torch 없는 머신에서도 동작한다.

각 어댑터 계약:
  available(cfg) -> Availability   # 레포·가중치·런타임 점검
  run_*(...)                       # 실제 실행 (외부 레포 sys.path 삽입 후 임포트)
  mock_*(...)                      # 결정론적 퇴화 구현(계약 검증 전용)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Availability:
    ok: bool
    reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def repo_path(cfg: dict, name: str) -> Path:
    return Path(cfg["paths"]["externals_root"]) / name


def repo_available(cfg: dict, name: str) -> tuple[bool, str]:
    root = repo_path(cfg, name)
    if not root.exists():
        return False, f"externals/{name} 없음 — python scripts/setup_externals.py --only {name}"
    return True, ""
