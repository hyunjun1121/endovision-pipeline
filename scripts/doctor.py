"""환경·자산 점검 (구현계획 §12 위크0 체크리스트의 실행 가능한 부분 매핑).

  python scripts/doctor.py                    # 기본(configs/kci_4video.yaml)
  python scripts/doctor.py --config configs/kci_4video_mock.yaml

항목: python/패키지/GPU·VRAM/디스크, externals 클론, 가중치, 데이터·비디오 경로,
목 모드 필요조건. 종료코드: 필수 결함 있으면 1.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_ROOT))


def check_env() -> list[tuple[str, bool, str]]:
    rows = []
    rows.append(("python", sys.version_info >= (3, 10), sys.version.split()[0]))
    for pkg in ("numpy", "cv2", "yaml"):
        try:
            mod = __import__(pkg)
            rows.append((f"패키지 {pkg}", True, getattr(mod, "__version__", "?")))
        except ImportError:
            rows.append((f"패키지 {pkg}", False, "미설치 — pip install -r requirements.txt"))
    try:
        import torch

        cuda = torch.cuda.is_available()
        vram = f"{torch.cuda.get_device_properties(0).total_memory / 1e9:.0f}GB" if cuda else "-"
        rows.append(("torch(GPU 머신 필수)", cuda, f"{torch.__version__} cuda={cuda} VRAM={vram}"))
    except ImportError:
        rows.append(("torch(GPU 머신 필수)", False, "미설치 — GPU 머신에서 설치"))
    total, _, free = shutil.disk_usage(CODE_ROOT)
    rows.append(("디스크 여유(≥2TB 권장)", free >= 1.5e12, f"{free / 1e12:.2f}TB / {total / 1e12:.2f}TB"))
    return rows


def check_externals(cfg: dict) -> list[tuple[str, bool, str]]:
    rows = []
    versions_path = Path(cfg["paths"]["externals_root"]) / "versions.json"
    versions = json.loads(versions_path.read_text(encoding="utf-8")) if versions_path.exists() else {}
    with open(CODE_ROOT / "externals.json", encoding="utf-8") as f:
        specs = json.load(f)
    for s in specs:
        d = Path(cfg["paths"]["externals_root"]) / s["name"]
        ok = d.exists()
        v = versions.get(s["name"], {})
        note = v.get("commit", "?")[:8] if ok else "python scripts/setup_externals.py --only " + s["name"]
        req = "" if s.get("required", True) else " (선택)"
        rows.append((f"external {s['name']}{req}", ok, note))
    return rows


def check_weights(cfg: dict) -> list[tuple[str, bool, str]]:
    items = [
        ("ColonMapper 모델(SharePoint 배포·위크0 백업)",
         cfg.get("topology", {}).get("colonmapper", {}).get("ckpt")),
        ("SAM 2 체크포인트", cfg.get("lesion", {}).get("sam2", {}).get("ckpt")),
        ("Endo3R 가중치(위크1 스모크 대상)", cfg.get("geometry", {}).get("endo3r", {}).get("ckpt")),
        ("EndoFM 가중치(Drive 배포·위크0 백업)", cfg.get("embedding", {}).get("endofm", {}).get("ckpt")),
    ]
    return [(name, bool(p and Path(p).exists()), str(p) if p else "미설정") for name, p in items]


def check_videos(cfg: dict) -> list[tuple[str, bool, str]]:
    rows = []
    from endovision.datasets.manifest import build_manifest

    entries, errors = build_manifest(cfg)
    if not cfg.get("videos"):
        rows.append(("videos", False, "config 에 videos 없음"))
    for e in entries:
        rows.append((f"비디오 {e['video_id']}({e['dataset']})", True,
                     f"{e['n_frames']}프레임, 프롬프트 {len(e['prompts'])}개"))
    for err in errors:
        vid = err.split("]")[0].lstrip("[")
        rows.append((f"비디오 {vid}", False, err.split("—")[-1].strip()[:80]))
    return rows


def print_table(title: str, rows: list[tuple[str, bool, str]]) -> int:
    print(f"\n== {title} ==")
    bad = 0
    for name, ok, note in rows:
        mark = "OK  " if ok else "결함"
        if not ok:
            bad += 1
        print(f"  [{mark}] {name:<42} {note}")
    return bad


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/kci_4video.yaml")
    args = ap.parse_args()

    from endovision.config import load_config

    cfg = load_config(args.config)
    print(f"doctor — config: {args.config} (name={cfg.get('name')})")

    bad = 0
    bad += print_table("실행 환경", check_env())
    bad += print_table("외부 레포", check_externals(cfg))
    bad += print_table("가중치", check_weights(cfg))
    bad += print_table("데이터(비디오)", check_videos(cfg))

    mock_mode = all(cfg.get(s, {}).get("backend") == "mock"
                    for s in ("topology", "lesion", "geometry", "embedding"))
    if mock_mode:
        print("\n목 모드 config — externals·가중치·GPU 결함은 무시 가능(계약 검증용).")
        print("외부 레포 클론·가중치·데이터 다운로드는 전부 Linux 서버에서 진행한다.")
        bad = 0
    print(f"\n결론: {'통과' if bad == 0 else f'결함 {bad}건'} "
          f"(위크0 체크리스트: 구현계획 §12 참조)")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
