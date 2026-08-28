"""외부 레포 클론·버전 기록 (외부 레포 무수정 원칙).

- externals.json 명세대로 git clone --depth 1 (지정 ref/branch).
- 해결된 commit을 externals/versions.json 에 기록 → run 재현성.
- 위크0 백업 시점에 versions.json 의 commit 으로 ref를 고정(고정 클론)한다.

사용:
  python scripts/setup_externals.py                 # 전체
  python scripts/setup_externals.py --only colonmapper sam2
  python scripts/setup_externals.py --list
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parent.parent


def load_manifest() -> list[dict]:
    with open(CODE_ROOT / "externals.json", encoding="utf-8") as f:
        return json.load(f)


def git(*args: str, cwd: Path | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", *args], cwd=cwd, capture_output=True, text=True, encoding="utf-8"
    )


def resolve_commit(dest: Path) -> str:
    r = git("rev-parse", "HEAD", cwd=dest)
    return r.stdout.strip() if r.returncode == 0 else "unknown"


def setup_one(spec: dict, force_fetch: bool) -> dict:
    name = spec["name"]
    dest = CODE_ROOT / "externals" / name
    if dest.exists() and (dest / ".git").exists():
        if force_fetch:
            git("fetch", "--depth", "1", "origin", spec["ref"], cwd=dest)
            git("checkout", "FETCH_HEAD", cwd=dest)
        return {"name": name, "path": str(dest.relative_to(CODE_ROOT)),
                "commit": resolve_commit(dest), "status": "present"}
    if dest.exists():
        return {"name": name, "path": str(dest.relative_to(CODE_ROOT)),
                "commit": "unknown", "status": "exists-no-git (수동 설치로 간주)"}
    dest.parent.mkdir(parents=True, exist_ok=True)
    r = git("clone", "--depth", "1", "--branch", spec["ref"], spec["url"], str(dest))
    if r.returncode != 0:
        # ref가 브랜치가 아닌 경우(태그 오타 등) 기본 브랜치로 재시도
        r2 = git("clone", "--depth", "1", spec["url"], str(dest))
        if r2.returncode != 0:
            return {"name": name, "status": "clone-failed", "error": (r.stderr or r2.stderr).strip()[:300]}
    return {"name": name, "path": str(dest.relative_to(CODE_ROOT)),
            "commit": resolve_commit(dest), "status": "cloned"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None, help="설치할 레포 이름(공백 구분)")
    ap.add_argument("--list", action="store_true", help="명세만 출력")
    ap.add_argument("--fetch", action="store_true", help="이미 있으면 origin ref로 갱신")
    args = ap.parse_args()

    specs = load_manifest()
    if args.list:
        for s in specs:
            req = "필수" if s.get("required", True) else "선택"
            print(f"{s['name']:<14} {req}  {s['url']}  ({s['license']}, 검증: {s['verified']})")
        return 0
    if args.only:
        specs = [s for s in specs if s["name"] in args.only]

    results = [setup_one(s, args.fetch) for s in specs]

    versions_path = CODE_ROOT / "externals" / "versions.json"
    versions: dict = {}
    if versions_path.exists():
        versions = json.loads(versions_path.read_text(encoding="utf-8"))
    for s, r in zip(specs, results):
        r["url"], r["ref"], r["license"] = s["url"], s["ref"], s["license"]
        versions[s["name"]] = r
    versions_path.parent.mkdir(parents=True, exist_ok=True)
    versions_path.write_text(json.dumps(versions, ensure_ascii=False, indent=2), encoding="utf-8")

    for r in results:
        print(f"[{r['status']:<24}] {r['name']:<14} {r.get('commit', '')} {r.get('error', '')}")
    failed = [r for r in results if "fail" in r["status"]]
    print(f"\n버전 기록: {versions_path}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
