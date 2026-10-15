# -*- coding: utf-8 -*-
"""SUN-SEG 클립 스캐너(#64 SAM 2 입력 공정성 실험용) — 경로 전용(이미지 디코딩 없음).

SUN-SEG(VPS 벤치마크, gewelsji/VPS — 1,106클립·158,690프레임·프레임 GT 마스크)
는 배포 ZIP 의 내부 레이아웃이 버전별로 흔들린다. 본 스캐너는 관용적 계약만
본다: **클립 = 프레임 디렉터리와 마스크 디렉터리를 함께 가진 디렉터리**.
  - 프레임 디렉터리명: frames | images | imgs | Imgs | Frame | Frames
    (SUN-SEG 공식 레이아웃은 Frame/ + GT/ — openmedlab 문서 확정)
  - 마스크 디렉터리명: masks | maps | gt  | GT
  - 프레임↔마스크 대응: 파일명 스템 일치(확장자 무관)
2026-09-07 다중 데이터셋 확장: 컨테이너 레이아웃 …/<프레임dir>/<시퀀스>/* +
…/<마스크dir>/<시퀀스>/* (MICCAI-VPS VPS-TestSet 의 Frame/<seq> + GT/<seq>)
도 지원 — 시퀀스 하위디렉터리 쌍을 각각 클립으로 채택한다.
2026-09-07 2차 판돈(MICCAI-VPS 실측): macOS제 zip 의 AppleDouble 쓰레기
(“._<파일>”·.DS_Store·__MACOSX)는 프레임·마스크·시퀀스 열거에서 배제한다.
또한 하위에서 클립이 채택됐으면 상위 디렉터리는 클립으로 채택하지 않는다
(deepest-wins — 얕은 Frame/+GT/ 가 흉내 내는 mega-클립이 서로 무관한
시퀀스를 섞는 것을 차단).
2026-09-07 대규모 확장(70 프로브 501af35 실측): PolypGen multicenter v3 의
sequenceData/positive/seqN/{images_seqN, masks_seqN} + 마스크 파일명
“<stem>_mask” 레이아웃 지원 — iter_clips(root, affix_layout=True) 로만
활성(접두사 매칭이 data_C* 평면 혼합 풀도 짝지을 수 있어 기본값은 잠금).
루트를 재귀 순회하며 조건을 처음 만족하는 deepest 디렉터리를 클립으로
채택한다(클립 하위에 다른 클립이 중첩되면 깊은 쪽만).

iter_clips(root, affix_layout=False) → [{"clip_id": 상대경로,
                     "frames": [Path…], "mask_by_stem": {stem: Path}}]
  (clip_id 정렬 순; affix_layout=True 면 <이름>_<접미사> 디렉터리
   예: images_seq1/masks_seq1 도 프레임·마스크 디렉터리로 인정).
마스크 스템은 “_mask”·“-mask” 접미사를 떼서도 색인한다(정확 스템 우선).
조건 미충족 시 빈 리스트 — 서버 스크립트는 이때 구조 진단을 인쇄한다.
"""

from __future__ import annotations

from pathlib import Path

FRAME_DIRS = ("frames", "images", "imgs", "Imgs", "Frame", "Frames")
MASK_DIRS = ("masks", "maps", "gt", "GT")
FRAME_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
MASK_EXTS = {".png", ".bmp", ".jpg", ".jpeg"}
MASK_STEM_SUFFIXES = ("_mask", "-mask")   # PolypGen multicenter 실측 관례


def _child_dir(d: Path, names: tuple[str, ...],
               affix: bool = False) -> Path | None:
    for n in names:
        c = d / n
        if c.is_dir():
            return c
    if affix:                    # images_seqN / masks_C1 계열 접미사 디렉터리
        hits = sorted(
            (c for c in d.iterdir()
             if c.is_dir() and not _is_junk(c.name)
             and any(c.name.startswith(n + "_") for n in names)),
            key=lambda p: p.name)
        return hits[0] if hits else None
    return None


def _mask_stems(f: Path) -> list[str]:
    """마스크 파일의 스템 후보 — 정확 스템 + 접미사 제거 별칭."""
    stems = [f.stem]
    for suf in MASK_STEM_SUFFIXES:
        if f.stem.endswith(suf) and f.stem != suf:
            stems.append(f.stem[: -len(suf)])
    return stems


def _mask_map(md: Path) -> dict[str, Path]:
    """마스크 디렉터리 → {스템: 경로}(정확 스템 우선, 쓰레기 배제)."""
    out: dict[str, Path] = {}
    for f in sorted(md.iterdir(), key=lambda p: p.name):
        if not (f.is_file() and not _is_junk(f.name)
                and f.suffix.lower() in MASK_EXTS):
            continue
        for s in _mask_stems(f):
            out.setdefault(s, f)
    return out


def _is_junk(name: str) -> bool:
    """macOS zip 부산물 — AppleDouble ._*, .DS_Store, __MACOSX."""
    return name.startswith(".") or name == "__MACOSX"


def _scan(d: Path, root: Path, out: list[dict], seen: set[Path],
          affix: bool = False) -> None:
    """후위 순회 — 하위 클립이 채택되면 상대는 생략(중첩 방지)."""
    n_before = len(out)
    for c in sorted(d.iterdir(), key=lambda p: p.name):
        if (c.is_dir() and not _is_junk(c.name) and c not in seen):
            _scan(c, root, out, seen, affix)
    if len(out) > n_before:
        return                    # 하위 채택됨 — 상위 mega-클립 억제(deepest-wins)
    fd, md = _child_dir(d, FRAME_DIRS, affix), _child_dir(d, MASK_DIRS, affix)
    if fd is None or md is None:
        return
    frames = sorted((f for f in fd.iterdir()
                     if f.is_file() and not _is_junk(f.name)
                     and f.suffix.lower() in FRAME_EXTS),
                    key=lambda p: p.name)
    mask_by_stem = _mask_map(md)
    matched = [f for f in frames if f.stem in mask_by_stem]
    if not frames or len(matched) < max(1, len(frames) // 2):
        _scan_container(d, root, out, seen, fd, md)   # 파일 직접 아님 → 컨테이너 시도
        return    # 스템 대응 절반 미만 — 잘못 짝 지은 디렉터리로 본다
    out.append({"clip_id": d.relative_to(root).as_posix(),
                "frames": frames, "mask_by_stem": mask_by_stem})
    seen.add(d)


def _scan_container(d: Path, root: Path, out: list[dict],
                    seen: set[Path], fd: Path, md: Path) -> None:
    """컨테이너 레이아웃 …/<프레임dir>/<시퀀스>/* + …/<마스크dir>/<시퀀스>/*.
    시퀀스 하위디렉터리 이름이 프레임·마스크 양쪽에 공존하면 클립으로 채택."""
    f_seqs = {p.name: p for p in fd.iterdir()
              if p.is_dir() and not _is_junk(p.name)}
    m_seqs = {p.name: p for p in md.iterdir()
              if p.is_dir() and not _is_junk(p.name)}
    for name in sorted(f_seqs.keys() & m_seqs.keys()):
        sf, sm = f_seqs[name], m_seqs[name]
        frames = sorted((f for f in sf.iterdir()
                         if f.is_file() and not _is_junk(f.name)
                         and f.suffix.lower() in FRAME_EXTS),
                        key=lambda p: p.name)
        mask_by_stem = _mask_map(sm)
        matched = [f for f in frames if f.stem in mask_by_stem]
        if not frames or len(matched) < max(1, len(frames) // 2):
            continue
        out.append({"clip_id": (d.relative_to(root) / name).as_posix(),
                    "frames": frames, "mask_by_stem": mask_by_stem})
        seen.add(sf)
        seen.add(sm)


def iter_clips(root: str | Path, affix_layout: bool = False) -> list[dict]:
    root = Path(root)
    if not root.is_dir():
        return []
    out: list[dict] = []
    _scan(root, root, out, set(), affix_layout)
    return sorted(out, key=lambda c: c["clip_id"])
