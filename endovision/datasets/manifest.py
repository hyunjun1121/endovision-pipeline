"""통일 비디오 manifest 빌더.

데이터셋별 스캐너가 모두 이 계약으로 변환한다 (stage 00 입력):
  {
    "video_id": str, "dataset": str, "role": "t1"|"t2",
    "path": 절대경로,
    "kind": "frames"|"video",
    "frames": [파일명...] | null,   # kind=frames
    "frames_dir": 절대경로 | 생략,  # frames/ 하위 배치(polypgen_run)의
                                    # 프레임 파일 루트. path 는 시퀀스 루트.
    "n_frames": int,
    "stride": int,                  # per-video 프레임 전개 간격(있을 때만)
    "prompt_source": "gt_boxes"|"operator_box"|"none",
    "prompts": [{"frame_idx": int, "box": [x1,y1,x2,y2] 정규화[0,1],
                 "source": str, "object": str|생략, "gt_lesion": str|생략}],
    "license": str
  }

object/gt_lesion (REAL-Colon gt_boxes 전용): GT unique_id 의 관찰 세그먼트마다
SAM 2 객체를 분리(object="<uid>#<seg>")해 track이 관찰 단위가 되게 한다.
gt_lesion(=uid)은 s04 정체성 통합의 평가 기준으로만 track 에 기록된다
(통합 점수 계산에는 사용하지 않는다 — GT 누출 방지).

데이터셋 기대 레이아웃(위크0 확보 시 이 계약에 맞춰 배치):
  c3vd:        data/c3vd/<시퀀스>/  프레임 PNG (GT depth·pose 하위폴더 — T1 비교용)
  c3vdv2:      data/c3vdv2/<시퀀스>/ 프레임 PNG
  realcolon:   data/realcolon/<검사ID>/*.jpg + annotations/*.xml
               (VOC XML — 프레임당 1파일, <size>는 검사별 상이 실측:
                001-004 1352×1080 · 002-008 1248×959 — #35 실물 판독)
  synthetic:   data/synthetic/<id>/*.png
  cas:         data/cas_colon/<케이스>/f%06d.jpg (P2-E 외부 검증 —
               scripts/convert_cas_colon.py 초순서 재명칭 배치분. 프레임만
               존재: GT depth·pose·박스 없음 → prompt_source none 고정)
  polypgen:    data/polypgen_run/<시퀀스>/frames/*.jpg + masks/<스템>.png
               (E3② 후속 — 79_p3r_e3_polypgen 이 배포본(polypgenfull)을
               프레임·마스크 스템 1:1 로 재배치. 마스크는 프레임과 동일
               크기 이진 — GT 박스·프롬프트 원천, prompt_source mask_boxes)
"""

from __future__ import annotations

import re
from pathlib import Path

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp"}
LICENSES = {
    "c3vd": "CC BY-NC-SA 4.0",
    "c3vdv2": "CC BY 4.0",
    "realcolon": "CC BY-NC-SA 4.0 (보수적 채택 — #31 배포 README 기준)",
    "cas": "CC BY 4.0 (figshare 28287929 CAS-Colon — Sci Data s41597-025-05588-3)",
    "polypgen": "CC BY 4.0 (PolypGen — IEEE Access 9:40496, GDrive/Synapse 배포)",
    "synthetic": "자체 생성(목 모드)",
}


def _natural_key(p):
    return tuple(int(t) if t.isdigit() else t for t in re.split(r"(\d+)", p.name))


def scan_frames_dir(path: Path, dataset: str) -> list[str]:
    files = [f.name for f in sorted(path.iterdir(), key=_natural_key) if f.suffix.lower() in IMG_EXT]
    return files


def build_video_entry(cfg: dict, video: dict) -> dict:
    """config 의 video 항목 → manifest entry. 오류는 ValueError(사유 명시)."""
    from ..config import resolve_video_path

    dataset = video.get("dataset", "")
    path = resolve_video_path(cfg, video)
    if path is None:
        raise ValueError(
            f"[{video.get('video_id')}] path 미확정 — 위크0 선별(사전 시청 프로토콜) 후 "
            f"config 에 기입한다. 폴백: endomapper_images(ColonMapper 저자 배포)."
        )
    if not path.exists():
        raise ValueError(f"[{video['video_id']}] 경로 없음: {path}")

    entry = {
        "video_id": video["video_id"],
        "dataset": dataset,
        "role": video.get("role", "t2"),
        "path": str(path),
        "kind": "frames" if path.is_dir() else "video",
        "frames": None,
        "n_frames": 0,
        "prompt_source": video.get("prompt_source", "none"),
        "prompts": [],
        "license": LICENSES.get(dataset, "확인 필요"),
    }
    if video.get("stride") is not None:
        entry["stride"] = int(video["stride"])

    if entry["kind"] == "frames":
        # polypgen_run 배치(79)는 frames/·masks/ 하위 디렉터리 계약 — 프레임
        # 스캔은 frames/ 를 쓰되 path 는 시퀀스 루트로 유지한다(GT 원천 해석
        # annotations/·masks/ 및 E3② 분석기는 path 기준). 프레임 직접 배치
        # 데이터셋(realcolon 등)은 frames_dir 를 기록하지 않는다(기존 불변).
        frame_root = path / "frames" if (path / "frames").is_dir() else path
        entry["frames"] = scan_frames_dir(frame_root, dataset)
        if frame_root != path:
            entry["frames_dir"] = str(frame_root)
        entry["n_frames"] = len(entry["frames"])
        if entry["n_frames"] == 0:
            raise ValueError(f"[{video['video_id']}] 프레임 없음: {frame_root}")
    else:
        import cv2

        cap = cv2.VideoCapture(str(path))
        entry["n_frames"] = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        entry["fps"] = cap.get(cv2.CAP_PROP_FPS)
        cap.release()

    # 프롬프트 정규화
    if entry["prompt_source"] == "operator_box":
        entry["prompts"] = [
            {"frame_idx": int(p["frame_idx"]), "box": [float(v) for v in p["box"]],
             "source": "operator_box"}
            for p in video.get("operator_prompts", [])
        ]
    elif entry["prompt_source"] == "gt_boxes":
        entry["prompts"] = scan_realcolon_boxes(path, cfg, entry["frames"])
    elif entry["prompt_source"] == "mask_boxes":
        entry["prompts"] = scan_mask_boxes(path, cfg, entry["frames"])
    return entry


def scan_realcolon_boxes(path: Path, cfg: dict, frames: list[str]) -> list[dict]:
    """REAL-Colon VOC XML → 정규화 박스 프롬프트 (#35 활성화 — 실물 판독 기반).

    배포 형식(어노테이션 tarball 전수 판독, 2026-08-25): 프레임당 XML 1파일,
    annotations/<스템>.xml — <size>는 검사별 상이(001-004 1352×1080 ·
    002-008 1248×959)하므로 XML 자체 값을 정규화 기준으로 쓴다(고정 금지).
    <object> 는 name=lesion · unique_id=<검사ID>_<n> · bndbox 픽셀좌표.
    프레임당 최대 1객체(전수 확인). 미주석 프레임은 <object> 없음.

    세그먼트 분리: unique_id 별 어노테이션 연속행을 gt_gap_tolerance 초과
    공백으로 분할 — 각 세그먼트가 SAM 2 객체·track 단위(재관찰 후보).
    재프롬프트: 세그먼트 첫 프레임 + prompt_interval 이상 간격마다
    (첫 프레임 재앵커는 추적 단절 후 회복 보장).
    """
    import xml.etree.ElementTree as ET

    les_cfg = cfg.get("lesion", {})
    interval = int(les_cfg.get("prompt_interval", 60))
    gap_tol = int(les_cfg.get("gt_gap_tolerance", 15))

    ann_dir = path / "annotations"
    xmls = sorted(ann_dir.glob("*.xml")) if ann_dir.exists() else []
    if not xmls:
        raise ValueError(
            f"[{path.name}] annotations/*.xml 없음 — REAL-Colon 배치(#31) 확인: "
            f"data/realcolon/<검사ID>/*.jpg + annotations/*.xml"
        )

    # 프레임 파일명 → 원본 순번(자연정렬 위치) — frame_idx 는 src 좌표계
    name_to_idx = {f: i for i, f in enumerate(frames)}
    if len(name_to_idx) != len(frames):
        raise ValueError(f"[{path.name}] 프레임 파일명 중복")

    per_lesion: dict[str, list[tuple[int, list[float]]]] = {}
    for xf in xmls:
        root = ET.parse(xf).getroot()
        fname_el = root.find("filename")
        fname = fname_el.text.strip() if fname_el is not None and fname_el.text else xf.name.replace(".xml", ".jpg")
        if fname not in name_to_idx:
            raise ValueError(f"[{path.name}] XML이 알 수 없는 프레임 참조: {fname}")
        for obj in root.findall("object"):
            uid_el = obj.find("unique_id")
            box_el = obj.find("bndbox")
            size = root.find("size")
            if uid_el is None or box_el is None or size is None:
                raise ValueError(f"[{xf.name}] unique_id/bndbox/size 누락")
            w = float(size.find("width").text)
            h = float(size.find("height").text)
            if w <= 0 or h <= 0:
                raise ValueError(f"[{xf.name}] size 비정상: {w}×{h}")
            x1 = min(max(float(box_el.find("xmin").text) / w, 0.0), 1.0)
            x2 = min(max(float(box_el.find("xmax").text) / w, 0.0), 1.0)
            y1 = min(max(float(box_el.find("ymin").text) / h, 0.0), 1.0)
            y2 = min(max(float(box_el.find("ymax").text) / h, 0.0), 1.0)
            if not (x1 < x2 and y1 < y2):
                raise ValueError(f"[{xf.name}] bndbox 정규화 후 역전: {(x1, y1, x2, y2)}")
            per_lesion.setdefault(uid_el.text.strip(), []).append(
                (name_to_idx[fname], [x1, y1, x2, y2]))

    prompts: list[dict] = []
    for uid in sorted(per_lesion):
        rows = sorted(per_lesion[uid])
        # 세그먼트 분할 — 공백 > gap_tol 인 지점에서 절단
        segments: list[list[tuple[int, list[float]]]] = [[rows[0]]]
        for prev, cur in zip(rows, rows[1:]):
            if cur[0] - prev[0] > gap_tol:
                segments.append([])
            segments[-1].append(cur)
        for seg_no, seg in enumerate(segments):
            last_sel = None
            for idx, box in seg:
                if last_sel is None or idx - last_sel >= interval:
                    prompts.append({
                        "frame_idx": idx, "box": [round(v, 6) for v in box],
                        "source": "gt_boxes",
                        "object": f"{uid}#{seg_no}", "gt_lesion": uid,
                    })
                    last_sel = idx
    return sorted(prompts, key=lambda p: p["frame_idx"])


def scan_mask_boxes(path: Path, cfg: dict, frames: list[str]) -> list[dict]:
    """PolypGen GT 마스크 → 정규화 박스 프롬프트(E3② 후속 — 79_p3r_e3_polypgen).

    data/polypgen_run/<시퀀스>/masks/<스템>.png 는 frames/<스템>.jpg 와
    스템 1:1(79 재배치 규약). 마스크는 프레임과 동일 크기 이진이며
    non-zero 외곽 박스를 정규화해 프롬프트로 쓴다. 양성 시퀀스는 단일
    이진 마스크(폴립 1개 가정 — 다중 병소 별도 구분 불가, 한계 병기)로
    uid 는 시퀀스 단위 상수 "pg-<시퀀스명>". 빈 마스크(비가시) 프레임은
    건너뛰고, 세그 분리·재프롬프트 간격은 scan_realcolon_boxes 와 동일
    규칙(gap_tolerance 초과 공백 절단 · 세그 첫 프레임 + interval 간격).
    """
    import cv2

    les_cfg = cfg.get("lesion", {})
    interval = int(les_cfg.get("prompt_interval", 60))
    gap_tol = int(les_cfg.get("gt_gap_tolerance", 15))

    masks_dir = path / "masks"
    if not masks_dir.is_dir():
        raise ValueError(
            f"[{path.name}] masks/ 없음 — polypgen_run 재배치(79) 확인: "
            f"data/polypgen_run/<시퀀스>/frames + masks"
        )
    name_to_idx = {f: i for i, f in enumerate(frames)}
    stem_to_frame = {str(f).rsplit(".", 1)[0]: f for f in frames}
    uid = f"pg-{path.name}"
    rows: list[tuple[int, list[float]]] = []
    for mf in sorted(masks_dir.glob("*.png"), key=_natural_key):
        frame = stem_to_frame.get(mf.stem)
        if frame is None or frame not in name_to_idx:
            continue
        m = cv2.imread(str(mf), cv2.IMREAD_GRAYSCALE)
        if m is None:
            continue
        ys, xs = (m > 127).nonzero()
        if len(xs) == 0:
            continue
        h, w = m.shape[:2]
        rows.append((name_to_idx[frame], [
            int(xs.min()) / w, int(ys.min()) / h,
            int(xs.max()) / w, int(ys.max()) / h]))
    if not rows:
        raise ValueError(f"[{path.name}] 유효(비어있지 않은) 마스크 0개 — "
                         f"frames/masks 스템 정합 확인")
    rows.sort()

    segments: list[list[tuple[int, list[float]]]] = [[rows[0]]]
    for prev, cur in zip(rows, rows[1:]):
        if cur[0] - prev[0] > gap_tol:
            segments.append([])
        segments[-1].append(cur)
    prompts: list[dict] = []
    for seg_no, seg in enumerate(segments):
        last_sel = None
        for idx, box in seg:
            if last_sel is None or idx - last_sel >= interval:
                prompts.append({
                    "frame_idx": idx, "box": [round(v, 6) for v in box],
                    "source": "mask_boxes", "object": f"{uid}#{seg_no}",
                    "gt_lesion": uid})
                last_sel = idx
    return sorted(prompts, key=lambda p: p["frame_idx"])


def build_manifest(cfg: dict) -> tuple[list[dict], list[str]]:
    """성공 entry 목록 + 오류 메시지 목록 (부분 실패 허용 — 오류는 명시 보고)."""
    entries, errors = [], []
    for video in cfg.get("videos", []):
        try:
            entries.append(build_video_entry(cfg, video))
        except ValueError as e:
            errors.append(str(e))
    return entries, errors
