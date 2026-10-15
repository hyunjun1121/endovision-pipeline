"""run 시딩(#38) — 완성 run 의 결정론 산출물을 신규 run 으로 복사·재사용.

최종 통합 실행(kci-4v-s04-001)은 채택 정책 2건(로컬라이제이션 국면 활성,
identity auto_merge 0.5)만 바꾼다. s00/s02/s03/s06 은 이 변경의 하류가
아니므로(입력 불변) 수 시간 GPU 재실행 대신 산출물 복사로 재사용하고
provenance 를 seed_manifest.json 에 남긴다. s01(매핑 pickle 복사 + 로컬
라이제이션 신규 실행)·s04(채택 임계 재집계)·s05(보고서)는 새로 실행한다.

안전장치:
  ① config 차이 가드 — 소스 run 스냅샷과 신규 config 를 비교해 허용 경로
     (name/description/topology.colonmapper.localization.*/identity.
     thresholds.auto_merge) 외 차이가 있으면 거부. 입력이 바뀐 스테이지의
     산출물을 조용히 재사용하는 사고를 원천 차단한다. 단 videos 는 '동일
     항목의 순수 부분집합'(제거만·남은 항목 설정 불변)을 허용(#54 — 계층별
     변형이 시드 대상 비디오를 줄여도 복사 산출물 입력은 불변).
  ② 경로 재작성 — 복사한 텍스트 산출물(.json/.jsonl/.csv/.md/.txt)의
     소스 run 경로(상대·절대)를 목적지 경로로 치환(emb_path·mask 경로 등).
  ③ state 표식 — 시드 스테이지는 done + seeded_from 으로 기록(요약·소요는
     소스 값 계승).
  ④ 멱등 거부 — 대상 run 디렉터리에 config.yaml 이 이미 있으면 중단
     (재시딩은 사용자가 run 디렉터리를 정리한 뒤에만).

사용: python scripts/seed_run.py --src runs/kci-4v-s03-001 \
        --config configs/kci_4video_final.yaml --exp-id kci-4v-s04-001
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_ROOT))

from endovision.config import (  # noqa: E402
    STAGE_DIRS, _stringify, init_run, load_config, open_run,
)

DEFAULT_SEED_STAGES = ("s00_frames", "s02_lesion", "s03_geometry", "s06_depth_eval")
TEXT_SUFFIXES = {".json", ".jsonl", ".csv", ".md", ".txt"}

# 시드 산출물의 입력에 영향을 주지 않는 config 차이만 허용.
# #38(KCI): localization 국면·identity 임계.
# #41(SCI): selection.*(mode/budget — s03 부터 재실행)·geometry.*(엔진 교체
# B2·청크)·eval.*(s06/s07 파라미터) — 시드 대상은 s00/s01/s02 로 한정해
# 호출하는 것이 전제(--stages s00_frames,s01_topology,s02_lesion).
# #54(시험 T1 베이스라인): videos 순수 부분집합(제거만·항목 불변) 허용.
# #55(54 시딩 실패 대응): compute·embedding.endofm.batch 는 구스냅숏 작성
# 이후 default.yaml 에 추가된 인프라 키('<absent>'→값 diff). compute 는
# GPU/워커 풀(parallel.py), endofm.batch 는 추론 청크 크기 — #46 실측
# 배치 1→256 임베딩 코사인 1.0(항목별 수치 불변). 모델 지정 경로
# (embedding.endofm.ckpt 등)는 s02/s03 수치를 바꾸므로 거부 유지.
ALLOWED_DIFF_PREFIXES = (
    ("name",),
    ("description",),
    ("topology", "colonmapper", "localization"),
    ("identity", "thresholds", "auto_merge"),
    # #65 절제(기여1 항별 녹아웃): 가중치 0화는 s04 병합 점수에만 영향 —
    # s00-s02 복사 산출물·s03/s07 수치는 무변경이므로 시드 가드 목적 유지.
    ("identity", "weights"),
    ("selection",),
    ("geometry",),
    ("eval",),
    ("report",),
    ("compute",),
    ("embedding", "endofm", "batch"),
)


def config_diff(src: dict, dst: dict, path: tuple = ()) -> list[tuple]:
    """재귀 리프 diff — (경로튜플, src값, dst값). 키 추가/삭제도 리프로 취급."""
    diffs: list[tuple] = []
    for k in sorted(set(src) | set(dst)):
        p = path + (k,)
        if k not in src:
            diffs.append((p, "<absent>", dst[k]))
        elif k not in dst:
            diffs.append((p, src[k], "<absent>"))
        elif isinstance(src[k], dict) and isinstance(dst[k], dict):
            diffs.extend(config_diff(src[k], dst[k], p))
        elif src[k] != dst[k]:
            diffs.append((p, src[k], dst[k]))
    return diffs


def _allowed(path: tuple) -> bool:
    return any(path[:len(pre)] == pre for pre in ALLOWED_DIFF_PREFIXES)


def _videos_subset_removal(src_cfg: dict, dst_cfg: dict) -> bool:
    """videos 차이가 '동일 항목의 순수 부분집합'인지 — 제거만 허용.

    계층별 변형(#54 시험 T1 베이스라인 등)처럼 시드 대상 비디오를 줄일 때,
    남은 항목의 설정이 소스와 동일하면 복사 산출물의 입력은 하나도 바뀌지
    않는다(가드 ①의 목적 유지). 항목 추가·내용 변경은 여전히 diff 로 거부.
    """
    sv, dv = src_cfg.get("videos"), dst_cfg.get("videos")
    if not isinstance(sv, list) or not isinstance(dv, list) or not dv:
        return False
    smap: dict = {}
    for v in sv:
        if not isinstance(v, dict) or v.get("video_id") in smap:
            return False
        smap[v.get("video_id")] = _stringify(v)
    return (len(dv) < len(sv)
            and all(isinstance(v, dict)
                    and smap.get(v.get("video_id")) == _stringify(v)
                    for v in dv))


def _rewrite_text(path: Path, subs: list[tuple[str, str]]) -> int:
    """텍스트 산출물 내 run 경로 치환 — 치환된 파일수만 반환(내용 불변 시 0)."""
    text = path.read_text(encoding="utf-8")
    out = text
    for a, b in subs:
        out = out.replace(a, b)
    if out != text:
        path.write_text(out, encoding="utf-8")
        return 1
    return 0


def seed(src: str | Path, config: str | Path, exp_id: str,
         stages: tuple[str, ...] = DEFAULT_SEED_STAGES,
         runs_root: str | Path | None = None) -> dict:
    """시딩 수행 — 성공 시 manifest dict 반환, 위반 시 RuntimeError."""
    src_run = open_run(src)
    cfg = load_config(config)
    # 스냅샷은 str 로 직렬화되고 load_config 는 Path 를 돌려주므로 동일 타입으로 정규화
    diffs = config_diff(_stringify(dict(src_run.cfg)), _stringify(dict(cfg)))
    # videos 순수 부분집합(제거만)은 복사 산출물 입력 불변 — diff 예외(#54)
    videos_subset = _videos_subset_removal(src_run.cfg, cfg)
    rejected = [d for d in diffs
                if not _allowed(d[0])
                and not (videos_subset and d[0] == ("videos",))]
    if rejected:
        pretty = "\n  ".join(
            f"{'.'.join(map(str, p))}: {a!r} → {b!r}" for p, a, b in rejected)
        raise RuntimeError(
            f"config 차이가 허용 경로 밖이라 시드 불가(입력이 바뀐 스테이지 산출물 "
            f"재사용 방지):\n  {pretty}")

    root = Path(runs_root) if runs_root else Path(cfg["paths"]["runs_root"])
    dst_dir = root / exp_id
    if (dst_dir / "config.yaml").exists():
        raise RuntimeError(f"대상 run 이 이미 존재함: {dst_dir} — 재시딩 금지(④)")

    for stage in stages:
        if stage not in STAGE_DIRS:
            raise RuntimeError(f"알 수 없는 스테이지: {stage}")
        if not (src_run.run_dir / STAGE_DIRS[stage]).is_dir():
            raise RuntimeError(
                f"소스에 스테이지 산출물 없음: {src_run.run_dir / STAGE_DIRS[stage]}")

    dst = init_run(exp_id, cfg, runs_root=root)
    src_name = Path(src).name if str(src) else src_run.run_dir.name
    subs = [(f"runs/{src_name}", f"runs/{exp_id}"),
            (str(src_run.run_dir.resolve()), str(dst.run_dir.resolve()))]
    # Windows 등 역슬래시 경로는 JSON/YAML 직렬화에서 이스케이프돼 기록됨 —
    # 이스케이프형 needle 도 함께 치환한다(리눅스는 '\\' 미포함로 무영향).
    subs += [(a.replace("\\", "\\\\"), b.replace("\\", "\\\\"))
             for a, b in subs if "\\" in a]

    copied: dict[str, dict] = {}
    n_rewritten = 0
    for stage in stages:
        sdir = src_run.run_dir / STAGE_DIRS[stage]
        ddir = dst.run_dir / STAGE_DIRS[stage]
        shutil.copytree(sdir, ddir)
        files = [p for p in ddir.rglob("*") if p.is_file()]
        n_rewritten += sum(
            _rewrite_text(p, subs) for p in files if p.suffix.lower() in TEXT_SUFFIXES)
        copied[STAGE_DIRS[stage]] = {
            "n_files": len(files),
            "bytes": sum(p.stat().st_size for p in files),
        }
        src_entry = src_run.state.get("stages", {}).get(stage, {})
        dst.mark_stage(stage, "done",
                       seconds=src_entry.get("seconds"),
                       summary=src_entry.get("summary", {}),
                       seeded_from=str(src_run.run_dir))

    # 01_topology 그래프 pickle — s01 이 매핑 생략으로 재사용(로컬라이제이션만 실행)
    topo_dst = dst.run_dir / "01_topology"
    topo_dst.mkdir(parents=True, exist_ok=True)
    graph_pkls = []
    for p in sorted((src_run.run_dir / "01_topology").glob("*_graph.pkl")):
        shutil.copy2(p, topo_dst / p.name)
        graph_pkls.append(p.name)

    manifest = {
        "source_run": str(src_run.run_dir), "exp_id": exp_id,
        "config": str(config), "diff": [{"path": list(p), "src": a, "dst": b}
                                        for p, a, b in diffs],
        "allowed_diff_prefixes": [list(p) for p in ALLOWED_DIFF_PREFIXES],
        "videos_subset_removal": (
            {"kept": [v["video_id"] for v in cfg["videos"]],
             "removed": [v["video_id"] for v in src_run.cfg["videos"]
                         if v["video_id"] not in
                         {w["video_id"] for w in cfg["videos"]}]}
            if videos_subset else None),
        "seeded_stages": list(stages), "copied": copied,
        "rewritten_files": n_rewritten, "graph_pkls": graph_pkls,
    }
    (dst.run_dir / "seed_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--src", required=True, help="소스 run (runs/<exp_id>)")
    ap.add_argument("--config", required=True, help="신규 run config (configs/...)")
    ap.add_argument("--exp-id", required=True, help="신규 run id (예: kci-4v-s04-001)")
    ap.add_argument("--stages", default=",".join(DEFAULT_SEED_STAGES),
                    help="시드 스테이지(콤마 구분 스테이지명)")
    args = ap.parse_args(argv)

    stages = tuple(s.strip() for s in args.stages.split(",") if s.strip())
    manifest = seed(args.src, args.config, args.exp_id, stages=stages)
    print(f"[seed] {manifest['source_run']} → runs/{args.exp_id}")
    for d, info in manifest["copied"].items():
        print(f"  {d}: {info['n_files']}파일 {info['bytes']}B")
    print(f"  01_topology pickle {len(manifest['graph_pkls'])}개 · "
          f"경로 재작성 {manifest['rewritten_files']}파일 · diff {len(manifest['diff'])}건")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
