"""ColonMapper 어댑터 — 전역 위상지도 (구현계획 §3, 유일 ✅ 클론 검증 구성요소).

클론 검증 사실(2026-08-23, commit 3e2dedf):
- mapping_vg.py CLI는 데이터셋명(027/035/cross/C3VD)이 하드코딩되어 커스텀
  영상(REAL-Colon 등)에 그대로 쓸 수 없다.
- 대신 라이브러리 함수 topological.colonmapper.topological_mapping() 을 직접
  호출한다. conf 기본값은 mapping_vg.py 의 C3VD 분기와 동일하되(#36부터
  build_conf 이 cfg 오버라이드 병합 — topology.colonmapper.conf/verification).
- save_graph() pickle 계약:
    {node_ids, n_frames, images[노드별 프레임경로 리스트], descriptors,
     mapped_frames?, reject?}
- verification(SuperPoint/SuperGlue)은 kornia 사용 → 실행 머신에 kornia 필요.
- 모델 로딩은 체크포인트 부모 폴더명(model_conf)에서 설정을 복원한다
  (vg_networks.util.get_configuration). 가중치는 저자 SharePoint 배포(위크0
  백업) — 2026-08-25 확보본은 README 공식 모델 resnet50conv4_netvlad_
  0_0_640_hard_resize_layer2(설명자 1024ch×64클러스터=65536차원, #32 판독).
- parser_vg 기결함 2건(#33, 실측 재현): ① parse_arguments() 가 sys.argv 를
  직접 읽어 파이프라인 argv 를 오염 ② 후처리가 device_count()>=2 면 정의되지
  않은 args.criterion 을 참조해 AttributeError(저자는 1-GPU 환경). 어댑터에서
  빈 argv 교체 + 파싱 중 1-GPU 마스킹으로 우회한다. module-level 제3자
  import 5종(sklearn·faiss·transformers·google_drive_downloader·timm)은
  서버 스크립트 #33 설치분.
- topological_map_localization.py 기결함 1건(#37 서버 실측): run_prediction
  {,_reject} 의 비이웃 균등분산항이 (1-alpha)/len(rest_of_graph) 인데,
  ego_graph(radius_bayesian)가 전 노드를 덮는 소규모 그래프(c3vd entry
  부분그래프 3노드 체인 × radius 2)에서 rest_of_graph=[] 로 ZeroDivisionError.
  install_localization_guards() 로 클래스 메서드를 가드본으로 교체한다.
- visualization_utils 기결함 1건(87 sci-rc-scale-001 서버 실측): 모듈 최상위에서
  공유 mapping_frames 디렉터리를 rmtree→재생성한다. 풀 워커가 동시에 첫
  임포트하면 같은 디렉터리를 동시에 지우다가 FileNotFoundError 로 죽는다
  (4워커 동시 시작에 3사망·1생존). _import_topological 파일 락으로 임포트를
  직렬화한다 — 외부 레포는 무수정.
"""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

from . import Availability, repo_available, repo_path

DEFAULT_CKPT = "weights/colonmapper/resnet50conv4_netvlad_0_0_640_hard_resize_layer2/best_model.pth"

# mapping_vg.py C3VD 분기 기준값 — 오버라이드 없으면 이 값 그대로
# (kci-4v-s03-001 재현성). sweep(#37)·최종 실행(#38)이 cfg 로 조정한다.
DEFAULT_CONF = {
    "radius_bayesian": 2,
    "multi_descriptor_node": False,
    "max_skipped": 10,
    "matching_node": "half",
}
DEFAULT_VERIFICATION = {
    "use_nn_matcher": False,
    "resize": [675, 506],
    "superpoint": {"nms_radius": 3, "keypoint_threshold": 0.001, "max_keypoints": 4096},
    "superglue": {"weights": "indoor", "sinkhorn_iterations": 20, "match_threshold": 0.2},
    "nn": {"distance_thresh": 0.7, "mutual_check": False},
}
# 로컬라이제이션 국면(#37) — topological_mapping 이 전방향 성장만 해서
# 재방문 검출이 매핑 결과에 원리적으로 발생하지 않기 때문(2026-08-26 #36
# 회수 소스 판독: check_medium_term_similarity_proto_node 는 현재 proto-node
# 와만 비교). 저자 2국면 프로토콜(mapping_vg.py "entry map → withdrawal
# localize")대로 별도 국면에서 TopologicalMapLocalization.localize 를 돈다.
# multiple 은 저자 conf 의 multiple_to_localize 와 같은 서브샘플 개념.
DEFAULT_LOCALIZATION = {
    "enabled": False,               # s01 이 매핑 후 이 국면 실행(#38 — kci-4v-s04-001)
    "threshold_probability": 0.5,   # 베이지안 집계 확률 게이트(로컬라이제이션 판정)
    "likelihood_threshold": 0.5,    # estimate_similarities_topk 원시 유사도 게이트
    "multiple": 2,                  # 로컬라이제이션 프레임 서브샘플 주기
    "revisit_gap": 150,             # 재방문 판정 갭(레지스트리 프레임 — 원본 300·약 10초)
    "entry_boundary": "median",     # entry 절단 위치 정책(현재 median 만 구현)
    "reject_strategy": "non-localized",  # reject=None 경로 미사용(클래스 요구 키)
    "reject_outliers": False,
}


def _deep_merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def build_conf(cfg: dict, save_path: str | Path, short_sim: float,
               device: str = "cuda") -> dict:
    """topological_mapping conf 조립 — 기본값 + topology.colonmapper 오버라이드.

    cfg 키(둘 다 선택, 중첩 dict는 부분 병합):
      topology.colonmapper.conf         max_skipped·radius_bayesian 등
      topology.colonmapper.verification superglue.match_threshold·resize 등
    device 는 인자로 강제 주입(검증기가 오버라이드로 디바이스를 바꾸지 못함).
    """
    cm = cfg.get("topology", {}).get("colonmapper", {})
    verification = _deep_merge(DEFAULT_VERIFICATION, cm.get("verification", {}))
    verification["device"] = device
    conf = _deep_merge(DEFAULT_CONF, cm.get("conf", {}))
    conf["save_path"] = str(save_path)
    conf["short_sim"] = short_sim
    conf["verification"] = verification
    return conf


def localization_params(cfg: dict) -> dict:
    """topology.colonmapper.localization 병합 결과(전체 키 항상 존재)."""
    cm = cfg.get("topology", {}).get("colonmapper", {})
    return _deep_merge(DEFAULT_LOCALIZATION, cm.get("localization", {}))


def build_localization_conf(cfg: dict, save_path: str | Path, short_sim: float,
                            threshold_probability: float, device: str = "cuda") -> dict:
    """TopologicalMapLocalization conf 조립 — 클래스가 읽는 키만 담는다.

    threshold_probability 는 변형별 값이 우선(sweep), 없으면 localization cfg.
    """
    cm = cfg.get("topology", {}).get("colonmapper", {})
    loc = _deep_merge(DEFAULT_LOCALIZATION, cm.get("localization", {}))
    if threshold_probability is not None:
        loc["threshold_probability"] = threshold_probability
    verification = _deep_merge(DEFAULT_VERIFICATION, cm.get("verification", {}))
    verification["device"] = device
    conf = _deep_merge(DEFAULT_CONF, cm.get("conf", {}))
    conf.update({
        "save_path": str(save_path),
        "short_sim": short_sim,
        "threshold_probability": loc["threshold_probability"],
        "reject_strategy": loc["reject_strategy"],
        "reject_outliers": loc["reject_outliers"],
        "verification": verification,
    })
    return conf


def entry_subgraph(graph_dict: dict, member_idxs: dict[int, list[int]],
                   boundary: int) -> dict:
    """entry(삽입상) 구간 부분그래프 — 노드 id 접두사 절단.

    매핑이 전방향 성장이므로 노드 id 는 시간순(0,1,2,...). boundary(idx)
    이전에 시작한(min 구성프레임 idx < boundary) 마지막 노드까지 유지해
    회수상 노드의 자기오염을 차단한다(저자 entry-map 프로토콜).
    """
    last = -1
    for nid in graph_dict["node_ids"]:
        members = member_idxs.get(nid)
        if members and min(members) < boundary:
            last = nid
        else:
            break  # 시작점은 단조 — 한 번 넘으면 이후 전부 넘는다
    keep = last + 1
    return {
        "node_ids": list(graph_dict["node_ids"][:keep]),
        "n_frames": list(graph_dict["n_frames"][:keep]),
        "images": list(graph_dict["images"][:keep]),
        "descriptors": list(graph_dict["descriptors"][:keep]),
        "entry_boundary_node": last,
    }


# ── run_prediction 0분결 가드(#37 서버 실측, 레포 무수정) ──────────
# 상류(3e2dedf) run_prediction 은 노드별로 ego_graph(radius_bayesian) 이웃에
# alpha 질량을 균등분산하고 남은 (1-alpha) 질량을 비이웃에 균등분산한다.
# 소규모 그래프(c3vd entry 부분그래프 3노드 체인 × radius 2)에서는 ego 가
# 전 노드를 덮어 비이웃 리스트가 빈 리스트가 되고 (1-alpha)/len([]) 로
# ZeroDivisionError. 비이웃이 없으면 그 질량은 분산 불가능하므로 버리고,
# update_probabilities 의 정규화(p_kt /= sum(p_kt))가 흡수한다 — 균등
# prior 로의 누출 없이 수학적으로 동등.

def _ego_neighbors(nx_graph, node_id: int, radius) -> list:
    import networkx as nx
    return list(nx.ego_graph(nx_graph, node_id, radius=radius).nodes())


def guarded_run_prediction(nodes: dict, nx_graph, radius_bayesian,
                           alpha: float = 0.95) -> list:
    """상류 run_prediction 재현 + 빈 비이웃 가드. nodes: {id: node(probability)}."""
    import numpy as np
    p_kt_pred = np.zeros(len(nodes))
    for _id, node in nodes.items():
        neighbors = _ego_neighbors(nx_graph, _id, radius_bayesian)
        p_kt_pred[neighbors] += (alpha / len(neighbors)) * node.probability
        rest = [n.id for n in nodes.values() if n.id not in neighbors]
        if rest:
            p_kt_pred[rest] += ((1 - alpha) / len(rest)) * node.probability
    return list(p_kt_pred)


def guarded_run_prediction_reject(nodes: dict, nx_graph, radius_bayesian,
                                  reject_probability: float) -> tuple[list, float]:
    """상류 run_prediction_reject 재현 + 동일 가드. 반환 (p_kt_pred, reject_prediction).

    상류는 루프 안에서 self.reject_prediction 을 갱신하므로 반환값으로 돌려
    호출부가 self 에 반영한다. 현재 파이프라인은 reject=None 미사용 —
    활성화 시 동일 0분결을 예방하기 위해 함께 가드한다.
    """
    import numpy as np
    p_kt_pred = np.zeros(len(nodes))
    reject_prediction = 0.5 * reject_probability
    p_kt_pred += (0.5 / len(nodes)) * reject_probability
    for _id, node in nodes.items():
        reject_prediction += 0.1 * node.probability
        neighbors = _ego_neighbors(nx_graph, _id, radius_bayesian)
        p_kt_pred[neighbors] += (0.89 / len(neighbors)) * node.probability
        rest = [n.id for n in nodes.values() if n.id not in neighbors]
        if rest:
            p_kt_pred[rest] += (0.01 / len(rest)) * node.probability
    return list(p_kt_pred), reject_prediction


def install_localization_guards(cls) -> None:
    """TopologicalMapLocalization.run_prediction{,_reject} 을 가드본으로 교체.

    parser_vg 우회(#33)와 같은 어댑터 계층 패치 — externals/colonmapper
    클론은 수정하지 않는다. 멱등(_prediction_guards_installed 마커).
    """
    if getattr(cls, "_prediction_guards_installed", False):
        return

    def run_prediction(self, alpha: float = 0.95):
        return guarded_run_prediction(self.nodes, self.nx_graph,
                                      self.radius_bayesian, alpha)

    def run_prediction_reject(self):
        p, reject_prediction = guarded_run_prediction_reject(
            self.nodes, self.nx_graph, self.radius_bayesian,
            self.reject_probability)
        self.reject_prediction = reject_prediction
        return p

    cls.run_prediction = run_prediction
    cls.run_prediction_reject = run_prediction_reject
    cls._prediction_guards_installed = True


def available(cfg: dict) -> Availability:
    reasons, warnings = [], []
    ok, msg = repo_available(cfg, "colonmapper")
    if not ok:
        reasons.append(msg)
    ckpt = Path(cfg.get("topology", {}).get("colonmapper", {}).get("ckpt", DEFAULT_CKPT))
    if not ckpt.is_absolute():
        ckpt = repo_path(cfg, "colonmapper").parent.parent / ckpt  # code_root 기준
    if not ckpt.exists():
        reasons.append(f"가중치 없음: {ckpt} (저자 SharePoint 배포 — 위크0 백업)")
    try:
        import torch  # noqa: F401
    except ImportError:
        reasons.append("torch 미설치 (GPU 머신 필수)")
    try:
        import kornia  # noqa: F401
        warnings.append("kornia 설치됨 — verification 경로 사용 가능")
    except ImportError:
        warnings.append("kornia 미설치 — verification(SuperPoint/SuperGlue) 불가")
    return Availability(ok=not reasons, reasons=reasons, warnings=warnings)


def _setup_syspath(cfg: dict) -> Path:
    root = repo_path(cfg, "colonmapper")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root


def _import_topological(qualname: str):
    """topological.* 최초 임포트를 파일 락으로 직렬화 — 모듈 최상위 rmtree 경합 방지.

    visualization_utils 임포트 시 공유 mapping_frames 디렉터리를 rmtree→재생성
    한다(87 실측). 풀 워커 N개가 동시에 첫 임포트하면 같은 디렉터리를 동시에
    지우다가 이미 지워진 항목에서 FileNotFoundError 로 죽는다. 락으로 한
    프로세스씩 임포트하면 이후 임포트의 rmtree 는 재생성된 빈 디렉터리만
    지워 무경합 통과한다. mapping_frames 는 라이브러리 시각화 스크래치일
    뿐 — 그래프 pickle 은 run 디렉터리에 저장되므로 과학 산출과 무관하다.
    fcntl 은 Linux 전용이라 함수 내 임포트(로컬 목 테스트는 미경유).
    """
    mod = sys.modules.get(qualname)
    if mod is not None:
        return mod
    import fcntl
    import importlib
    import tempfile
    lock_p = Path(tempfile.gettempdir()) / "endovision-topological-import.lock"
    with open(lock_p, "w", encoding="utf-8") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        try:
            return importlib.import_module(qualname)
        finally:
            fcntl.flock(lf, fcntl.LOCK_UN)


def build_model(cfg: dict, ckpt_path: str | Path, device: str = "cuda"):
    """mapping_vg.py 의 모델 로딩 절차를 최소복제 (레포 무수정)."""
    import torch  # noqa: F401
    _setup_syspath(cfg)
    import vg_networks.parser_vg as parser
    import vg_networks.util as util
    from vg_networks import network

    # parser_vg 기결함 2건(레포 무수정 우회 — 실측 재현 확인):
    # ① parse_arguments() 가 인자 없이 sys.argv 를 직접 읽는다 → 파이프라인
    #   argv 오염·TypeError 방지 위해 빈 argv 로 교체. ② 후처리가 정의되지
    #   않은 args.criterion 을 참조(device_count()>=2 에서만 평가 — 4-GPU
    #   서버에서 AttributeError). 파싱 동안에만 1-GPU로 마스킹. finally 원복.
    _orig_argv = sys.argv
    _orig_device_count = torch.cuda.device_count
    sys.argv = ["parser_vg"]
    torch.cuda.device_count = lambda: 1
    try:
        args = parser.parse_arguments()  # 순수 기본값
    finally:
        sys.argv = _orig_argv
        torch.cuda.device_count = _orig_device_count
    args.resume = str(ckpt_path)
    model_conf = Path(ckpt_path).parent.name
    new_args, _short_sim, _radenovic = util.get_configuration(model_conf)
    args.__dict__.update(new_args)
    model = network.GeoLocalizationNet(args).to(args.device)
    model = util.resume_model(args, model)
    model = torch.nn.DataParallel(model)
    model.eval()
    return model


def run_mapping(cfg: dict, image_paths: list[str], save_path: str | Path, model=None):
    """한 영상(프레임 경로 리스트)에 대한 위상지도 구축 → graph pickle 저장.

    반환: {"graph": 객체, "model": 로딩된 모델(영상 간 재사용용)}.
    """
    import torch
    import torchvision.transforms as T

    ckpt = Path(cfg.get("topology", {}).get("colonmapper", {}).get("ckpt", DEFAULT_CKPT))
    if model is None:
        model = build_model(cfg, ckpt)
    # output_dim·short_sim 은 상류 방식 그대로 실측·도출한다(2026-08-25 #32).
    # mapping_vg.py: args.features_dim *= netvlad_clusters — network.py 가 백본
    # 채널을 동적 측정하므로(conv4 절단 ResNet50 → 1024ch × 64클러스터 = 65536,
    # cct384 라면 384 × 64 = 24576) 상수 추측(구 4096) 대신 더미 순전파로 확정.
    with torch.no_grad():
        device = next(model.parameters()).device
        output_dim = int(model(torch.zeros(1, 3, 224, 224, device=device)).shape[1])
    _setup_syspath(cfg)
    import vg_networks.util as util
    _, short_sim, _radenovic = util.get_configuration(ckpt.parent.name)

    # conf 는 build_conf 가 cfg 오버라이드와 병합해 조립(#36) — 기본값은
    # mapping_vg.py C3VD 분기와 동일(radius_bayesian 2·max_skipped 10·half).
    conf = build_conf(cfg, save_path, short_sim,
                      device="cuda" if torch.cuda.is_available() else "cpu")

    topological_mapping = _import_topological(
        "topological.colonmapper").topological_mapping

    transform = T.Compose([
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    graph = topological_mapping(
        conf, model, image_paths, image_size=[480, 640], output_dim=output_dim,
        transform=transform, vg=True, plot=False,
    )
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    graph.save_graph()
    return {"graph": graph, "model": model}


def run_localization(cfg: dict, graph_pkl: str | Path, frame_paths: list[str],
                     frame_idxs: list[int], model=None, boundary: int | None = None,
                     threshold_probability: float | None = None,
                     short_sim: float | None = None) -> dict:
    """그래프 pickle 위 베이지안 로컬라이제이션 — 재방문 검출 국면(#37).

    프레임을 순회하며 TopologicalMapLocalization.localize 로 기존 노드에
    배정한다. boundary(idx)를 주면 entry 부분그래프로 좁힌다(회수상 노드
    자기오염 차단 — 저자 entry-map 프로토콜). 서브샘픨 주기·유사도 게이트는
    topology.colonmapper.localization(multiple·likelihood_threshold).
    반환: {"rows": [{path, t, loop_id, prob}], "n_nodes", "entry_only",
           "node_max_idx": {node_id: 최대 구성 idx}, "degenerate"?}.
    torch·외부 레포 import 는 함수 내부 — 목 테스트 환경 부담 없음.
    """
    import torch
    import torchvision.transforms as T

    ckpt = Path(cfg.get("topology", {}).get("colonmapper", {}).get("ckpt", DEFAULT_CKPT))
    if model is None:
        model = build_model(cfg, ckpt)
    params = localization_params(cfg)
    if threshold_probability is None:
        threshold_probability = params["threshold_probability"]
    if short_sim is None:
        _setup_syspath(cfg)
        import vg_networks.util as util
        _, short_sim, _ = util.get_configuration(ckpt.parent.name)

    with open(graph_pkl, "rb") as f:
        graph_dict = pickle.load(f)
    entry_only = boundary is not None
    idx_of = {Path(p).name: t for p, t in zip(frame_paths, frame_idxs)}
    member_idxs = {
        nid: [idx_of[Path(p).name] for p in paths if Path(p).name in idx_of]
        for nid, paths in zip(graph_dict["node_ids"], graph_dict["images"])
    }
    if entry_only:
        graph_dict = entry_subgraph(graph_dict, member_idxs, boundary)
        kept = set(graph_dict["node_ids"])
        member_idxs = {nid: m for nid, m in member_idxs.items() if nid in kept}
    # 재방문 갭 판정용 — 실제 사용 그래프(entry 절단 후)의 노드별 최대 구성 idx
    node_max_idx = {nid: max(m) for nid, m in member_idxs.items() if m}

    if len(graph_dict["node_ids"]) <= 2:
        # 상류 update_probabilities 는 노드>2 분기에서만 판정(max_value 가
        # 거기서만 정의 — 그 밖은 미정의 변수 접근으로 crash). 미충족 소형
        # 그래프는 전 프레임 미배정으로 기록·종결(37b 재실행 전 예방).
        multiple = max(1, int(params["multiple"]))
        t_of = {Path(p).name: t for p, t in zip(frame_paths, frame_idxs)}
        return {
            "rows": [{"path": p, "t": t_of[Path(p).name], "loop_id": None, "prob": None}
                     for p in list(frame_paths)[::multiple]],
            "n_nodes": len(graph_dict["node_ids"]),
            "entry_only": entry_only,
            "node_max_idx": node_max_idx,
            "degenerate": True,
        }

    _setup_syspath(cfg)
    from datasets.vg_genericdataset import ImagesFromListVG
    LikelihoodEstimator = _import_topological(
        "topological.likelihood").LikelihoodEstimator
    TopologicalMapLocalization = _import_topological(
        "topological.topological_map_localization").TopologicalMapLocalization
    install_localization_guards(TopologicalMapLocalization)

    save_path = Path(graph_pkl).parent / (Path(graph_pkl).stem + "_loc.tmp")
    conf = build_localization_conf(
        cfg, save_path, short_sim, threshold_probability,
        device="cuda" if torch.cuda.is_available() else "cpu")
    likelihood = LikelihoodEstimator(
        True, method="topk", top_k=7, short_sim=short_sim,
        threshold=params["likelihood_threshold"])
    graph = TopologicalMapLocalization(
        conf, likelihood_estimator=likelihood, vg=True, reject=None)
    graph.read_image = False  # initialize_graph 이 경로를 갈아끼움 — imread 방지
    graph.initialize_graph(graph_dict, initial_node=0)

    multiple = max(1, int(params["multiple"]))
    paths = list(frame_paths)[::multiple]
    transform = T.Compose([
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    loader = torch.utils.data.DataLoader(
        ImagesFromListVG(root="", images=paths, imsize=[480, 640], transform=transform),
        batch_size=1, shuffle=False, num_workers=8, pin_memory=True)

    t_of = {Path(p).name: t for p, t in zip(frame_paths, frame_idxs)}
    rows: list[dict] = []
    with torch.no_grad():
        for i, inp in enumerate(loader):
            inp = inp.cuda()
            descriptor = likelihood.extract_descriptor(model, inp, [1], 1)
            descriptor = descriptor.view(descriptor.shape[0], 1)
            loop_found, loop_id, prob = graph.localize(paths[i], descriptor, True)
            rows.append({
                "path": paths[i],
                "t": t_of[Path(paths[i]).name],
                "loop_id": int(loop_id) if loop_found else None,
                "prob": round(float(prob), 4) if isinstance(prob, (int, float)) else None,
            })
    return {"rows": rows, "n_nodes": len(graph.nodes), "entry_only": entry_only,
            "node_max_idx": node_max_idx}


def parse_graph(pkl_path: str | Path) -> dict:
    """save_graph() pickle → {node_id: [프레임 경로, ...]}, reject 프레임 목록."""
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)
    node_images = {nid: list(imgs) for nid, imgs in zip(data["node_ids"], data["images"])}
    return {
        "node_images": node_images,
        "n_frames_per_node": dict(zip(data["node_ids"], data["n_frames"])),
        "reject": list(data.get("reject", [])),
        "mapped_frames": list(data.get("mapped_frames", [])),
    }


def node_rows_from_graph(pkl_path: str | Path, frame_rows: list[dict]) -> list[dict]:
    """우리 frame registry 와 graph pickle 을 조인 → node registry 행.

    노드에 배정되지 않은 프레임(reject 등)은 node_id=None, assigned=False 로
    유지한다 — '버려진 프레임 은폐 금지'(평가 투명성).
    """
    parsed = parse_graph(pkl_path)
    path_to_node: dict[str, object] = {}
    for nid, paths in parsed["node_images"].items():
        for p in paths:
            path_to_node[Path(p).name] = nid
    rows = []
    for fr in frame_rows:
        nid = path_to_node.get(Path(fr["path"]).name)
        rows.append({
            "frame_id": fr["frame_id"],
            "video_id": fr["video_id"],
            "node_id": nid,
            "t": fr["idx"],
            "assigned": nid is not None,
            "quality": fr.get("quality"),
        })
    return rows


# ── 목(mock) 백엔드: 퇴화 위상지도 ─────────────────────────────

def mock_node_rows(frame_rows: list[dict], span: int = 40) -> list[dict]:
    """span 프레임마다 노드 할당. 후반부는 전반 노드를 미러 재방문(퇴화 모사).

    검사 앞부분은 매 span 새 노드, 뒷부분은 대응 전반 노드를 재할당 —
    삽입/회수 재관찰 구조의 최소 모양만 재현(위상 품질 주장 없음).
    """
    by_video: dict[str, list[dict]] = {}
    for fr in frame_rows:
        by_video.setdefault(fr["video_id"], []).append(fr)
    rows = []
    for vid, frs in by_video.items():
        frs = sorted(frs, key=lambda r: r["idx"])
        n = len(frs)
        half_spans = max(1, (n // 2) // span + 1)
        for fr in frs:
            span_idx = fr["idx"] // span
            if fr["idx"] < n // 2:
                nid = f"{vid}-n{span_idx:03d}"
            else:
                mirror = max(0, (n - 1 - fr["idx"]) // span)
                nid = f"{vid}-n{min(mirror, half_spans - 1):03d}"
            rows.append({
                "frame_id": fr["frame_id"], "video_id": vid, "node_id": nid,
                "t": fr["idx"], "assigned": True, "quality": fr.get("quality"),
            })
    return rows
