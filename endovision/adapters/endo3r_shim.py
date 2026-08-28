"""Endo3R demo.py 런타임 심 — 상류 device 버그 우회(외부 레포 무수정 원칙).

상류(wrld/Endo3R) dust3r/model.py 의 SpatialTempralMemory 는 forward() 내부에서
생성되며 sf_model(RAFT, raft-things.pth) 에 .cuda() 를 호출하지 않는다. 모델
전체가 CUDA 에 올려진 뒤 생성되는 이 서브모듈만 CPU 에 남아
"Input type (torch.cuda.FloatTensor) and weight type (torch.FloatTensor)" 로
정지한다(2026-08-24 스모크 4차 실측).

본 심을 demo.py 대신 진입점으로 실행하면:
  1) demo.py 위치를 sys.path[0] 에 추가(demo 는 레포 루트 기준 import),
  2) SpatialTempralMemory.__init__ 을 감싸 sf_model 을 CUDA 로 이동,
  3) demo.py 를 __main__ 으로 실행(argv 는 그대로 전달).

사용: python endo3r_shim.py <repo>/demo.py <demo 인자...>
"""

import runpy
import sys
from pathlib import Path

demo = Path(sys.argv[1]).resolve()
sys.argv = sys.argv[1:]
sys.path.insert(0, str(demo.parent))

import dust3r.model as _dm

_orig_init = _dm.SpatialTempralMemory.__init__


def _init_sf_model_cuda(self, *args, **kwargs):
    _orig_init(self, *args, **kwargs)
    m = getattr(self, "sf_model", None)
    if m is None:
        return
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available() and next(m.parameters()).device.type == "cpu":
        m.cuda()


_dm.SpatialTempralMemory.__init__ = _init_sf_model_cuda

runpy.run_path(str(demo), run_name="__main__")
