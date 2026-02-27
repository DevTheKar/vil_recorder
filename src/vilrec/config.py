from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import yaml

@dataclass(frozen=True)
class SessionCfg:
    out_dir: Path
    duration_sec: float
    max_pair_dt_ms: float
    drop_policy: str
    queue_size: int

@dataclass(frozen=True)
class OusterCfg:
    host: str
    intensity_field: str
    save_metadata: bool

@dataclass(frozen=True)
class CameraCfg:
    index: int
    api: str
    save_ext: str

@dataclass(frozen=True)
class AppCfg:
    session: SessionCfg
    ouster: OusterCfg
    camera: CameraCfg

def load_cfg(path: str | Path) -> AppCfg:
    path = Path(path)
    d = yaml.safe_load(path.read_text())

    s = d["session"]
    o = d["ouster"]
    c = d["camera"]

    session = SessionCfg(
        out_dir=Path(s["out_dir"]),
        duration_sec=float(s["duration_sec"]),
        max_pair_dt_ms=float(s["max_pair_dt_ms"]),
        drop_policy=str(s.get("drop_policy", "drop_newest")),
        queue_size=int(s.get("queue_size", 300)),
    )
    ouster = OusterCfg(
        host=str(o["host"]),
        intensity_field=str(o.get("intensity_field", "SIGNAL")),
        save_metadata=bool(o.get("save_metadata", True)),
    )
    camera = CameraCfg(
        index=int(c.get("index", 0)),
        api=str(c.get("api", "DSHOW")),
        save_ext=str(c.get("save_ext", "jpg")),
    )
    return AppCfg(session=session, ouster=ouster, camera=camera)
