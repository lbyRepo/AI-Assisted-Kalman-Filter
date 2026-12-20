"""Navigation state and reference-frame containers (torch)."""

from __future__ import annotations

from dataclasses import dataclass, fields
import math
from typing import Any, Dict, Optional, Tuple

import torch

from .frames import (
    dcm_ecef_to_ned,
    dcm_to_euler_zyx,
    geodetic_to_ecef,
    geodetic_to_ned,
    ned_to_geodetic,
    quat_normalize,
    quat_to_dcm,
)


@dataclass
class ReferenceFrame:
    """Local NED origin used for all external NED positions.

    The reference origin can be a scalar (all samples share it) or have a
    leading batch dimension matching the state batch dimension.  Internal
    navigation states stay geodetic; NED positions exported to users,
    measurements and features are relative to this origin.
    """

    lat0_rad: Any
    lon0_rad: Any
    h0: Any = 0.0

    @classmethod
    def from_geodetic(
        cls, lat0_deg: float, lon0_deg: float, h0_m: float = 0.0
    ) -> "ReferenceFrame":
        """Build a reference origin from latitude/longitude in degrees and height [m]."""
        return cls(
            lat0_rad=float(lat0_deg) * math.pi / 180.0,
            lon0_rad=float(lon0_deg) * math.pi / 180.0,
            h0=float(h0_m),
        )

    @property
    def lat0_deg(self) -> Any:
        return self.lat0_rad * 180.0 / math.pi if isinstance(self.lat0_rad, torch.Tensor) and self.lat0_rad.dim() else float(self.lat0_rad) * 180.0 / math.pi

    @property
    def lon0_deg(self) -> Any:
        return self.lon0_rad * 180.0 / math.pi if isinstance(self.lon0_rad, torch.Tensor) and self.lon0_rad.dim() else float(self.lon0_rad) * 180.0 / math.pi

    def _t(self, dtype, device):
        def conv(x):
            if isinstance(x, torch.Tensor):
                return x.to(dtype=dtype, device=device)
            return torch.tensor(x, dtype=dtype, device=device)

        return conv(self.lat0_rad), conv(self.lon0_rad), conv(self.h0)

    def origin_ecef(self, dtype=torch.float64, device=None) -> torch.Tensor:
        lat, lon, h = self._t(dtype, device)
        return geodetic_to_ecef(lat, lon, h)

    def dcm_ecef_to_ned(self, dtype=torch.float64, device=None) -> torch.Tensor:
        lat, lon, _h = self._t(dtype, device)
        return dcm_ecef_to_ned(lat, lon)

    def geodetic_to_ned(self, lat, lon, h) -> torch.Tensor:
        """NED position relative to this origin (accepts batched torch tensors)."""
        tensors = [x for x in (lat, lon, h) if isinstance(x, torch.Tensor)]
        like = tensors[0] if tensors else torch.zeros((), dtype=torch.float64)
        lat_t = torch.as_tensor(lat, dtype=like.dtype, device=like.device)
        lon_t = torch.as_tensor(lon, dtype=like.dtype, device=like.device)
        h_t = torch.as_tensor(h, dtype=like.dtype, device=like.device)
        lat0, lon0, h0 = self._t(like.dtype, like.device)
        return geodetic_to_ned(lat_t, lon_t, h_t, lat0, lon0, h0)

    def ned_to_geodetic(self, p_ned: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Geodetic coordinates of an NED position relative to this origin."""
        lat0, lon0, h0 = self._t(p_ned.dtype, p_ned.device)
        return ned_to_geodetic(p_ned, lat0, lon0, h0)

    def to_dict(self) -> Dict[str, float]:
        """Serialisable scalar origin (for metadata/manifests)."""
        def scalar(x):
            if isinstance(x, torch.Tensor):
                if x.numel() != 1:
                    raise ValueError("to_dict only supports scalar reference frames")
                return float(x.reshape(-1)[0])
            return float(x)

        return {
            "lat0_rad": scalar(self.lat0_rad),
            "lon0_rad": scalar(self.lon0_rad),
            "h0": scalar(self.h0),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ReferenceFrame":
        return cls(lat0_rad=float(d["lat0_rad"]), lon0_rad=float(d["lon0_rad"]), h0=float(d.get("h0", 0.0)))


@dataclass
class NavState:
    """Nominal navigation state (all tensors, leading dimensions are batch dims).

    Fields
    ------
    lat, lon : geodetic latitude/longitude in radians, h in metres.
    v        : NED velocity [m/s], shape (..., 3).
    q        : Hamilton scalar-first quaternion ``q_nb`` (body->NED), shape (..., 4).
    b_a, b_g : accelerometer / gyroscope bias estimates in FRD [m/s^2, rad/s],
               shape (..., 3); optional (learned filter does not use them).
    """

    lat: torch.Tensor
    lon: torch.Tensor
    h: torch.Tensor
    v: torch.Tensor
    q: torch.Tensor
    b_a: Optional[torch.Tensor] = None
    b_g: Optional[torch.Tensor] = None

    def __post_init__(self) -> None:
        # Convert Python scalars to tensors following the dtype of the first tensor.
        anchor = None
        for name in ("lat", "lon", "h", "v", "q", "b_a", "b_g"):
            val = getattr(self, name)
            if isinstance(val, torch.Tensor):
                anchor = val
                break
        if anchor is None:
            anchor = torch.zeros((), dtype=torch.float64)
        for name in ("lat", "lon", "h", "v", "q", "b_a", "b_g"):
            val = getattr(self, name)
            if val is None:
                continue
            if not isinstance(val, torch.Tensor):
                val = torch.as_tensor(val, dtype=anchor.dtype, device=anchor.device)
            setattr(self, name, val)
        self.q = quat_normalize(self.q)

    # ------------------------------------------------------------------ shapes
    @property
    def batch_shape(self) -> torch.Size:
        return self.lat.shape

    def clone(self) -> "NavState":
        return NavState(**{f.name: (getattr(self, f.name).clone() if getattr(self, f.name) is not None else None) for f in fields(self)})

    def detach(self) -> "NavState":
        return NavState(**{f.name: (getattr(self, f.name).detach() if getattr(self, f.name) is not None else None) for f in fields(self)})

    def to(self, dtype: Optional[torch.dtype] = None, device: Optional[torch.device] = None) -> "NavState":
        return NavState(
            **{
                f.name: (
                    getattr(self, f.name).to(dtype=dtype, device=device)
                    if getattr(self, f.name) is not None
                    else None
                )
                for f in fields(self)
            }
        )

    # ---------------------------------------------------------------- attitude
    def dcm_bn(self) -> torch.Tensor:
        """Body->NED DCM ``R_nb``."""
        return quat_to_dcm(self.q)

    def euler_zyx(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """ZYX Euler angles ``(roll, pitch, yaw)`` in radians."""
        return dcm_to_euler_zyx(self.dcm_bn())

    # ---------------------------------------------------------------- position
    def position_ned(self, ref: ReferenceFrame) -> torch.Tensor:
        """NED position relative to *ref* [m], shape (..., 3)."""
        return ref.geodetic_to_ned(self.lat, self.lon, self.h)

    def pva_ned(self, ref: ReferenceFrame) -> Tuple[torch.Tensor, torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Return ``(p_ned, v_ned, (roll, pitch, yaw))`` in the reference NED frame."""
        return self.position_ned(ref), self.v, self.euler_zyx()

    def pva_vector(self, ref: ReferenceFrame) -> torch.Tensor:
        """9-vector ``[p_N,p_E,p_D,v_N,v_E,v_D,roll,pitch,yaw]``."""
        p = self.position_ned(ref)
        roll, pitch, yaw = self.euler_zyx()
        att = torch.stack([roll, pitch, yaw], dim=-1)
        return torch.cat([p, self.v, att], dim=-1)

    # ------------------------------------------------------------ constructors
    @classmethod
    def from_pva_ned(
        cls,
        ref: ReferenceFrame,
        p_ned: torch.Tensor,
        v_ned: torch.Tensor,
        euler_zyx: Optional[torch.Tensor] = None,
        q_nb: Optional[torch.Tensor] = None,
        b_a: Optional[torch.Tensor] = None,
        b_g: Optional[torch.Tensor] = None,
    ) -> "NavState":
        """Build a state from NED position/velocity and Euler angles or quaternion."""
        if q_nb is None:
            if euler_zyx is None:
                raise ValueError("provide euler_zyx or q_nb")
            from .frames import euler_zyx_to_dcm, dcm_to_quat

            q_nb = dcm_to_quat(euler_zyx_to_dcm(euler_zyx[..., 0], euler_zyx[..., 1], euler_zyx[..., 2]))
        lat, lon, h = ref.ned_to_geodetic(p_ned)
        return cls(lat=lat, lon=lon, h=h, v=v_ned, q=q_nb, b_a=b_a, b_g=b_g)

    @classmethod
    def from_geodetic(
        cls,
        lat_rad: torch.Tensor,
        lon_rad: torch.Tensor,
        h: torch.Tensor,
        v_ned: torch.Tensor,
        q_nb: torch.Tensor,
        b_a: Optional[torch.Tensor] = None,
        b_g: Optional[torch.Tensor] = None,
    ) -> "NavState":
        return cls(lat=lat_rad, lon=lon_rad, h=h, v=v_ned, q=q_nb, b_a=b_a, b_g=b_g)

    # ------------------------------------------------------- batch operations
    def index_select(self, index: torch.Tensor) -> "NavState":
        """Select leading batch entries (dim 0) with a LongTensor *index*."""
        def sel(x):
            return None if x is None else torch.index_select(x, 0, index)

        return NavState(**{f.name: sel(getattr(self, f.name)) for f in fields(self)})

    def scatter(self, index: torch.Tensor, values: "NavState") -> "NavState":
        """Return a copy with ``out[index] = values`` (differentiable, non-inplace on inputs)."""
        def sc(old, new):
            if old is None:
                return None
            out = old.clone()
            out[index] = new
            return out

        return NavState(
            **{f.name: sc(getattr(self, f.name), getattr(values, f.name)) for f in fields(self)}
        )

    def where(self, mask: torch.Tensor, other: "NavState") -> "NavState":
        """Per-batch select: ``out = self where mask else other`` (mask shape (B,))."""
        def expand(x):
            return x.reshape(x.shape[0], *([1] * (x.dim() - 1))) if x is not None and x.dim() > 1 else x

        def wh(a, b):
            if a is None and b is None:
                return None
            if a is None:
                a = torch.zeros_like(b)
            if b is None:
                b = torch.zeros_like(a)
            m = expand(mask.to(torch.bool))
            return torch.where(m, a, b)

        return NavState(**{f.name: wh(getattr(self, f.name), getattr(other, f.name)) for f in fields(self)})


__all__ = ["ReferenceFrame", "NavState"]
