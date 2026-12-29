"""Backend ODL cho chùm quạt 2D trên CPU, tái lập nhân CUDA của ASTRA 2.3.0
(cuda/2d/fan_fp.cu và fan_bp.cu). Không cần GPU, không cần gói astra-toolbox.
Dùng: gọi install() TRƯỚC khi dựng bất kỳ toán tử hay mô hình nào."""
import threading
import numpy as np
import scipy.sparse as sp
import torch

_LOCK = threading.Lock()
_CACHE = {}


def _vectors(geometry):
    """(srcX, srcY, dX, dY, uX, uY) cho từng góc, đúng quy ước astra 'fanflat_vec' của ODL."""
    rot = np.array([[0.0, 1.0], [-1.0, 0.0]])  # quay -90 độ
    ang = geometry.angles
    src = geometry.src_position(ang) @ rot.T
    mid = geometry.det_point_position(ang, float(np.ravel(geometry.det_params.mid_pt)[0])) @ rot.T
    u = geometry.det_axis(ang) @ rot.T * float(geometry.det_partition.cell_sides[0])
    return np.hstack([src, mid, u])


def _csr(m):
    return torch.sparse_csr_tensor(
        torch.from_numpy(m.indptr.astype(np.int32)), torch.from_numpy(m.indices.astype(np.int32)),
        torch.from_numpy(m.data.astype(np.float32)), size=m.shape)


def _build_forward(V, nd, n, px):
    """Chiếu thuận: đi theo trục chính của tia, nội suy tuyến tính theo trục còn lại."""
    k = np.arange(n); c = 0.5 * n - 0.5; X = k - c; Y = c - k
    blocks = []
    for sx, sy, dx, dy, ux, uy in V:
        t = np.arange(nd) + 0.5 - 0.5 * nd
        ex, ey = dx + t * ux, dy + t * uy
        hor = np.abs(ey - sy) <= np.abs(ex - sx)
        with np.errstate(divide="ignore", invalid="ignore"):
            al = np.where(hor, (sy - ey) / (sx - ex), (sx - ex) / (sy - ey))
        pos = np.where(hor[:, None], c - al[:, None] * X - (sy - al * sx)[:, None],
                       c + al[:, None] * Y + (sx - al * sy)[:, None])
        w = (np.sqrt(al ** 2 + 1) * px)[:, None]
        i0 = np.floor(pos).astype(np.int64); f = pos - i0
        R, C, D = [], [], []
        for i, ww in ((i0, 1 - f), (i0 + 1, f)):
            m = (i >= 0) & (i < n) & (ww > 0); r, s = np.nonzero(m); ii = i[m]
            R.append(r); C.append(np.where(hor[r], ii * n + s, s * n + ii)); D.append((ww * w)[m].astype(np.float32))
        blocks.append(sp.csr_matrix((np.concatenate(D), (np.concatenate(R), np.concatenate(C))), shape=(nd, n * n)))
    return _csr(sp.vstack(blocks, format="csr"))


def _build_backward(V, nd, n, px):
    """Chiếu ngược theo pixel, trọng số mật độ tia 1/fDen như devFanBP<false>."""
    na = len(V); c = 0.5 * n - 0.5; k = np.arange(n)
    XX, YY = (a.ravel() for a in np.meshgrid(k - c, c - k))
    idx = np.zeros((n * n, na, 2), np.int32); val = np.zeros((n * n, na, 2), np.float32)
    det = lambda p, q: p[0] * q[1] - p[1] * q[0]
    for a, (sx, sy, dx, dy, ux, uy) in enumerate(V):
        d = (dx - 0.5 * nd * ux, dy - 0.5 * nd * uy); s = (sx, sy); u = (ux, uy)
        sd = (sx - d[0], sy - d[1]); sc = np.hypot(ux, uy) / det(u, sd)
        fr = 1.0 / (sc * (det(u, s) + uy * XX - ux * YY))
        T = sc * (det(s, d) + sd[1] * XX - sd[0] * YY) * fr - 0.5
        i0 = np.floor(T).astype(np.int64); f = T - i0
        for j, (i, ww) in enumerate(((i0, 1 - f), (i0 + 1, f))):
            ok = (i >= 0) & (i < nd)
            idx[:, a, j] = a * nd + np.clip(i, 0, nd - 1); val[:, a, j] = np.where(ok, ww * fr * px, 0)
    return torch.sparse_csr_tensor(torch.arange(0, n * n * na * 2 + 1, na * 2, dtype=torch.int32),
                                   torch.from_numpy(idx.reshape(-1)), torch.from_numpy(val.reshape(-1)),
                                   size=(n * n, na * nd))


class CudaCompatImpl:
    def __init__(self, geometry, vol_space, proj_space):
        self.geometry, self.vol_space, self.proj_space = geometry, vol_space, proj_space
        mp = geometry.motion_partition
        self.key = (vol_space.shape, proj_space.shape, round(float(mp.min_pt[0]), 6), round(float(mp.max_pt[0]), 6))

    def _matrix(self, kind):
        with _LOCK:
            k = (kind,) + self.key
            if k not in _CACHE:  # dựng khi cần và dùng chung giữa các mô hình cùng hình học
                n, px = self.vol_space.shape[0], float(self.vol_space.cell_sides[0])
                build = _build_forward if kind == "A" else _build_backward
                _CACHE[k] = build(_vectors(self.geometry) / px, self.proj_space.shape[1], n, px)
            return _CACHE[k]

    def _apply(self, kind, x, space, out, scale):
        v = torch.from_numpy(np.array(x, dtype=np.float32).reshape(-1))
        y = (self._matrix(kind) @ v).numpy().reshape(space.shape) * np.float32(scale)
        if out is None:
            return space.element(y)
        out[:] = y
        return out

    def call_forward(self, x, out=None, **kw):
        return self._apply("A", x, self.proj_space, out, 1.0)

    def call_backward(self, x, out=None, **kw):
        s = float(self.proj_space.weighting.const) / float(self.vol_space.weighting.const)
        return self._apply("B", x, self.vol_space, out, s)


def install():
    import odl.tomo.operators.ray_trafo as rt
    rt.RAY_TRAFO_IMPLS["astra_cpu"] = CudaCompatImpl
