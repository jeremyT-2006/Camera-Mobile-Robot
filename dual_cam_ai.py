import argparse
import json
import math
import os
import sys
import threading
import time

import cv2
import numpy as np

USE_JETSON_INFERENCE = False
try:
    import jetson.inference
    import jetson.utils
    USE_JETSON_INFERENCE = True
except ImportError:
    try:
        import jetson_inference as _ji
        import jetson_utils as _ju

        class _JetsonCompat:
            inference = _ji
            utils = _ju

        jetson = _JetsonCompat()
        USE_JETSON_INFERENCE = True
    except ImportError:
        pass


CONFIG_FILE = "stitch_config.json"
BLEND_STEPS = [0, 16, 32, 64, 96]


def gstreamer_pipeline(
    sensor_id=0,
    capture_width=1640,
    capture_height=1232,
    display_width=640,
    display_height=480,
    framerate=30,
    flip_method=0,
):
    # IMX219 mode 1640x1232 (4:3, binning, FULL FOV) -> 640x480 (4:3) => khong meo ti le.
    return (
        f"nvarguscamerasrc sensor-id={sensor_id} ! "
        f"video/x-raw(memory:NVMM), width=(int){capture_width}, height=(int){capture_height}, "
        f"format=(string)NV12, framerate=(fraction){framerate}/1 ! "
        f"nvvidconv flip-method={flip_method} ! "
        f"video/x-raw, width=(int){display_width}, height=(int){display_height}, format=(string)BGRx ! "
        "videoconvert ! "
        "video/x-raw, format=(string)BGR ! appsink drop=1 max-buffers=1"
    )


class CameraStream:
    """Doc camera CSI bang luong rieng de 2 mat it tre."""

    def __init__(self, sensor_id, width=640, height=480, framerate=30, flip_method=0):
        self.sensor_id = sensor_id
        self.pipeline = gstreamer_pipeline(
            sensor_id=sensor_id,
            display_width=width,
            display_height=height,
            framerate=framerate,
            flip_method=flip_method,
        )
        self.cap = cv2.VideoCapture(self.pipeline, cv2.CAP_GSTREAMER)
        self.opened = self.cap.isOpened()
        self.lock = threading.Lock()
        self.frame = None
        self.running = False
        self.thread = None

    def start(self):
        if not self.opened:
            return False
        self.running = True
        self.thread = threading.Thread(target=self._update, daemon=True)
        self.thread.start()
        return True

    def _update(self):
        while self.running:
            ret, img = self.cap.read()
            if ret and img is not None:
                with self.lock:
                    self.frame = img
            else:
                time.sleep(0.005)

    def read(self):
        with self.lock:
            return None if self.frame is None else self.frame.copy()

    def stop(self):
        self.running = False
        if self.thread is not None:
            self.thread.join(timeout=1.0)
        if self.cap is not None and self.cap.isOpened():
            self.cap.release()


def lens_f(lens, hfov, w):
    """Tieu cu (pixel) cua ong kinh. equi = mat ca (r=f*theta), rect = pinhole (r=f*tan(theta))."""
    if lens == "rect":
        return (w / 2.0) / math.tan(math.radians(hfov / 2.0))
    return (w / 2.0) / math.radians(hfov / 2.0)


def pix_to_ray(px, py, f, lens, cx, cy):
    x = (px - cx) / f
    y = (py - cy) / f
    if lens == "rect":
        n = np.sqrt(x * x + y * y + 1.0)
        return x / n, y / n, 1.0 / n
    rho = np.hypot(x, y)
    rs = np.maximum(rho, 1e-9)
    s = np.sin(rho) / rs
    return x * s, y * s, np.cos(rho)


def ray_to_pix(x, y, z, f, lens, cx, cy):
    if lens == "rect":
        valid = z > 1e-3
        zz = np.where(valid, z, 1.0)
        return f * x / zz + cx, f * y / zz + cy, valid
    rho = np.hypot(x, y)
    alpha = np.arctan2(rho, z)
    scale = np.where(rho > 1e-9, f * alpha / np.maximum(rho, 1e-9), f)
    return x * scale + cx, y * scale + cy, np.ones(np.shape(x), dtype=bool)


class PanoStitcher:
    """
    Ghep 2 camera theo hinh hoc cau + bu thi sai (baseline & focus_dist)
    + can bang mau/do sang (gain compensation) + duong noi dong (dynamic seam).
    """

    def __init__(
        self,
        in_w=640,
        in_h=480,
        hfov=120.0,
        cam_angle=55.0,
        lens="equi",
        blend=64,
        seam_offset=0,
        dy=0,
        swap=False,
        crop=True,
        baseline=0.065,
        focus_dist=0.80,
        dynamic_seam=True,
        gain_comp=True,
    ):
        self.in_w = in_w
        self.in_h = in_h
        self.crop = bool(crop)
        self.hfov = float(hfov)
        self.cam_angle = float(cam_angle)
        self.lens = lens
        self.blend = int(blend)
        self.seam_offset = int(seam_offset)
        self.dy = int(dy)
        self.swap = bool(swap)
        self.baseline = float(baseline)
        self.focus_dist = float(focus_dist)
        self.dynamic_seam = bool(dynamic_seam)
        self.gain_comp = bool(gain_comp)
        self.gain_L = np.ones(3, dtype=np.float32)
        self.gain_R = np.ones(3, dtype=np.float32)
        self.last_seam_mae = 0.0
        self.last_luma_diff = 0.0
        self.rebuild()

    def rebuild(self):
        w, h = self.in_w, self.in_h
        self.f_out = w / math.radians(max(self.hfov, 10.0))
        total = math.radians(min(self.cam_angle + self.hfov, 350.0))
        self.W = int(round(self.f_out * total))
        self.H = h

        xs = np.arange(self.W, dtype=np.float32)
        theta = (xs - self.W / 2.0 + 0.5) / self.f_out

        seam = int(np.clip(self.W // 2 + self.seam_offset, 10, self.W - 10))
        b = self.blend // 2
        self.lo = max(0, seam - b)
        self.hi = min(self.W, seam + b)

        yaw = math.radians(self.cam_angle / 2.0)
        half_b = self.baseline / 2.0
        self.mapL = self._make_map(theta[: self.hi], -yaw, 0, -half_b)
        self.mapR = self._make_map(theta[self.lo :], +yaw, self.dy, +half_b)

        n = self.hi - self.lo
        if n > 0:
            # Cosine feathering muot hon tuyen tinh, giam han vet noi
            t = np.linspace(0.0, math.pi, n, dtype=np.float32)
            self.alpha = (0.5 * (1.0 + np.cos(t))).reshape(1, n, 1)
        else:
            self.alpha = None
        self._compute_crop()

        # Cat san bang map theo khung crop de cv2.remap khong tinh toan phan vien bi bo
        self.precropped = False
        if self.crop and self.x0 < self.lo and self.hi < self.x1:
            self.mapL = (
                np.ascontiguousarray(self.mapL[0][self.y0 : self.y1, self.x0 :]),
                np.ascontiguousarray(self.mapL[1][self.y0 : self.y1, self.x0 :]),
            )
            self.mapR = (
                np.ascontiguousarray(self.mapR[0][self.y0 : self.y1, : self.x1 - self.lo]),
                np.ascontiguousarray(self.mapR[1][self.y0 : self.y1, : self.x1 - self.lo]),
            )
            self.lo -= self.x0
            self.hi -= self.x0
            self.W = self.out_w
            self.H = self.out_h
            self.precropped = True

    def _compute_crop(self):
        """Tim hinh chu nhat lon nhat khong chua pixel den (vung ngoai anh)."""
        self.x0, self.x1, self.y0, self.y1 = 0, self.W, 0, self.H
        self.out_w, self.out_h = self.W, self.H
        if not self.crop:
            return
        white = np.full((self.in_h, self.in_w), 255, dtype=np.uint8)
        L = cv2.remap(white, self.mapL[0], self.mapL[1], cv2.INTER_LINEAR)
        R = cv2.remap(white, self.mapR[0], self.mapR[1], cv2.INTER_LINEAR)
        valid = np.empty((self.H, self.W), dtype=np.uint8)
        valid[:, : self.lo] = L[:, : self.lo]
        valid[:, self.hi :] = R[:, self.hi - self.lo :]
        if self.hi > self.lo:
            valid[:, self.lo : self.hi] = np.minimum(L[:, self.lo : self.hi], R[:, : self.hi - self.lo])
        valid = (valid > 250).astype(np.uint8)
        valid = cv2.erode(valid, np.ones((3, 3), np.uint8))
        rows_ok = valid.astype(bool)
        if not rows_ok.any():
            return
        idx = np.arange(self.H)[:, None]
        top = np.where(rows_ok, idx, self.H).min(axis=0)
        bot = np.where(rows_ok, idx, -1).max(axis=0)
        best = (0, 0, self.W, 0, self.H)
        for m in range(0, self.H // 2, 2):
            ok = (top <= m) & (bot >= self.H - 1 - m)
            run_start, run_len, best_start, best_len = 0, 0, 0, 0
            for x in range(self.W):
                if ok[x]:
                    if run_len == 0:
                        run_start = x
                    run_len += 1
                    if run_len > best_len:
                        best_len, best_start = run_len, run_start
                else:
                    run_len = 0
            area = best_len * (self.H - 2 * m)
            if area > best[0]:
                best = (area, best_start, best_start + best_len, m, self.H - m)
        _, self.x0, self.x1, self.y0, self.y1 = best
        self.out_w, self.out_h = max(1, self.x1 - self.x0), max(1, self.y1 - self.y0)

    def _make_map(self, theta, yaw, dy_shift, cam_x_offset):
        w, h = self.in_w, self.in_h
        cx, cy = w / 2.0 - 0.5, h / 2.0 - 0.5
        n = theta.shape[0]
        phi = ((np.arange(h, dtype=np.float32) - h / 2.0 + 0.5) / self.f_out)[:, None]
        th = theta[None, :]
        dx = np.cos(phi) * np.sin(th)
        dyy = np.broadcast_to(np.sin(phi), (h, n))
        dz = np.cos(phi) * np.cos(th)

        # Bu tru thi sai (Parallax compensation) tai khoang cach hoi tu focus_dist
        D = max(0.15, self.focus_dist)
        px = D * dx - cam_x_offset
        py = D * dyy
        pz = D * dz

        xc = px * math.cos(yaw) - pz * math.sin(yaw)
        zc = px * math.sin(yaw) + pz * math.cos(yaw)
        f = lens_f(self.lens, self.hfov, w)
        u, v, valid = ray_to_pix(xc, py, zc, f, self.lens, cx, cy)
        u = np.array(u, dtype=np.float32)
        v = np.array(v, dtype=np.float32) + dy_shift
        u[~valid] = -1.0
        return u, v

    def _apply_gain(self, L_band, R_band, L_full, R_full):
        """Can bang do sang & mau sac 2 camera trong vung chong lan (muot theo thoi gian)."""
        mask = (L_band.sum(axis=2) > 15) & (R_band.sum(axis=2) > 15)
        if np.any(mask):
            mL = L_band[mask].mean(axis=0) + 1.0
            mR = R_band[mask].mean(axis=0) + 1.0
            mid = 0.5 * (mL + mR)
            target_L = np.clip(mid / mL, 0.72, 1.38)
            target_R = np.clip(mid / mR, 0.72, 1.38)
            self.gain_L = 0.85 * self.gain_L + 0.15 * target_L
            self.gain_R = 0.85 * self.gain_R + 0.15 * target_R

        L_lut = np.clip(np.arange(256, dtype=np.float32)[:, None] * self.gain_L[None, :], 0, 255).astype(np.uint8).reshape(1, 256, 3)
        R_lut = np.clip(np.arange(256, dtype=np.float32)[:, None] * self.gain_R[None, :], 0, 255).astype(np.uint8).reshape(1, 256, 3)
        return cv2.LUT(L_full, L_lut), cv2.LUT(R_full, R_lut)

    def _dynamic_blend_band(self, L_band, R_band):
        """Tim duong noi it sai khac nhat (tranh cat doi vat the) + blend muot quanh duong noi."""
        h, bw = L_band.shape[:2]
        if bw < 8:
            return (L_band.astype(np.float32) * self.alpha + R_band.astype(np.float32) * (1.0 - self.alpha)).astype(np.uint8)

        # Giam chieu doc 8 lan de chay DP cuc nhanh (< 0.5 ms tren Jetson Nano)
        small_h = max(8, h // 8)
        L_s = cv2.resize(L_band, (bw, small_h), interpolation=cv2.INTER_AREA).astype(np.float32)
        R_s = cv2.resize(R_band, (bw, small_h), interpolation=cv2.INTER_AREA).astype(np.float32)
        cost = np.abs(L_s - R_s).mean(axis=2)

        # Phat nhe vung den (ngoai bien anh) de seam khong chay ra bien
        invalid = (L_s.sum(axis=2) < 10) | (R_s.sum(axis=2) < 10)
        cost[invalid] += 500.0

        # Quy hoach dong tim duong chi phi nho nhat tu tren xuong duoi
        dp = cost.copy()
        back = np.zeros((small_h, bw), dtype=np.int16)
        cols = np.arange(bw)
        for y in range(1, small_h):
            prev = dp[y - 1]
            c_left = np.empty_like(prev)
            c_left[0] = 1e9
            c_left[1:] = prev[:-1] + 2.0
            c_right = np.empty_like(prev)
            c_right[-1] = 1e9
            c_right[:-1] = prev[1:] + 2.0

            stacked = np.stack((c_left, prev, c_right), axis=0)
            best_idx = np.argmin(stacked, axis=0)
            dp[y] += stacked[best_idx, cols]
            back[y] = cols + (best_idx - 1)

        seam_s = np.empty(small_h, dtype=np.float32)
        curr = int(np.argmin(dp[-1]))
        seam_s[-1] = curr
        for y in range(small_h - 1, 0, -1):
            curr = int(np.clip(back[y, curr], 0, bw - 1))
            seam_s[y - 1] = curr

        # Noi suy ve chieu cao goc va tao mat na muot xung quanh duong seam cong
        seam_y = np.interp(np.arange(h, dtype=np.float32), np.linspace(0, h - 1, small_h), seam_s)[:, None]
        x_grid = np.arange(bw, dtype=np.float32)[None, :]
        feather_half = max(6.0, bw * 0.25)
        dist = (x_grid - seam_y) / feather_half
        mask_L = np.clip(0.5 * (1.0 - dist), 0.0, 1.0)
        mask_L = (0.5 * (1.0 - np.cos(math.pi * mask_L)))[:, :, None]

        # Neu pixel chi co o 1 camera (o mep ngoai), uu tien camera hop le
        valid_L = (L_band.sum(axis=2) > 10)[:, :, None]
        valid_R = (R_band.sum(axis=2) > 10)[:, :, None]
        mask_L = np.where(~valid_L & valid_R, 0.0, mask_L)
        mask_L = np.where(valid_L & ~valid_R, 1.0, mask_L)

        blended = L_band.astype(np.float32) * mask_L + R_band.astype(np.float32) * (1.0 - mask_L)
        return np.clip(blended, 0, 255).astype(np.uint8)

    def stitch(self, img0, img1):
        left_img, right_img = (img1, img0) if self.swap else (img0, img1)
        L = cv2.remap(left_img, self.mapL[0], self.mapL[1], cv2.INTER_LINEAR)
        R = cv2.remap(right_img, self.mapR[0], self.mapR[1], cv2.INTER_LINEAR)

        if self.gain_comp:
            if self.hi > self.lo:
                L_b = L[:, self.lo : self.hi]
                R_b = R[:, : self.hi - self.lo]
            else:
                # Neu blend=0, lay dai 20px sat duong noi de can bang sang mau
                pad = min(20, self.lo, self.W - self.hi)
                L_b = L[:, max(0, self.lo - pad) : self.lo]
                R_b = R[:, :pad]
            L, R = self._apply_gain(L_b, R_b, L, R)

        out = np.empty((self.H, self.W, 3), dtype=np.uint8)
        out[:, : self.lo] = L[:, : self.lo]
        out[:, self.hi :] = R[:, self.hi - self.lo :]
        if self.hi > self.lo:
            L_band = L[:, self.lo : self.hi]
            R_band = R[:, : self.hi - self.lo]
            # Do nhanh chat luong khop vung noi (khong tinh trong che do nhanh neu band rong)
            valid_m = (L_band[::4, ::2].sum(axis=2) > 15) & (R_band[::4, ::2].sum(axis=2) > 15)
            if np.any(valid_m):
                d_sub = np.abs(L_band[::4, ::2][valid_m].astype(np.float32) - R_band[::4, ::2][valid_m].astype(np.float32))
                self.last_seam_mae = float(d_sub.mean())
                self.last_luma_diff = float(abs(L_band[::4, ::2][valid_m].mean() - R_band[::4, ::2][valid_m].mean()))
            if self.dynamic_seam:
                out[:, self.lo : self.hi] = self._dynamic_blend_band(L_band, R_band)
            else:
                band = L_band.astype(np.float32) * self.alpha + R_band.astype(np.float32) * (1.0 - self.alpha)
                out[:, self.lo : self.hi] = band.astype(np.uint8)

        if self.crop and not self.precropped:
            out = out[self.y0 : self.y1, self.x0 : self.x1]
        return np.ascontiguousarray(out)

    def auto_calibrate(self, img0, img1):
        """Tu dong uoc luong loai ong kinh + HFOV + goc giua 2 cam + lech doc."""
        left_img, right_img = (img1, img0) if self.swap else (img0, img1)
        gl = cv2.cvtColor(left_img, cv2.COLOR_BGR2GRAY)
        gr = cv2.cvtColor(right_img, cv2.COLOR_BGR2GRAY)

        orb = cv2.ORB_create(nfeatures=2500)
        kl, dl = orb.detectAndCompute(gl, None)
        kr, dr = orb.detectAndCompute(gr, None)
        if dl is None or dr is None or len(kl) < 30 or len(kr) < 30:
            return False, "Qua it chi tiet anh, hay huong cam vao canh nhieu vat the."

        bf = cv2.BFMatcher(cv2.NORM_HAMMING)
        pairs = bf.knnMatch(dr, dl, k=2)
        good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < 0.8 * p[1].distance]
        if len(good) < 15:
            return False, f"So diem khop qua it ({len(good)}). Vung chong anh nho hoac canh it chi tiet."

        pr = np.float32([kr[m.queryIdx].pt for m in good])
        pl = np.float32([kl[m.trainIdx].pt for m in good])

        w, h = self.in_w, self.in_h
        cx, cy = w / 2.0 - 0.5, h / 2.0 - 0.5

        def cost(lens, hfov, ang):
            f = lens_f(lens, hfov, w)
            x, y, z = pix_to_ray(pr[:, 0], pr[:, 1], f, lens, cx, cy)
            a = math.radians(ang)
            xl = x * math.cos(a) + z * math.sin(a)
            zl = -x * math.sin(a) + z * math.cos(a)
            u, v, valid = ray_to_pix(xl, y, zl, f, lens, cx, cy)
            if valid.sum() < 0.6 * len(pr):
                return 1e9, 0.0
            e = np.hypot(u - pl[:, 0], v - pl[:, 1])[valid]
            ev = (v - pl[:, 1])[valid]
            return float(np.percentile(e, 40)), float(np.median(ev))

        ranges = {"equi": np.arange(60, 201, 4.0), "rect": np.arange(40, 141, 4.0)}
        best = (1e9, self.lens, self.hfov, self.cam_angle)
        for lens, hfs in ranges.items():
            for hf in hfs:
                for an in np.arange(0, 121, 3.0):
                    c, _ = cost(lens, hf, an)
                    if c < best[0]:
                        best = (c, lens, hf, an)
        _, lens, hf0, an0 = best
        for hf in np.arange(hf0 - 4, hf0 + 4.01, 0.5):
            for an in np.arange(an0 - 4, an0 + 4.01, 0.5):
                c, _ = cost(lens, hf, an)
                if c < best[0]:
                    best = (c, lens, hf, an)

        err, lens, hf, an = best
        if err > 1e8:
            return False, "Khong tim duoc tham so hop le."
        _, ev = cost(lens, hf, an)
        self.lens, self.hfov, self.cam_angle = lens, float(hf), float(an)
        self.dy = int(round(ev))
        self.rebuild()
        msg = (
            f"lens={lens} HFOV={hf:.1f} goc={an:.1f} dy={self.dy} | "
            f"sai so {err:.1f}px ({len(good)} diem khop)"
        )
        if err > 8.0:
            msg += " -> SAI SO LON: canh qua gan / it chi tiet. Chup lai canh xa hon."
        return True, msg

    def save_config(self, path=CONFIG_FILE):
        data = {
            "lens": self.lens,
            "hfov": self.hfov,
            "cam_angle": self.cam_angle,
            "blend": self.blend,
            "seam_offset": self.seam_offset,
            "dy": self.dy,
            "swap": self.swap,
            "baseline": self.baseline,
            "focus_dist": self.focus_dist,
            "dynamic_seam": self.dynamic_seam,
            "gain_comp": self.gain_comp,
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2)

    def load_config(self, path=CONFIG_FILE):
        if not os.path.exists(path):
            return False
        try:
            with open(path, "r") as f:
                data = json.load(f)
            self.lens = data.get("lens", self.lens)
            self.hfov = float(data.get("hfov", self.hfov))
            self.cam_angle = float(data.get("cam_angle", self.cam_angle))
            self.blend = int(data.get("blend", self.blend))
            self.seam_offset = int(data.get("seam_offset", self.seam_offset))
            self.dy = int(data.get("dy", self.dy))
            self.swap = bool(data.get("swap", self.swap))
            self.baseline = float(data.get("baseline", self.baseline))
            self.focus_dist = float(data.get("focus_dist", self.focus_dist))
            self.dynamic_seam = bool(data.get("dynamic_seam", self.dynamic_seam))
            self.gain_comp = bool(data.get("gain_comp", self.gain_comp))
            self.rebuild()
            return True
        except Exception:
            return False


def parse_args():
    p = argparse.ArgumentParser(description="Ghep 2 Camera (panorama + bu thi sai + xu ly seam) + AI")
    p.add_argument("--hfov", type=float, default=120.0, help="Goc nhin ngang moi camera (do)")
    p.add_argument("--lens", choices=["equi", "rect"], default="equi", help="equi = mat ca/goc rong, rect = thuong")
    p.add_argument("--cam-angle", type=float, default=55.0, help="Goc giua 2 truc camera (do)")
    p.add_argument("--blend", type=int, default=64, help="Do rong vung xu ly duong noi (px), mac dinh 64")
    p.add_argument("--baseline", type=float, default=0.065, help="Khoang cach giua 2 tam ong kinh (met, vd 0.065 = 6.5cm)")
    p.add_argument("--focus-dist", type=float, default=0.80, help="Khoang cach hoi tu bu thi sai (met, vd 0.25 .. 3.0)")
    p.add_argument("--out-width", type=int, default=0, help="Chieu rong khung hinh ra (0 = giu nguyen panorama)")
    p.add_argument("--out-height", type=int, default=0, help="Chieu cao khung hinh ra (0 = giu ti le theo out-width)")
    p.add_argument("--flip", type=int, default=0, help="Xoay anh camera (0=binh thuong, 2=xoay 180)")
    p.add_argument("--no-crop", action="store_true", help="Khong cat vien cong, giu nguyen panorama day du")
    p.add_argument("--swap", action="store_true", help="Dao vi tri Trai/Phai giua CAM0 va CAM1")
    p.add_argument("--network", type=str, default="ssd-mobilenet-v2", help="Model AI")
    p.add_argument("--threshold", type=float, default=0.45, help="Nguong tin cay (0.0 - 1.0)")
    p.add_argument("--frame-skip", type=int, default=1, help="Chay AI moi N khung hinh (1=moi frame, 2=cach frame)")
    p.add_argument("--no-ai", action="store_true", help="Tat AI de do FPS thuan ghep 2 camera")
    p.add_argument("--headless", action="store_true", help="Khong hien thi cua so de do FPS toi da")
    return p.parse_args()


def main():
    args = parse_args()

    cam0 = CameraStream(sensor_id=0, width=640, height=480, flip_method=args.flip)
    cam1 = CameraStream(sensor_id=1, width=640, height=480, flip_method=args.flip)

    if not cam0.start():
        print("[LOI] Khong mo duoc CAM0 (sensor-id=0).")
        sys.exit(1)
    if not cam1.start():
        print("[LOI] Khong mo duoc CAM1 (sensor-id=1).")
        cam0.stop()
        sys.exit(1)
    time.sleep(1.0)

    stitcher = PanoStitcher(
        in_w=640,
        in_h=480,
        hfov=args.hfov,
        cam_angle=args.cam_angle,
        lens=args.lens,
        blend=args.blend,
        swap=args.swap,
        crop=not args.no_crop,
        baseline=args.baseline,
        focus_dist=args.focus_dist,
    )
    if stitcher.load_config():
        print(f"[INFO] Da tai cau hinh tu {CONFIG_FILE}")

    print("=" * 68)
    print("  GHEP 2 CAMERA (BU THI SAI & DUONG NOI) + NHAN DIEN AI")
    print(f"  Panorama: {stitcher.out_w}x{stitcher.out_h} | HFOV={stitcher.hfov} | GOC={stitcher.cam_angle}")
    print(f"  Baseline: {stitcher.baseline*100:.1f}cm | Focus Dist: {stitcher.focus_dist:.2f}m | Blend: {stitcher.blend}px")
    print("=" * 68)

    net = None
    if not args.no_ai and USE_JETSON_INFERENCE:
        print(f"[AI] Dang nap model TensorRT: {args.network}...")
        net = jetson.inference.detectNet(args.network, threshold=args.threshold)
        print("[AI] San sang nhan dien!")
    elif args.no_ai:
        print("[INFO] Che do --no-ai: Chi do FPS va chat luong ghep 2 camera.")
    else:
        print("[CANH BAO] Chua co jetson.inference, chi hien thi hinh ghep.")

    print("\nPhim chinh:")
    print("  '-' / '=' : Giam / Tang cu ly hoi tu focus_dist (0.2m <-> 5.0m) de het bi cat vat gan!")
    print("  '9' / '0' : Giam / Tang khoang cach 2 ong kinh baseline (0.5cm)")
    print("  '[' / ']' : Giam / Tang goc giua 2 cam (0.5 do)")
    print("  ',' / '.' : Giam / Tang HFOV moi cam (2 do)")
    print("  'k'       : Doi loai ong kinh equi (mat ca) <-> rect (thuong)")
    print("  'n' / 'm' : Dich duong noi sang Trai / Phai (5 px)")
    print("  'b'       : Doi do rong vung noi (0/16/32/64/96 px)")
    print("  'v'       : Bat/tat duong noi dong tranh cat vat (Dynamic Seam)")
    print("  'g'       : Bat/tat can bang do sang & mau sac 2 cam (Gain Comp)")
    print("  'w' / 's' : Chinh lech cao thap CAM phai")
    print("  'x'       : Dao Trai <-> Phai | 'p' : Chup anh kiem tra chat luong")
    print("  'c'       : TU DONG uoc luong FOV + goc + lech doc (huong cam vao canh XA >= 3m)")
    print("  'l'       : Luu cau hinh | 'q' : Thoat\n")

    prev_time = time.time()
    frame_idx = 0
    fps_hist = []
    stitch_ms_hist = []
    ai_ms_hist = []
    disp_ms_hist = []
    last_boxes = []
    sharpness = 0.0

    try:
        while True:
            img0 = cam0.read()
            img1 = cam1.read()
            if img0 is None or img1 is None:
                time.sleep(0.01)
                continue

            t0 = time.perf_counter()
            frame = stitcher.stitch(img0, img1)
            if args.out_width > 0:
                H0, W0 = frame.shape[:2]
                target_h = args.out_height if args.out_height > 0 else int(H0 * (args.out_width / float(W0)))
                frame = cv2.resize(frame, (args.out_width, target_h), interpolation=cv2.INTER_LINEAR)
            t_stitch_ms = (time.perf_counter() - t0) * 1000.0

            frame_idx += 1
            t1 = time.perf_counter()
            if net is not None:
                if frame_idx % max(1, args.frame_skip) == 0 or not last_boxes:
                    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    cuda_img = jetson.utils.cudaFromNumpy(rgb_frame)
                    detections = net.Detect(cuda_img, overlay="none")
                    last_boxes = [
                        (int(d.Left), int(d.Top), int(d.Right), int(d.Bottom), net.GetClassDesc(d.ClassID), d.Confidence)
                        for d in detections
                    ]
            t_ai_ms = (time.perf_counter() - t1) * 1000.0

            t2 = time.perf_counter()
            obj_count = len(last_boxes)
            if not args.headless:
                for (x1, y1, x2, y2, label, conf) in last_boxes:
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(
                        frame,
                        f"{label} {conf:.2f}",
                        (x1, max(y1 - 8, 15)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 255, 0),
                        2,
                    )

            now = time.time()
            dt = now - prev_time
            prev_time = now
            fps_inst = 1.0 / dt if dt > 0 else 0.0
            fps_hist.append(fps_inst)
            stitch_ms_hist.append(t_stitch_ms)
            ai_ms_hist.append(t_ai_ms)
            if len(fps_hist) > 30:
                fps_hist.pop(0)
                stitch_ms_hist.pop(0)
                ai_ms_hist.pop(0)
            avg_fps = sum(fps_hist) / len(fps_hist)

            if frame_idx % 15 == 0:
                gray_small = cv2.cvtColor(frame[::2, ::2], cv2.COLOR_BGR2GRAY)
                sharpness = float(cv2.Laplacian(gray_small, cv2.CV_64F).var())

            if not args.headless:
                H, W = frame.shape[:2]
                cv2.rectangle(frame, (0, H - 34), (W, H), (0, 0, 0), -1)
                cv2.putText(
                    frame,
                    f"{W}x{H} ang:{stitcher.cam_angle:.1f} D:{stitcher.focus_dist:.2f}m "
                    f"MAE:{stitcher.last_seam_mae:.1f} OBJ:{obj_count}",
                    (8, H - 11),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.48,
                    (0, 255, 0),
                    1,
                )
                cv2.putText(
                    frame,
                    f"FPS:{avg_fps:.1f}",
                    (W - 95, H - 11),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    1,
                )
                cv2.imshow("DUAL CAM PANORAMA + AI", frame)
                key = cv2.waitKey(1) & 0xFF
            else:
                key = 255

            t_disp_ms = (time.perf_counter() - t2) * 1000.0
            disp_ms_hist.append(t_disp_ms)
            if len(disp_ms_hist) > 30:
                disp_ms_hist.pop(0)

            if frame_idx % 30 == 0:
                avg_st = sum(stitch_ms_hist) / len(stitch_ms_hist)
                avg_ai = sum(ai_ms_hist) / len(ai_ms_hist)
                avg_dp = sum(disp_ms_hist) / len(disp_ms_hist)
                net_fps = net.GetNetworkFPS() if net is not None else 0.0
                print(
                    f"[BENCH] FPS:{avg_fps:4.1f} (Net:{net_fps:4.1f}) | "
                    f"Stitch:{avg_st:4.1f}ms AI:{avg_ai:4.1f}ms Disp:{avg_dp:4.1f}ms | "
                    f"SeamMAE:{stitcher.last_seam_mae:4.1f} LumaDiff:{stitcher.last_luma_diff:4.1f} Sharp:{sharpness:5.0f}"
                )

            if args.headless:
                continue

            changed = True
            if key == ord("q"):
                break
            elif key == ord("p"):
                os.makedirs("captures", exist_ok=True)
                cv2.imwrite("captures/cam0_raw.jpg", img0)
                cv2.imwrite("captures/cam1_raw.jpg", img1)
                cv2.imwrite("captures/stitched_result.jpg", frame)
                print(
                    f"[SNAPSHOT] Da luu vao captures/ | SeamMAE={stitcher.last_seam_mae:.1f} "
                    f"LumaDiff={stitcher.last_luma_diff:.1f} Sharpness={sharpness:.0f}"
                )
                changed = False
            elif key == ord("-"):
                stitcher.focus_dist = max(0.18, round(stitcher.focus_dist - 0.05, 2))
            elif key == ord("="):
                stitcher.focus_dist = min(5.00, round(stitcher.focus_dist + 0.05, 2))
            elif key == ord("9"):
                stitcher.baseline = max(0.0, round(stitcher.baseline - 0.005, 3))
            elif key == ord("0"):
                stitcher.baseline = min(0.25, round(stitcher.baseline + 0.005, 3))
            elif key == ord("["):
                stitcher.cam_angle -= 0.5
            elif key == ord("]"):
                stitcher.cam_angle += 0.5
            elif key == ord(","):
                stitcher.hfov -= 2.0
            elif key == ord("."):
                stitcher.hfov += 2.0
            elif key == ord("k"):
                stitcher.lens = "rect" if stitcher.lens == "equi" else "equi"
            elif key == ord("n"):
                stitcher.seam_offset -= 5
            elif key == ord("m"):
                stitcher.seam_offset += 5
            elif key == ord("b"):
                i = BLEND_STEPS.index(stitcher.blend) if stitcher.blend in BLEND_STEPS else -1
                stitcher.blend = BLEND_STEPS[(i + 1) % len(BLEND_STEPS)]
            elif key == ord("v"):
                stitcher.dynamic_seam = not stitcher.dynamic_seam
                changed = False
                print(f"[CHINH] Dynamic Seam = {stitcher.dynamic_seam}")
            elif key == ord("g"):
                stitcher.gain_comp = not stitcher.gain_comp
                changed = False
                print(f"[CHINH] Gain Comp = {stitcher.gain_comp}")
            elif key == ord("w"):
                stitcher.dy -= 1
            elif key == ord("s"):
                stitcher.dy += 1
            elif key == ord("x"):
                stitcher.swap = not stitcher.swap
            elif key == ord("c"):
                ok, msg = stitcher.auto_calibrate(img0, img1)
                print(f"[AUTO] {msg}")
                changed = False
            elif key == ord("l"):
                stitcher.save_config()
                print(f"[LUU] Da luu cau hinh vao {CONFIG_FILE}")
                changed = False
            else:
                changed = False

            if changed:
                stitcher.rebuild()
                print(
                    f"[CHINH] {stitcher.lens} ang={stitcher.cam_angle:.1f} fov={stitcher.hfov:.0f} "
                    f"D={stitcher.focus_dist:.2f}m B={stitcher.baseline*100:.1f}cm "
                    f"bl={stitcher.blend} dy={stitcher.dy} -> {stitcher.out_w}x{stitcher.out_h}"
                )

    except KeyboardInterrupt:
        print("\n[STOP] Da dung chuong trinh.")

    finally:
        cam0.stop()
        cam1.stop()
        cv2.destroyAllWindows()
        print("[DONE] Da tat ca 2 camera an toan.")


if __name__ == "__main__":
    main()
