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
BLEND_STEPS = [0, 16, 32, 48, 64, 96]
SHARPEN_KERNEL = np.array(
    [[0.0, -0.2, 0.0], [-0.2, 1.8, -0.2], [0.0, -0.2, 0.0]], dtype=np.float32
)


def gstreamer_pipeline(
    sensor_id=0,
    capture_width=1640,
    capture_height=1232,
    display_width=640,
    display_height=480,
    framerate=30,
    flip_method=0,
    ee_mode=2,
    ee_strength=0.6,
    tnr_mode=1,
):
    # Tang cuong do net (ee-mode=2) ngay tai ISP phan cung Jetson (0% tai CPU)
    # va dung che do 1640x1232 (4:3, full FOV) de tranh mo do phong dai/cat xen.
    return (
        f"nvarguscamerasrc sensor-id={sensor_id} "
        f"ee-mode={ee_mode} ee-strength={ee_strength:.2f} tnr-mode={tnr_mode} ! "
        f"video/x-raw(memory:NVMM), width=(int){capture_width}, height=(int){capture_height}, "
        f"format=(string)NV12, framerate=(fraction){framerate}/1 ! "
        f"nvvidconv flip-method={flip_method} ! "
        f"video/x-raw, width=(int){display_width}, height=(int){display_height}, format=(string)BGRx ! "
        "videoconvert ! "
        "video/x-raw, format=(string)BGR ! appsink drop=1 max-buffers=1"
    )


class CameraStream:
    """Doc song song tung camera CSI bang thread rieng, khong copy thua."""

    def __init__(self, sensor_id, width=640, height=480, framerate=30, flip_method=0,
                 ee_mode=2, ee_strength=0.6):
        self.sensor_id = sensor_id
        self.pipeline = gstreamer_pipeline(
            sensor_id=sensor_id,
            display_width=width,
            display_height=height,
            framerate=framerate,
            flip_method=flip_method,
            ee_mode=ee_mode,
            ee_strength=ee_strength,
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
                time.sleep(0.003)

    def read(self):
        with self.lock:
            return self.frame

    def stop(self):
        self.running = False
        if self.thread is not None:
            self.thread.join(timeout=1.0)
        if self.cap is not None and self.cap.isOpened():
            self.cap.release()


def lens_f(lens, hfov, w):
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


class EnhancedPanoStitcher:
    """
    Bo ghep 2 camera nang cap:
      1. Bu thi sai theo cu ly hoi tu (baseline + focus_dist) de giam cat hinh o tam ~50cm.
      2. Can bang mau sac & do sang 2 camera bang bang tra LUT (nhanh, khong cap phat RAM).
      3. Duong noi dong (Dynamic Seam) + Cosine feathering de tranh cat ngang vat the.
      4. Cat san bang map (precropped) va cap phat san buffer de giu FPS cao.
    """

    def __init__(self, in_w=640, in_h=480, hfov=120.0, cam_angle=55.0, lens="equi",
                 blend=48, seam_offset=0, dy=0, swap=False, crop=True,
                 baseline=0.065, focus_dist=0.50, dynamic_seam=True, color_balance=True):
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
        self.color_balance = bool(color_balance)

        self.gain_L = np.ones(3, dtype=np.float32)
        self.gain_R = np.ones(3, dtype=np.float32)
        self.lut_L = self._build_lut(self.gain_L)
        self.lut_R = self._build_lut(self.gain_R)
        self._frame_counter = 0
        self.rebuild()

    @staticmethod
    def _build_lut(gains):
        ramp = np.arange(256, dtype=np.float32)[:, None]
        return np.clip(ramp * gains[None, :], 0, 255).astype(np.uint8).reshape(1, 256, 3)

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
            t = np.linspace(0.0, math.pi, n, dtype=np.float32)
            self.alpha = (0.5 * (1.0 + np.cos(t))).reshape(1, n, 1)
        else:
            self.alpha = None
        self._compute_crop()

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

        self.buf_L = np.empty((self.H, self.mapL[0].shape[1], 3), dtype=np.uint8)
        self.buf_R = np.empty((self.H, self.mapR[0].shape[1], 3), dtype=np.uint8)
        self.out_buf = np.empty((self.H, self.W, 3), dtype=np.uint8)

    def _compute_crop(self):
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

        # Bu thi sai giua 2 tam ong kinh tai khoang cach focus_dist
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

    def _apply_color_balance(self):
        """Can bang mau B,G,R & do sang giua 2 cam qua bang tra LUT (cap nhat moi 5 frame)."""
        self._frame_counter += 1
        if self._frame_counter % 5 == 1:
            if self.hi > self.lo:
                L_b = self.buf_L[::4, self.lo : self.hi : 2]
                R_b = self.buf_R[::4, : self.hi - self.lo : 2]
            else:
                pad = min(24, self.lo, self.buf_R.shape[1])
                L_b = self.buf_L[::4, max(0, self.lo - pad) : self.lo : 2]
                R_b = self.buf_R[::4, :pad:2]

            mask = (L_b.sum(axis=2) > 15) & (R_b.sum(axis=2) > 15)
            if np.any(mask):
                mL = L_b[mask].mean(axis=0) + 1.0
                mR = R_b[mask].mean(axis=0) + 1.0
                mid = 0.5 * (mL + mR)
                tL = np.clip(mid / mL, 0.72, 1.38)
                tR = np.clip(mid / mR, 0.72, 1.38)
                self.gain_L = 0.65 * self.gain_L + 0.35 * tL
                self.gain_R = 0.65 * self.gain_R + 0.35 * tR
                self.lut_L = self._build_lut(self.gain_L)
                self.lut_R = self._build_lut(self.gain_R)

        cv2.LUT(self.buf_L, self.lut_L, dst=self.buf_L)
        cv2.LUT(self.buf_R, self.lut_R, dst=self.buf_R)

    def _dynamic_blend_band(self, L_band, R_band):
        """Tim duong noi it sai khac nhat de tranh cat qua vat the + tron Cosine."""
        h, bw = L_band.shape[:2]
        if bw < 8:
            band = L_band.astype(np.float32) * self.alpha + R_band.astype(np.float32) * (1.0 - self.alpha)
            return band.astype(np.uint8)

        small_h = max(8, h // 8)
        L_s = cv2.resize(L_band, (bw, small_h), interpolation=cv2.INTER_AREA).astype(np.float32)
        R_s = cv2.resize(R_band, (bw, small_h), interpolation=cv2.INTER_AREA).astype(np.float32)
        cost = np.abs(L_s - R_s).mean(axis=2)
        invalid = (L_s.sum(axis=2) < 10) | (R_s.sum(axis=2) < 10)
        cost[invalid] += 500.0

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

        seam_y = np.interp(np.arange(h, dtype=np.float32), np.linspace(0, h - 1, small_h), seam_s)[:, None]
        x_grid = np.arange(bw, dtype=np.float32)[None, :]
        feather_half = max(6.0, bw * 0.25)
        dist = (x_grid - seam_y) / feather_half
        mask_L = np.clip(0.5 * (1.0 - dist), 0.0, 1.0)
        mask_L = (0.5 * (1.0 - np.cos(math.pi * mask_L)))[:, :, None]

        valid_L = (L_band.sum(axis=2) > 10)[:, :, None]
        valid_R = (R_band.sum(axis=2) > 10)[:, :, None]
        mask_L = np.where(~valid_L & valid_R, 0.0, mask_L)
        mask_L = np.where(valid_L & ~valid_R, 1.0, mask_L)

        blended = L_band.astype(np.float32) * mask_L + R_band.astype(np.float32) * (1.0 - mask_L)
        return np.clip(blended, 0, 255).astype(np.uint8)

    def stitch(self, img0, img1):
        left_img, right_img = (img1, img0) if self.swap else (img0, img1)
        cv2.remap(left_img, self.mapL[0], self.mapL[1], cv2.INTER_LINEAR, dst=self.buf_L)
        cv2.remap(right_img, self.mapR[0], self.mapR[1], cv2.INTER_LINEAR, dst=self.buf_R)

        if self.color_balance:
            self._apply_color_balance()

        self.out_buf[:, : self.lo] = self.buf_L[:, : self.lo]
        self.out_buf[:, self.hi :] = self.buf_R[:, self.hi - self.lo :]
        if self.hi > self.lo:
            L_band = self.buf_L[:, self.lo : self.hi]
            R_band = self.buf_R[:, : self.hi - self.lo]
            if self.dynamic_seam:
                self.out_buf[:, self.lo : self.hi] = self._dynamic_blend_band(L_band, R_band)
            else:
                band = L_band.astype(np.float32) * self.alpha + R_band.astype(np.float32) * (1.0 - self.alpha)
                self.out_buf[:, self.lo : self.hi] = band.astype(np.uint8)

        if self.crop and not self.precropped:
            return np.ascontiguousarray(self.out_buf[self.y0 : self.y1, self.x0 : self.x1])
        return self.out_buf

    def auto_calibrate(self, img0, img1):
        left_img, right_img = (img1, img0) if self.swap else (img0, img1)
        gl = cv2.cvtColor(left_img, cv2.COLOR_BGR2GRAY)
        gr = cv2.cvtColor(right_img, cv2.COLOR_BGR2GRAY)

        orb = cv2.ORB_create(nfeatures=2000)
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
        msg = (f"lens={lens} HFOV={hf:.1f} goc={an:.1f} dy={self.dy} | "
               f"sai so {err:.1f}px ({len(good)} diem khop)")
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
            "color_balance": self.color_balance,
            "base_w": self.in_w,
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2)

    def load_config(self, path=CONFIG_FILE):
        if not os.path.exists(path):
            return False
        try:
            with open(path, "r") as f:
                data = json.load(f)
            base_w = float(data.get("base_w", 640))
            scale = self.in_w / base_w if base_w > 0 else 1.0
            self.lens = data.get("lens", self.lens)
            self.hfov = float(data.get("hfov", self.hfov))
            self.cam_angle = float(data.get("cam_angle", self.cam_angle))
            self.blend = int(round(data.get("blend", self.blend) * scale))
            self.seam_offset = int(round(data.get("seam_offset", self.seam_offset) * scale))
            self.dy = int(round(data.get("dy", self.dy) * scale))
            self.swap = bool(data.get("swap", self.swap))
            self.baseline = float(data.get("baseline", self.baseline))
            self.focus_dist = float(data.get("focus_dist", self.focus_dist))
            self.dynamic_seam = bool(data.get("dynamic_seam", self.dynamic_seam))
            self.color_balance = bool(data.get("color_balance", self.color_balance))
            self.rebuild()
            return True
        except Exception:
            return False


def parse_args():
    p = argparse.ArgumentParser(description="Ghep 2 Camera v2: Bu thi sai 50cm + Tang do net + Can bang mau + FPS cao")
    p.add_argument("--cam-w", type=int, default=640, help="Chieu rong moi cam (640 de net vat xa, 480 de tang FPS)")
    p.add_argument("--cam-h", type=int, default=480, help="Chieu cao moi cam (480 de net vat xa, 360 de tang FPS)")
    p.add_argument("--hfov", type=float, default=120.0, help="Goc nhin ngang moi camera (do)")
    p.add_argument("--lens", choices=["equi", "rect"], default="equi", help="equi = mat ca/goc rong, rect = thuong")
    p.add_argument("--cam-angle", type=float, default=55.0, help="Goc giua 2 truc camera (do)")
    p.add_argument("--blend", type=int, default=48, help="Do rong vung tron duong noi (px)")
    p.add_argument("--baseline", type=float, default=0.065, help="Khoang cach giua 2 tam ong kinh (met)")
    p.add_argument("--focus-dist", type=float, default=0.50, help="Cu ly hoi tu bu thi sai (met, mac dinh 0.50m)")
    p.add_argument("--ee-strength", type=float, default=0.6, help="Do net phan cung ISP (0.0 -> 1.0)")
    p.add_argument("--sharpen", action="store_true", help="Bat them loc lam net phan mem 3x3 cho vat o xa")
    p.add_argument("--out-width", type=int, default=0, help="Resize khung ra theo chieu rong. 0 = giu nguyen")
    p.add_argument("--flip", type=int, default=0, help="Xoay anh camera (0=binh thuong, 2=xoay 180)")
    p.add_argument("--no-crop", action="store_true", help="Khong cat vien cong")
    p.add_argument("--swap", action="store_true", help="Dao vi tri Trai/Phai giua CAM0 va CAM1")
    p.add_argument("--network", type=str, default="ssd-mobilenet-v1", help="Model AI (mac dinh ssd-mobilenet-v1)")
    p.add_argument("--threshold", type=float, default=0.45, help="Nguong tin cay (0.0 - 1.0)")
    p.add_argument("--frame-skip", type=int, default=2, help="Chay AI moi N khung hinh")
    p.add_argument("--headless", action="store_true", help="Tat hien thi cua so de dat FPS toi da")
    return p.parse_args()


def main():
    args = parse_args()

    cam0 = CameraStream(sensor_id=0, width=args.cam_w, height=args.cam_h,
                        flip_method=args.flip, ee_mode=2, ee_strength=args.ee_strength)
    cam1 = CameraStream(sensor_id=1, width=args.cam_w, height=args.cam_h,
                        flip_method=args.flip, ee_mode=2, ee_strength=args.ee_strength)

    if not cam0.start():
        print("[LOI] Khong mo duoc CAM0 (sensor-id=0).")
        sys.exit(1)
    if not cam1.start():
        print("[LOI] Khong mo duoc CAM1 (sensor-id=1).")
        cam0.stop()
        sys.exit(1)
    time.sleep(1.0)

    stitcher = EnhancedPanoStitcher(
        in_w=args.cam_w, in_h=args.cam_h,
        hfov=args.hfov, cam_angle=args.cam_angle, lens=args.lens,
        blend=args.blend, swap=args.swap, crop=not args.no_crop,
        baseline=args.baseline, focus_dist=args.focus_dist,
    )
    if stitcher.load_config():
        print(f"[INFO] Da tai va quy doi cau hinh tu {CONFIG_FILE}")

    print("=" * 72)
    print("  DUAL CAM V2: BU THI SAI + TANG DO NET + CAN BANG MAU + SSD-MOBILENET-V1")
    print(f"  Cam In: {args.cam_w}x{args.cam_h} -> Pano: {stitcher.out_w}x{stitcher.out_h} | D:{stitcher.focus_dist:.2f}m | B:{stitcher.baseline*100:.1f}cm")
    print("=" * 72)

    net = None
    if USE_JETSON_INFERENCE:
        print(f"[AI] Dang nap model TensorRT: {args.network}...")
        try:
            net = jetson.inference.detectNet(args.network, threshold=args.threshold)
        except Exception as e:
            print(f"[CANH BAO] Khong nap duoc {args.network} ({e}), chuyen sang ssd-mobilenet-v2...")
            net = jetson.inference.detectNet("ssd-mobilenet-v2", threshold=args.threshold)
        print("[AI] San sang nhan dien!")
    else:
        print("[CANH BAO] Chua co jetson.inference, chi hien thi hinh ghep.")

    use_sharpen = args.sharpen

    if not args.headless:
        print("\nPhim chinh:")
        print("  '-' / '=' : Giam / Tang cu ly hoi tu D (0.20m <-> 5.0m) khac phuc mat chi tiet ~50cm")
        print("  '9' / '0' : Chinh khoang cach giua 2 tam ong kinh B (cm)")
        print("  '[' / ']' : Chinh goc giua 2 cam        | ',' / '.' : Chinh HFOV")
        print("  'k'       : Doi equi <-> rect           | 'n' / 'm' : Dich duong noi")
        print("  'b'       : Doi blend (0/16/32/48/64/96)| 'v'       : Bat/tat duong noi dong")
        print("  'g'       : Bat/tat can bang mau/sang   | 'u'       : Bat/tat lam net phan mem")
        print("  'w' / 's' : Chinh lech doc dy           | 'x'       : Dao Trai <-> Phai")
        print("  'c'       : Tu dong can chinh (nhin xa) | 'l'       : Luu cau hinh | 'q' : Thoat\n")

    prev_time = time.time()
    frame_idx = 0
    fps_hist = []
    last_boxes = []
    rgb_buf = None
    sharp_buf = None

    try:
        while True:
            img0 = cam0.read()
            img1 = cam1.read()
            if img0 is None or img1 is None:
                time.sleep(0.005)
                continue

            frame = stitcher.stitch(img0, img1)

            if use_sharpen:
                if sharp_buf is None or sharp_buf.shape != frame.shape:
                    sharp_buf = np.empty_like(frame)
                cv2.filter2D(frame, -1, SHARPEN_KERNEL, dst=sharp_buf)
                frame = sharp_buf

            frame_idx += 1

            if net is not None and (frame_idx % max(1, args.frame_skip) == 0 or not last_boxes):
                if rgb_buf is None or rgb_buf.shape != frame.shape:
                    rgb_buf = np.empty_like(frame)
                cv2.cvtColor(frame, cv2.COLOR_BGR2RGB, dst=rgb_buf)
                cuda_img = jetson.utils.cudaFromNumpy(rgb_buf)
                detections = net.Detect(cuda_img, overlay="none")
                last_boxes = [
                    (int(d.Left), int(d.Top), int(d.Right), int(d.Bottom),
                     net.GetClassDesc(d.ClassID), d.Confidence)
                    for d in detections
                ]

            now = time.time()
            dt = now - prev_time
            prev_time = now
            fps_hist.append(1.0 / dt if dt > 0 else 0.0)
            if len(fps_hist) > 20:
                fps_hist.pop(0)
            avg_fps = sum(fps_hist) / len(fps_hist)
            obj_count = len(last_boxes)

            if args.headless:
                if frame_idx % 30 == 0:
                    net_fps = net.GetNetworkFPS() if net is not None else 0.0
                    print(f"[HEADLESS] FPS: {avg_fps:4.1f} (Net: {net_fps:4.1f}) | Objects: {obj_count}")
                continue

            # Copy nhe neu can ve khung de khong ve chong len out_buf dung lai
            vis = frame.copy() if not use_sharpen else frame
            for (x1, y1, x2, y2, label, conf) in last_boxes:
                cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(vis, f"{label} {conf:.2f}", (x1, max(y1 - 8, 15)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

            H, W = vis.shape[:2]
            cv2.rectangle(vis, (0, H - 30), (W, H), (0, 0, 0), -1)
            cv2.putText(
                vis,
                f"{W}x{H} ang:{stitcher.cam_angle:.1f} D:{stitcher.focus_dist:.2f}m "
                f"bl:{stitcher.blend} CB:{int(stitcher.color_balance)} SH:{int(use_sharpen)} OBJ:{obj_count}",
                (8, H - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
            cv2.putText(vis, f"FPS:{avg_fps:.1f}", (W - 95, H - 9),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

            show = vis
            if args.out_width > 0:
                s = args.out_width / float(W)
                show = cv2.resize(vis, (args.out_width, int(H * s)))
            cv2.imshow("DUAL CAM V2 + COLOR BALANCE + SHARPEN", show)

            key = cv2.waitKey(1) & 0xFF
            changed = True
            if key == ord("q"):
                break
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
                stitcher.color_balance = not stitcher.color_balance
                changed = False
                print(f"[CHINH] Color Balance = {stitcher.color_balance}")
            elif key == ord("u"):
                use_sharpen = not use_sharpen
                changed = False
                print(f"[CHINH] Software Sharpen = {use_sharpen}")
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
                print(f"[CHINH] {stitcher.lens} ang={stitcher.cam_angle:.1f} fov={stitcher.hfov:.0f} "
                      f"D={stitcher.focus_dist:.2f}m B={stitcher.baseline*100:.1f}cm "
                      f"bl={stitcher.blend} dy={stitcher.dy} -> {stitcher.out_w}x{stitcher.out_h}")

    except KeyboardInterrupt:
        print("\n[STOP] Da dung chuong trinh.")

    finally:
        cam0.stop()
        cam1.stop()
        if not args.headless:
            cv2.destroyAllWindows()
        print("[DONE] Da tat ca 2 camera an toan.")


if __name__ == "__main__":
    main()
