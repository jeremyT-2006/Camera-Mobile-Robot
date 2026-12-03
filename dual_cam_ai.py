import argparse
import json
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


def gstreamer_pipeline(
    sensor_id=0,
    capture_width=1280,
    capture_height=720,
    display_width=640,
    display_height=480,
    framerate=30,
    flip_method=0,
):
    return (
        f"nvarguscamerasrc sensor-id={sensor_id} ! "
        f"video/x-raw(memory:NVMM), width=(int){capture_width}, height=(int){capture_height}, "
        f"format=(string)NV12, framerate=(fraction){framerate}/1 ! "
        f"nvvidconv flip-method={flip_method} ! "
        f"video/x-raw, width=(int){display_width}, height=(int){display_height}, format=(string)BGRx ! "
        "videoconvert ! "
        "video/x-raw, format=(string)BGR ! appsink drop=1"
    )


class CameraStream:
    """Doc camera CSI bang luong rieng de 2 mat dong bo va it tre."""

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


class DualEyeStitcher:
    """Ghep 2 mat camera thanh 1 khung hinh goc rong 720x640, cat bo phan trung."""

    def __init__(self, in_w=640, in_h=480, out_w=720, out_h=640, overlap=180, dy=0, swap=False):
        self.in_w = in_w
        self.in_h = in_h
        self.out_w = out_w
        self.out_h = out_h
        self.overlap = overlap
        self.dy = dy
        self.swap = swap
        self.homography = None
        self.alpha_L = None
        self.alpha_R = None
        self._rebuild_weights()

    def _rebuild_weights(self):
        self.overlap = max(0, min(int(self.overlap), self.in_w - 40))
        if self.overlap > 0:
            lin = np.linspace(1.0, 0.0, self.overlap, dtype=np.float32)
            self.alpha_L = lin.reshape(1, self.overlap, 1)
            self.alpha_R = (1.0 - lin).reshape(1, self.overlap, 1)
        else:
            self.alpha_L = None
            self.alpha_R = None

    def set_overlap(self, value):
        self.overlap = value
        self._rebuild_weights()

    def _shift_vertical(self, img):
        if self.dy == 0:
            return img
        h, _ = img.shape[:2]
        out = np.zeros_like(img)
        if self.dy > 0 and self.dy < h:
            out[self.dy :, :] = img[: h - self.dy, :]
        elif self.dy < 0 and (-self.dy) < h:
            abs_dy = -self.dy
            out[: h - abs_dy, :] = img[abs_dy:, :]
        return out

    def calibrate_auto(self, img0, img1):
        """Tu dong tim phan trung va tinh ma tran ghep Homography 1 lan."""
        left_img, right_img = (img1, img0) if self.swap else (img0, img1)
        gray_l = cv2.cvtColor(left_img, cv2.COLOR_BGR2GRAY)
        gray_r = cv2.cvtColor(right_img, cv2.COLOR_BGR2GRAY)

        orb = cv2.ORB_create(nfeatures=800)
        kp1, des1 = orb.detectAndCompute(gray_l, None)
        kp2, des2 = orb.detectAndCompute(gray_r, None)

        if des1 is None or des2 is None or len(kp1) < 15 or len(kp2) < 15:
            return False, "Khong du chi tiet anh de tu dong ghep."

        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        matches = sorted(bf.match(des2, des1), key=lambda m: m.distance)
        good = matches[: min(80, len(matches))]
        if len(good) < 12:
            return False, f"So diem khop qua it ({len(good)})."

        src_pts = np.float32([kp2[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp1[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

        H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
        if H is None:
            return False, "Khong tinh duoc Homography."

        det = np.linalg.det(H[:2, :2])
        if det < 0.3 or det > 3.0:
            return False, f"Goc ghep bi meo bat thuong (det={det:.2f})."

        self.homography = H
        return True, f"Da can chinh tu dong thanh cong ({int(mask.sum())} diem khop)!"

    def stitch(self, img0, img1):
        left_img, right_img = (img1, img0) if self.swap else (img0, img1)

        if self.homography is not None:
            pano = self._stitch_homography(left_img, right_img)
        else:
            pano = self._stitch_feather(left_img, right_img)

        return cv2.resize(pano, (self.out_w, self.out_h), interpolation=cv2.INTER_LINEAR)

    def _stitch_feather(self, left_img, right_img):
        right_aligned = self._shift_vertical(right_img)
        if self.overlap <= 0:
            return np.hstack((left_img, right_aligned))

        cut_l = self.in_w - self.overlap
        left_part = left_img[:, :cut_l]
        overlap_l = left_img[:, cut_l:].astype(np.float32)
        overlap_r = right_aligned[:, : self.overlap].astype(np.float32)
        right_part = right_aligned[:, self.overlap :]

        blended = (overlap_l * self.alpha_L + overlap_r * self.alpha_R).astype(np.uint8)
        return np.hstack((left_part, blended, right_part))

    def _stitch_homography(self, left_img, right_img):
        h, w = left_img.shape[:2]
        warped_r = cv2.warpPerspective(right_img, self.homography, (w * 2, h))

        col_has_data = np.any(warped_r > 5, axis=(0, 2))
        max_x = w + (w // 2)
        if np.any(col_has_data):
            max_x = max(w + 20, int(np.where(col_has_data)[0][-1]) + 1)
        canvas = warped_r[:, :max_x].copy()

        blend_w = min(60, w // 4)
        canvas[:, : w - blend_w] = left_img[:, : w - blend_w]

        overlap_mask = np.any(canvas[:, w - blend_w : w] > 5, axis=2, keepdims=True)
        alpha = np.linspace(1.0, 0.0, blend_w, dtype=np.float32).reshape(1, blend_w, 1)
        blended = (
            left_img[:, w - blend_w : w].astype(np.float32) * alpha
            + canvas[:, w - blend_w : w].astype(np.float32) * (1.0 - alpha)
        ).astype(np.uint8)

        canvas[:, w - blend_w : w] = np.where(overlap_mask, blended, left_img[:, w - blend_w : w])
        return canvas

    def save_config(self, path=CONFIG_FILE):
        data = {
            "overlap": int(self.overlap),
            "dy": int(self.dy),
            "swap": bool(self.swap),
            "homography": self.homography.tolist() if self.homography is not None else None,
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2)

    def load_config(self, path=CONFIG_FILE):
        if not os.path.exists(path):
            return False
        try:
            with open(path, "r") as f:
                data = json.load(f)
            self.set_overlap(data.get("overlap", self.overlap))
            self.dy = int(data.get("dy", 0))
            self.swap = bool(data.get("swap", False))
            h_mat = data.get("homography")
            self.homography = np.array(h_mat, dtype=np.float64) if h_mat is not None else None
            return True
        except Exception:
            return False


def parse_args():
    parser = argparse.ArgumentParser(description="Ghep 2 Camera thanh 720x640 + AI Nhan Dien Vat The")
    parser.add_argument("--out-width", type=int, default=720, help="Chieu rong khung hinh sau ghep (mac dinh 720)")
    parser.add_argument("--out-height", type=int, default=640, help="Chieu cao khung hinh sau ghep (mac dinh 640)")
    parser.add_argument("--overlap", type=int, default=180, help="Do rong vung trung cat bo (pixel)")
    parser.add_argument("--flip", type=int, default=0, help="Xoay anh camera (0=binh thuong, 2=xoay 180)")
    parser.add_argument("--swap", action="store_true", help="Dao nguoc vi tri Trai/Phai giua CAM0 va CAM1")
    parser.add_argument("--network", type=str, default="ssd-mobilenet-v2", help="Model AI: ssd-mobilenet-v2 hoac ssd-mobilenet-v1")
    parser.add_argument("--threshold", type=float, default=0.45, help="Nguong tin cay nhan dien (0.0 - 1.0)")
    return parser.parse_args()


def main():
    args = parse_args()

    print("=" * 65)
    print("  GHEP 2 CAMERA (720x640) + NHAN DIEN AI TREN JETSON NANO")
    print(f"  Khung hinh ra : {args.out_width} x {args.out_height}")
    print(f"  Model AI      : {args.network}")
    print("=" * 65)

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

    stitcher = DualEyeStitcher(
        in_w=640,
        in_h=480,
        out_w=args.out_width,
        out_h=args.out_height,
        overlap=args.overlap,
        swap=args.swap,
    )
    if stitcher.load_config():
        print(f"[INFO] Da tai cau hinh ghep tu {CONFIG_FILE} (overlap={stitcher.overlap}, dy={stitcher.dy}, swap={stitcher.swap})")

    net = None
    if USE_JETSON_INFERENCE:
        print(f"[AI] Dang nap model TensorRT: {args.network}...")
        net = jetson.inference.detectNet(args.network, threshold=args.threshold)
        print("[AI] San sang nhan dien!")
    else:
        print("[CANH BAO] Chua co jetson.inference, chi hien thi hinh ghep 2 camera.")

    print("\nPhim chinh nhanh tren man hinh:")
    print("  '[' / ']' : Giam / Tang vung cat trung giua 2 cam")
    print("  'w' / 's' : Chinh lech cao thap giua 2 cam")
    print("  'x'       : Dao ben Trai <-> Phai neu 2 cam bi nguoc vi tri")
    print("  'c'       : Tu dong can chinh goc ghep (Homography)")
    print("  'r'       : Quay ve che do ghep nhanh (Feather Blend)")
    print("  'l'       : Luu cau hinh ghep lai")
    print("  'q'       : Thoat\n")

    prev_time = time.time()

    try:
        while True:
            img0 = cam0.read()
            img1 = cam1.read()
            if img0 is None or img1 is None:
                time.sleep(0.01)
                continue

            frame = stitcher.stitch(img0, img1)
            obj_count = 0

            if net is not None:
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                cuda_img = jetson.utils.cudaFromNumpy(rgb_frame)
                detections = net.Detect(cuda_img, overlay="none")
                obj_count = len(detections)

                for det in detections:
                    x1, y1 = int(det.Left), int(det.Top)
                    x2, y2 = int(det.Right), int(det.Bottom)
                    label = net.GetClassDesc(det.ClassID)
                    conf = det.Confidence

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
            fps = 1.0 / (now - prev_time) if (now - prev_time) > 0 else 0.0
            prev_time = now

            mode_name = "AUTO-H" if stitcher.homography is not None else f"OVL:{stitcher.overlap}px"
            cv2.rectangle(frame, (0, args.out_height - 40), (args.out_width, args.out_height), (0, 0, 0), -1)
            cv2.putText(
                frame,
                f"720x640 | {mode_name} | OBJ: {obj_count}",
                (15, args.out_height - 13),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )
            cv2.putText(
                frame,
                f"FPS: {fps:.1f}",
                (args.out_width - 130, args.out_height - 13),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
            )

            cv2.imshow("DUAL CAM 720x640 + AI DETECTION", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("["):
                stitcher.set_overlap(stitcher.overlap - 10)
                print(f"[CHINH] Overlap = {stitcher.overlap} px")
            elif key == ord("]"):
                stitcher.set_overlap(stitcher.overlap + 10)
                print(f"[CHINH] Overlap = {stitcher.overlap} px")
            elif key == ord("w"):
                stitcher.dy -= 2
                print(f"[CHINH] Lech doc dy = {stitcher.dy} px")
            elif key == ord("s"):
                stitcher.dy += 2
                print(f"[CHINH] Lech doc dy = {stitcher.dy} px")
            elif key == ord("x"):
                stitcher.swap = not stitcher.swap
                stitcher.homography = None
                print(f"[CHINH] Dao Trai/Phai = {stitcher.swap}")
            elif key == ord("c"):
                ok, msg = stitcher.calibrate_auto(img0, img1)
                print(f"[AUTO] {msg}")
            elif key == ord("r"):
                stitcher.homography = None
                print("[INFO] Ve che do ghep nhanh.")
            elif key == ord("l"):
                stitcher.save_config()
                print(f"[LUU] Da luu cau hinh vao {CONFIG_FILE}")

    except KeyboardInterrupt:
        print("\n[STOP] Da dung chuong trinh.")

    finally:
        cam0.stop()
        cam1.stop()
        cv2.destroyAllWindows()
        print("[DONE] Da tat ca 2 camera an toan.")


if __name__ == "__main__":
    main()
