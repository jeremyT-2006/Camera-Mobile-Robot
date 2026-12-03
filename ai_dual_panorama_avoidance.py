import argparse
import json
import os
import struct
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

try:
    import serial
    HAS_SERIAL = True
except ImportError:
    HAS_SERIAL = False


CALIB_FILE = "stitch_config.json"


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
    """Thread đọc camera CSI liên tục để đồng bộ 2 mắt và giảm độ trễ."""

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
    """Ghép 2 khung hình trái/phải thành 1 góc nhìn rộng, cắt phần trùng và trộn mượt."""

    def __init__(self, in_w=640, in_h=480, out_w=720, out_h=640, overlap=180, dy=0):
        self.in_w = in_w
        self.in_h = in_h
        self.out_w = out_w
        self.out_h = out_h
        self.overlap = overlap
        self.dy = dy
        self.homography = None
        self.alpha_L = None
        self.alpha_R = None
        self._rebuild_blend_weights()

    def _rebuild_blend_weights(self):
        self.overlap = max(0, min(int(self.overlap), self.in_w - 40))
        if self.overlap > 0:
            lin = np.linspace(1.0, 0.0, self.overlap, dtype=np.float32)
            self.alpha_L = lin.reshape(1, self.overlap, 1)
            self.alpha_R = (1.0 - lin).reshape(1, self.overlap, 1)
        else:
            self.alpha_L = None
            self.alpha_R = None

    def set_overlap(self, new_overlap):
        self.overlap = new_overlap
        self._rebuild_blend_weights()

    def shift_vertical(self, img):
        if self.dy == 0:
            return img
        h, w = img.shape[:2]
        shifted = np.zeros_like(img)
        if self.dy > 0:
            if self.dy < h:
                shifted[self.dy :, :] = img[: h - self.dy, :]
        else:
            abs_dy = -self.dy
            if abs_dy < h:
                shifted[: h - abs_dy, :] = img[abs_dy:, :]
        return shifted

    def calibrate_auto_homography(self, img_left, img_right):
        """Tìm ma trận Homography 1 lần bằng ORB + RANSAC để căn chỉnh 2 camera."""
        gray_l = cv2.cvtColor(img_left, cv2.COLOR_BGR2GRAY)
        gray_r = cv2.cvtColor(img_right, cv2.COLOR_BGR2GRAY)

        orb = cv2.ORB_create(nfeatures=800)
        kp1, des1 = orb.detectAndCompute(gray_l, None)
        kp2, des2 = orb.detectAndCompute(gray_r, None)

        if des1 is None or des2 is None or len(kp1) < 15 or len(kp2) < 15:
            return False, "Khong du dac trung anh de tu dong ghep (hay huong camera ve noi co nhieu chi tiet)."

        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        matches = bf.match(des2, des1)
        matches = sorted(matches, key=lambda m: m.distance)

        good = matches[: min(80, len(matches))]
        if len(good) < 12:
            return False, f"So diem khop qua it ({len(good)} diem)."

        src_pts = np.float32([kp2[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp1[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

        H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
        if H is None:
            return False, "Khong tinh duoc ma tran Homography."

        det = np.linalg.det(H[:2, :2])
        if det < 0.3 or det > 3.0:
            return False, f"Ma tran H bi meo bat thuong (det={det:.2f})."

        self.homography = H
        return True, f"Da can chinh Homography thanh cong voi {int(mask.sum())} inliers!"

    def stitch(self, img_left, img_right):
        if self.homography is not None:
            pano = self._stitch_homography(img_left, img_right)
        else:
            pano = self._stitch_feather(img_left, img_right)

        return cv2.resize(pano, (self.out_w, self.out_h), interpolation=cv2.INTER_LINEAR)

    def _stitch_feather(self, img_left, img_right):
        img_r_aligned = self.shift_vertical(img_right)
        if self.overlap <= 0:
            return np.hstack((img_left, img_r_aligned))

        cut_l = self.in_w - self.overlap
        left_part = img_left[:, :cut_l]
        overlap_l = img_left[:, cut_l:].astype(np.float32)
        overlap_r = img_r_aligned[:, : self.overlap].astype(np.float32)
        right_part = img_r_aligned[:, self.overlap :]

        blended = (overlap_l * self.alpha_L + overlap_r * self.alpha_R).astype(np.uint8)
        return np.hstack((left_part, blended, right_part))

    def _stitch_homography(self, img_left, img_right):
        h, w = img_left.shape[:2]
        canvas_w = w * 2
        warped_r = cv2.warpPerspective(img_right, self.homography, (canvas_w, h))

        col_has_data = np.any(warped_r > 5, axis=(0, 2))
        max_x = w + (w // 2)
        if np.any(col_has_data):
            max_x = max(w + 20, int(np.where(col_has_data)[0][-1]) + 1)
        canvas = warped_r[:, :max_x].copy()

        blend_w = min(60, w // 4)
        canvas[:, : w - blend_w] = img_left[:, : w - blend_w]

        overlap_mask = np.any(canvas[:, w - blend_w : w] > 5, axis=2, keepdims=True)
        alpha = np.linspace(1.0, 0.0, blend_w, dtype=np.float32).reshape(1, blend_w, 1)
        blended_strip = (
            img_left[:, w - blend_w : w].astype(np.float32) * alpha
            + canvas[:, w - blend_w : w].astype(np.float32) * (1.0 - alpha)
        ).astype(np.uint8)

        canvas[:, w - blend_w : w] = np.where(overlap_mask, blended_strip, img_left[:, w - blend_w : w])
        return canvas

    def save_config(self, path=CALIB_FILE):
        data = {
            "overlap": int(self.overlap),
            "dy": int(self.dy),
            "homography": self.homography.tolist() if self.homography is not None else None,
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2)

    def load_config(self, path=CALIB_FILE):
        if not os.path.exists(path):
            return False
        try:
            with open(path, "r") as f:
                data = json.load(f)
            self.set_overlap(data.get("overlap", self.overlap))
            self.dy = int(data.get("dy", 0))
            h_mat = data.get("homography")
            self.homography = np.array(h_mat, dtype=np.float64) if h_mat is not None else None
            return True
        except Exception:
            return False


def build_motor_packet(cmd, v_lin, w_ang, dist_m):
    """Đóng gói bản tin nhị phân 10-byte truyền xuống Arduino/STM32 qua UART."""
    v_mms = max(-3000, min(3000, int(v_lin * 1000)))
    w_mrads = max(-5000, min(5000, int(w_ang * 1000)))
    dist_mm = max(0, min(65000, int(dist_m * 1000)))
    payload = struct.pack("<BBBhhH", 0xAA, 0x55, cmd, v_mms, w_mrads, dist_mm)
    checksum = 0
    for b in payload[2:]:
        checksum ^= b
    return payload + struct.pack("<B", checksum)


def compute_wheel_pwm(v_lin, w_ang, wheel_base=0.22, v_max=0.45):
    """Động học xe 2 bánh vi sai -> quy đổi ra xung PWM (-255 .. +255) cho bánh Trái/Phải."""
    v_r = v_lin + (w_ang * wheel_base) / 2.0
    v_l = v_lin - (w_ang * wheel_base) / 2.0

    pwm_l = int(max(-255, min(255, (v_l / v_max) * 255)))
    pwm_r = int(max(-255, min(255, (v_r / v_max) * 255)))
    return pwm_l, pwm_r


def parse_args():
    parser = argparse.ArgumentParser(description="Dual-Camera Panorama (720x640) + AI Obstacle Avoidance")
    parser.add_argument("--cam-w", type=int, default=640, help="Chieu rong moi camera (mac dinh 640)")
    parser.add_argument("--cam-h", type=int, default=480, help="Chieu cao moi camera (mac dinh 480)")
    parser.add_argument("--out-width", type=int, default=720, help="Chieu rong khung hinh sau ghep (mac dinh 720)")
    parser.add_argument("--out-height", type=int, default=640, help="Chieu cao khung hinh sau ghep (mac dinh 640)")
    parser.add_argument("--overlap", type=int, default=180, help="So pixel trung nhau cat bo giua 2 cam")
    parser.add_argument("--flip", type=int, default=0, help="Flip method GStreamer (0=binh thuong, 2=xoay 180)")
    parser.add_argument("--network", type=str, default="ssd-mobilenet-v1", help="Model AI: ssd-mobilenet-v1 hoac ssd-mobilenet-v2")
    parser.add_argument("--threshold", type=float, default=0.45, help="Nguong tin cay AI")
    parser.add_argument("--kp", type=float, default=1.4, help="He so lai ty le Kp")
    parser.add_argument("--auto-calib", action="store_true", help="Tu dong tim diem khop Homography khi khoi dong")
    parser.add_argument("--serial-port", type=str, default="", help="Cong UART xuong STM32/Arduino (vd: /dev/ttyACM0 hoac /dev/ttyTHS1)")
    parser.add_argument("--baudrate", type=int, default=115200, help="Toc do Baudrate UART")
    parser.add_argument("--headless", action="store_true", help="Chay khong hien thi cua so de dat FPS cao nhat")
    return parser.parse_args()


def main():
    args = parse_args()

    print("=" * 68)
    print("  DUAL-EYE PANORAMA (720x640) + AI OBSTACLE AVOIDANCE ROBOT")
    print(f"  Output Frame : {args.out_width} x {args.out_height}")
    print(f"  AI Model     : {args.network} (jetson.inference={USE_JETSON_INFERENCE})")
    print(f"  UART Port    : {args.serial_port if args.serial_port else 'Simulation Only'}")
    print("=" * 68)

    cam0 = CameraStream(sensor_id=0, width=args.cam_w, height=args.cam_h, flip_method=args.flip)
    cam1 = CameraStream(sensor_id=1, width=args.cam_w, height=args.cam_h, flip_method=args.flip)

    if not cam0.start():
        print("[LOI] Khong mo duoc Camera 0 (CAM0 / Trai). Kiem tra lai cap CSI!")
        sys.exit(1)
    if not cam1.start():
        print("[LOI] Khong mo duoc Camera 1 (CAM1 / Phai). Kiem tra lai cap CSI!")
        cam0.stop()
        sys.exit(1)

    time.sleep(1.0)

    stitcher = DualEyeStitcher(
        in_w=args.cam_w,
        in_h=args.cam_h,
        out_w=args.out_width,
        out_h=args.out_height,
        overlap=args.overlap,
    )
    if stitcher.load_config():
        print(f"[INFO] Da nap cau hinh ghep tu {CALIB_FILE} (overlap={stitcher.overlap}, dy={stitcher.dy}).")

    net = None
    if USE_JETSON_INFERENCE:
        print(f"[AI] Dang nap model TensorRT: {args.network}...")
        try:
            net = jetson.inference.detectNet(args.network, threshold=args.threshold)
        except Exception:
            print("[AI] Fallback sang ssd-mobilenet-v2...")
            net = jetson.inference.detectNet("ssd-mobilenet-v2", threshold=args.threshold)
        print("[AI] Nap model thanh cong!")

    ser = None
    if args.serial_port:
        if not HAS_SERIAL:
            print("[CANH BAO] Chua cai pyserial (pip3 install pyserial). Chuyen sang che do mo phong UART.")
        else:
            try:
                ser = serial.Serial(args.serial_port, args.baudrate, timeout=0.05)
                print(f"[UART] Da ket noi thanh cong cong {args.serial_port} @ {args.baudrate} bps.")
            except Exception as e:
                print(f"[CANH BAO] Khong mo duoc cong {args.serial_port}: {e}")

    if args.auto_calib:
        f0 = cam0.read()
        f1 = cam1.read()
        if f0 is not None and f1 is not None:
            ok, msg = stitcher.calibrate_auto_homography(f0, f1)
            print(f"[AUTO-CALIB] {msg}")

    out_w, out_h = args.out_width, args.out_height
    zone_left = out_w // 3
    zone_right = 2 * (out_w // 3)
    cx_ref = out_w / 2.0
    fx = out_w * 0.75
    danger_box_h = int(out_h * 0.23)

    print("\nPhim dieu khien nhanh tren cua so video:")
    print("  '[' / ']' : Giam / Tang vung cat trung giua 2 cam")
    print("  'w' / 's' : Chinh lech do cao giua 2 cam")
    print("  'c'       : Tu dong can chinh goc ghep (ORB Homography)")
    print("  'r'       : Reset ve che do ghep nhanh (Feather Blend)")
    print("  'l'       : Luu cau hinh ghep vao file")
    print("  'q'       : Thoat an toan\n")

    prev_time = time.time()
    frame_idx = 0

    try:
        while True:
            img0 = cam0.read()
            img1 = cam1.read()
            if img0 is None or img1 is None:
                time.sleep(0.01)
                continue

            stitched = stitcher.stitch(img0, img1)

            robot_action = "FORWARD"
            action_color = (0, 255, 0)
            v_lin = 0.35
            w_ang = 0.0
            nearest_dist = 9.99
            cmd_byte = 0x01

            if net is not None:
                rgb_img = cv2.cvtColor(stitched, cv2.COLOR_BGR2RGB)
                cuda_img = jetson.utils.cudaFromNumpy(rgb_img)
                detections = net.Detect(cuda_img, overlay="none")

                left_danger = 0
                right_danger = 0
                closest_hazard = None
                max_h = 0

                for det in detections:
                    x1, y1 = int(det.Left), int(det.Top)
                    x2, y2 = int(det.Right), int(det.Bottom)
                    cx = int(det.Center[0])
                    bh = int(det.Height)
                    label = net.GetClassDesc(det.ClassID)
                    conf = det.Confidence

                    is_close = bh > danger_box_h
                    box_color = (0, 0, 255) if is_close else (0, 255, 0)

                    dist_est = (fx * 0.5) / max(bh, 1.0)
                    if dist_est < nearest_dist:
                        nearest_dist = dist_est

                    if is_close:
                        if cx < cx_ref:
                            left_danger += bh
                        else:
                            right_danger += bh
                        if bh > max_h:
                            max_h = bh
                            closest_hazard = (cx, bh, dist_est)

                    if not args.headless:
                        cv2.rectangle(stitched, (x1, y1), (x2, y2), box_color, 2)
                        cv2.putText(
                            stitched,
                            f"{label} {conf:.2f}",
                            (x1, max(y1 - 8, 15)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5,
                            box_color,
                            2,
                        )

                if closest_hazard is not None:
                    h_cx, h_bh, h_dist = closest_hazard
                    steer_err = (h_cx - cx_ref) / fx

                    if zone_left <= h_cx <= zone_right:
                        robot_action = "EVADE (SPIN)"
                        action_color = (0, 0, 255)
                        v_lin = 0.0
                        w_ang = -1.2 if left_danger > right_danger else 1.2
                    elif h_cx < zone_left:
                        robot_action = "TURN RIGHT"
                        action_color = (0, 255, 255)
                        v_lin = 0.20
                        w_ang = -args.kp * max(0.25, abs(steer_err))
                    else:
                        robot_action = "TURN LEFT"
                        action_color = (0, 255, 255)
                        v_lin = 0.20
                        w_ang = args.kp * max(0.25, abs(steer_err))

            pwm_l, pwm_r = compute_wheel_pwm(v_lin, w_ang)
            packet = build_motor_packet(cmd_byte, v_lin, w_ang, nearest_dist)

            if ser is not None:
                ser.write(packet)

            now = time.time()
            fps = 1.0 / (now - prev_time) if (now - prev_time) > 0 else 0.0
            prev_time = now
            frame_idx += 1

            if not args.headless:
                cv2.line(stitched, (zone_left, 0), (zone_left, out_h), (200, 200, 200), 1)
                cv2.line(stitched, (zone_right, 0), (zone_right, out_h), (200, 200, 200), 1)
                cv2.putText(stitched, "LEFT", (zone_left // 2 - 25, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
                cv2.putText(stitched, "CENTER", (out_w // 2 - 35, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
                cv2.putText(stitched, "RIGHT", (zone_right + (out_w - zone_right) // 2 - 30, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

                cv2.rectangle(stitched, (0, out_h - 78), (out_w, out_h), (0, 0, 0), -1)
                cv2.putText(
                    stitched,
                    f"ACTION: {robot_action}",
                    (15, out_h - 44),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.85,
                    action_color,
                    2,
                )
                cv2.putText(
                    stitched,
                    f"PWM L:{pwm_l:+4d}  R:{pwm_r:+4d} | Overlap:{stitcher.overlap}px",
                    (15, out_h - 14),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (220, 220, 220),
                    1,
                )
                cv2.putText(
                    stitched,
                    f"FPS: {fps:.1f}",
                    (out_w - 135, out_h - 44),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2,
                )

                cv2.imshow("DUAL PANORAMA 720x640 - OBSTACLE AVOIDANCE", stitched)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord("["):
                    stitcher.set_overlap(stitcher.overlap - 10)
                    print(f"[TUNE] Overlap = {stitcher.overlap} px")
                elif key == ord("]"):
                    stitcher.set_overlap(stitcher.overlap + 10)
                    print(f"[TUNE] Overlap = {stitcher.overlap} px")
                elif key == ord("w"):
                    stitcher.dy -= 2
                    print(f"[TUNE] Vertical dy = {stitcher.dy} px")
                elif key == ord("s"):
                    stitcher.dy += 2
                    print(f"[TUNE] Vertical dy = {stitcher.dy} px")
                elif key == ord("c"):
                    ok, msg = stitcher.calibrate_auto_homography(img0, img1)
                    print(f"[AUTO-CALIB] {msg}")
                elif key == ord("r"):
                    stitcher.homography = None
                    print("[INFO] Da quay ve che do ghep nhanh Feather Blend.")
                elif key == ord("l"):
                    stitcher.save_config()
                    print(f"[SAVE] Da luu cau hinh vao {CALIB_FILE}.")
            else:
                if frame_idx % 15 == 0:
                    print(f"[METRICS] FPS:{fps:4.1f} | Action:{robot_action:12s} | PWM_L:{pwm_l:+4d} PWM_R:{pwm_r:+4d} | Dist:{nearest_dist:.2f}m")

    except KeyboardInterrupt:
        print("\n[STOP] Nguoi dung dung chuong trinh.")

    finally:
        if ser is not None:
            stop_pkt = build_motor_packet(0x00, 0.0, 0.0, 0.0)
            ser.write(stop_pkt)
            ser.close()
        cam0.stop()
        cam1.stop()
        if not args.headless:
            cv2.destroyAllWindows()
        print("[DONE] Da tat camera va dung dong co an toan.")


if __name__ == "__main__":
    main()
