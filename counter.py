"""Count vehicles crossing a virtual line using YOLOv8 + ByteTrack."""
import argparse, csv, os

import cv2
from ultralytics import YOLO

CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


def side(p, a, b):
    """Sign of point p relative to line a->b."""
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) > 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--model", default="yolov8n.pt")
    ap.add_argument("--line", type=float, default=0.6, help="horizontal line position (0-1 of height)")
    ap.add_argument("--out", default="output")
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    model = YOLO(a.model)
    last_side, counted = {}, set()
    counts = {"in": {c: 0 for c in CLASSES.values()}, "out": {c: 0 for c in CLASSES.values()}}
    writer = None
    src = int(a.source) if a.source.isdigit() else a.source

    for r in model.track(src, stream=True, persist=True, classes=list(CLASSES),
                         tracker="bytetrack.yaml", verbose=False):
        frame = r.orig_img.copy()
        h, w = frame.shape[:2]
        A, B = (0, int(h * a.line)), (w, int(h * a.line))
        if writer is None:
            writer = cv2.VideoWriter(os.path.join(a.out, "counted.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 25, (w, h))
        if r.boxes.id is not None:
            for box, tid, cls in zip(r.boxes.xyxy.int().tolist(), r.boxes.id.int().tolist(), r.boxes.cls.int().tolist()):
                cx, cy = (box[0] + box[2]) // 2, (box[1] + box[3]) // 2
                s = side((cx, cy), A, B)
                if tid in last_side and last_side[tid] != s and tid not in counted:
                    counted.add(tid)
                    counts["in" if s else "out"][CLASSES[cls]] += 1
                last_side[tid] = s
                cv2.rectangle(frame, box[:2], box[2:], (255, 180, 0), 2)
                cv2.circle(frame, (cx, cy), 4, (0, 0, 255), -1)
        cv2.line(frame, A, B, (0, 255, 255), 2)
        total_in, total_out = sum(counts["in"].values()), sum(counts["out"].values())
        cv2.putText(frame, f"IN: {total_in}  OUT: {total_out}", (20, 40), cv2.FONT_HERSHEY_DUPLEX, 1.1, (0, 255, 255), 2)
        writer.write(frame)
        if a.show:
            cv2.imshow("counter", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    if writer:
        writer.release()
    with open(os.path.join(a.out, "counts.csv"), "w", newline="") as f:
        w_ = csv.writer(f)
        w_.writerow(["class", "in", "out"])
        for c in CLASSES.values():
            w_.writerow([c, counts["in"][c], counts["out"][c]])
    print(counts)


if __name__ == "__main__":
    main()
