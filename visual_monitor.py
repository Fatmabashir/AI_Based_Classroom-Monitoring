"""Multi-person classroom visual monitor, compatible with the existing dashboard TCP clients.

Place in DLproj/visual_monitor.py. Uses YOLO26s pose + object models by default;
falls back to existing nano weights if small weights aren't present/downloadable.
"""
import os
import time
import signal
from pathlib import Path
from collections import defaultdict
from datetime import datetime

import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from ultralytics import YOLO
from yolo_frame_client import YOLOFrameClient
from visual_stats_client import VisualStatsClient

ROOT = Path(__file__).resolve().parent
SESSION_ID = os.getenv('CLASSROOM_SESSION_ID', '')
REPORTS = ROOT / 'reports' / 'sessions' / SESSION_ID if SESSION_ID else ROOT / 'reports'
OBJECT_WEIGHTS = os.getenv('CLASSROOM_OBJECT_MODEL', 'yolo26s.pt')
POSE_WEIGHTS = os.getenv('CLASSROOM_POSE_MODEL', 'yolo26s-pose.pt')
CAMERA_INDEX = int(os.getenv('CLASSROOM_CAMERA', '0'))
IMAGE_SIZE = int(os.getenv('CLASSROOM_IMGSZ', '640'))
PERSON_CONF = float(os.getenv('CLASSROOM_PERSON_CONF', '0.30'))
PHONE_CONF = float(os.getenv('CLASSROOM_PHONE_CONF', '0.20'))
MISSING_SECONDS = 1.8
STATE_EXPIRY_SECONDS = 20.0
DURATIONS = {'PHONE USE': 3.0, 'POSSIBLE SLEEPING': 5.0, 'STANDING': 3.0, 'LEFT SEAT': 3.0}
LABELS = {'PHONE USE': 'PHONE', 'POSSIBLE SLEEPING': 'HEAD DOWN', 'STANDING': 'STANDING', 'LEFT SEAT': 'LEFT SEAT'}


def load_model(preferred, fallback):
    try:
        print('Loading', preferred, flush=True)
        return YOLO(str(ROOT / preferred) if (ROOT / preferred).exists() else preferred)
    except Exception as exc:
        print(f'Could not load {preferred}: {exc}. Falling back to {fallback}', flush=True)
        return YOLO(str(ROOT / fallback) if (ROOT / fallback).exists() else fallback)


def valid_point(points, confidences, index, threshold=0.35):
    if index >= len(points):
        return None
    x, y = map(float, points[index])
    if x <= 0 or y <= 0:
        return None
    if confidences is not None and index < len(confidences) and float(confidences[index]) < threshold:
        return None
    return np.array([x, y], dtype=float)


def pose_behaviors(points, confidences, box):
    """Conservative posture heuristics, not medical or definitive sleep detection."""
    nose = valid_point(points, confidences, 0)
    left_ear = valid_point(points, confidences, 3)
    right_ear = valid_point(points, confidences, 4)
    ls = valid_point(points, confidences, 5)
    rs = valid_point(points, confidences, 6)
    lh = valid_point(points, confidences, 11)
    rh = valid_point(points, confidences, 12)
    shoulders = (ls + rs) / 2 if ls is not None and rs is not None else (ls if ls is not None else rs)
    hips = (lh + rh) / 2 if lh is not None and rh is not None else (lh if lh is not None else rh)
    x1, y1, x2, y2 = box
    height = max(1.0, y2 - y1)
    head_down = False
    if shoulders is not None:
        head = nose if nose is not None else (left_ear if left_ear is not None else right_ear)
        if head is not None:
            head_down = (shoulders[1] - head[1]) / height < 0.105
    standing = False
    if shoulders is not None and hips is not None:
        # Normalize by person's own box height; avoid original fixed pixel threshold.
        torso_ratio = (hips[1] - shoulders[1]) / height
        leg_visible = any(valid_point(points, confidences, i) is not None for i in (13, 14, 15, 16))
        standing = leg_visible and torso_ratio > 0.27 and (y2 - y1) / max(1.0, x2 - x1) > 1.6
    return head_down, standing


def phone_owner(phone_box, persons):
    """Assign a detected phone to a nearby person's box; ambiguous matches are ignored."""
    x1, y1, x2, y2 = phone_box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    candidates = []
    for person in persons:
        a, b, c, d = person['box']
        w, h = max(1, c - a), max(1, d - b)
        # Phone must be inside/very close to person's upper-body region.
        if a - 0.08 * w <= cx <= c + 0.08 * w and b - 0.08 * h <= cy <= b + 0.85 * h:
            pcx, pcy = (a + c) / 2, b + 0.43 * h
            dist = ((cx - pcx) / w) ** 2 + ((cy - pcy) / h) ** 2
            candidates.append((dist, person['id']))
    candidates.sort()
    if not candidates:
        return None
    if len(candidates) > 1 and candidates[1][0] - candidates[0][0] < 0.06:
        return None
    return candidates[0][1]


class PersonState:
    def __init__(self, now, center):
        self.last_seen = now
        self.anchor = np.array(center, dtype=float)
        self.timers = {name: None for name in DURATIONS}
        self.active = {name: False for name in DURATIONS}
        self.missing_since = None

    def update(self, event, detected, now):
        if not detected:
            self.timers[event] = None
            self.active[event] = False
            return False
        if self.timers[event] is None:
            self.timers[event] = now
        qualified = now - self.timers[event] >= DURATIONS[event]
        new_event = qualified and not self.active[event]
        self.active[event] = qualified
        return new_event


def main(stop_event=None, dashboard_mode=False):
    print('Multi-person visual monitor starting...', flush=True)
    running = True

    def stop_handler(signum, frame):
        nonlocal running
        running = False

    if stop_event is None:
        try:
            signal.signal(signal.SIGTERM, stop_handler)
            signal.signal(signal.SIGINT, stop_handler)
            if hasattr(signal, 'SIGBREAK'):
                signal.signal(signal.SIGBREAK, stop_handler)
        except ValueError:
            pass

    object_model = load_model(OBJECT_WEIGHTS, 'yolo26n.pt')
    pose_model = load_model(POSE_WEIGHTS, 'yolo26n-pose.pt')
    frame_client = YOLOFrameClient() if dashboard_mode else None
    stats_client = VisualStatsClient() if dashboard_mode else None
    if frame_client:
        frame_client.connect()
    if stats_client:
        stats_client.connect()

    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW if os.name == 'nt' else cv2.CAP_ANY)
    if not cap.isOpened():
        print('ERROR: Camera could not be opened.', flush=True)
        if frame_client:
            frame_client.close()
        if stats_client:
            stats_client.close()
        return

    counts = {name: 0 for name in DURATIONS}
    visual_log = []
    people = {}
    last_counts_send = 0

    def send_counts():
        if not stats_client:
            return
        if stats_client.sock is None and not stats_client.connect():
            return
        stats_client.send_stats(
            phone_count=counts['PHONE USE'],
            sleep_count=counts['POSSIBLE SLEEPING'],
            standing_count=counts['STANDING'],
            leave_count=counts['LEFT SEAT'],
        )

    pending_snapshots = []

    def log_event(pid, event):
        timestamp = datetime.now().strftime('%H:%M:%S')
        description = f'Student ID {pid}: {LABELS[event]} persisted for at least {DURATIONS[event]:g} seconds.'
        filename = f'{datetime.now().strftime("%Y%m%d_%H%M%S_%f")}_ID{pid}_{event.replace(" ", "_")}.jpg'
        relative = f'snapshots/{filename}'
        item = {'Timestamp': timestamp, 'Source': 'VISUAL', 'Event': event,
                'Description': description, 'Student_ID': pid, 'Snapshot': relative}
        visual_log.append(item)
        pending_snapshots.append((filename, pid, event))
        REPORTS.mkdir(parents=True, exist_ok=True)
        with (REPORTS / 'visual_events.jsonl').open('a', encoding='utf-8') as f:
            import json
            f.write(json.dumps(item) + '\n')
        counts[event] += 1
        print(f'{timestamp} | {event} | {description}', flush=True)
        send_counts()

    def save_reports():
        if not visual_log:
            print('No visual events recorded.', flush=True)
            return
        REPORTS.mkdir(exist_ok=True)
        stamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
        df = pd.DataFrame(visual_log)
        df.to_csv(REPORTS / f'{stamp}_visual_events.csv', index=False)
        summary = ['VISUAL STUDENT BEHAVIOUR MONITORING REPORT', '',
                   f'Total events: {len(df)}', f'Unique tracked student IDs with events: {df.Student_ID.nunique()}']
        summary.extend(f'{name}: {counts[name]}' for name in DURATIONS)
        summary.extend(['', df.to_string(index=False)])
        (REPORTS / f'{stamp}_visual_summary.txt').write_text('\n'.join(summary), encoding='utf-8')
        plt.figure(figsize=(9, 5))
        plt.bar([LABELS[k] for k in DURATIONS], [counts[k] for k in DURATIONS])
        plt.title('Visual Behaviour Events by Type')
        plt.ylabel('Events')
        plt.tight_layout()
        plt.savefig(REPORTS / f'{stamp}_visual_graph.png')
        plt.close()
        print('Visual reports saved in', REPORTS, flush=True)

    print('Camera started. Dashboard mode:', dashboard_mode, flush=True)
    send_counts()
    try:
        while running and (stop_event is None or not stop_event.is_set()):
            ok, frame = cap.read()
            if not ok:
                print('Camera read failed.', flush=True)
                break
            now = time.monotonic()
            # Tracking on the pose model ensures IDs and keypoints refer to the same person.
            pose_result = pose_model.track(frame, persist=True, tracker='bytetrack.yaml',
                                           conf=PERSON_CONF, imgsz=IMAGE_SIZE, verbose=False)[0]
            annotated = pose_result.plot()
            detections = []
            boxes = pose_result.boxes
            if boxes is not None and boxes.id is not None and pose_result.keypoints is not None:
                ids = boxes.id.int().cpu().tolist()
                xyxy = boxes.xyxy.cpu().numpy()
                kp_xy = pose_result.keypoints.xy.cpu().numpy()
                kp_conf = (pose_result.keypoints.conf.cpu().numpy()
                           if pose_result.keypoints.conf is not None else None)
                for i, pid in enumerate(ids):
                    if i >= len(kp_xy):
                        continue
                    box = xyxy[i]
                    center = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
                    head_down, standing = pose_behaviors(kp_xy[i], None if kp_conf is None else kp_conf[i], box)
                    detections.append({'id': pid, 'box': box, 'center': center,
                                       'head_down': head_down, 'standing': standing})

            # Run phone detection once per frame and assign each phone to an individual.
            obj_result = object_model.predict(frame, conf=PHONE_CONF, imgsz=IMAGE_SIZE, verbose=False)[0]
            phone_ids = set()
            if obj_result.boxes is not None:
                for box in obj_result.boxes:
                    class_id = int(box.cls[0])
                    if object_model.names[class_id] != 'cell phone':
                        continue
                    pbox = box.xyxy[0].cpu().numpy()
                    owner = phone_owner(pbox, detections)
                    if owner is not None:
                        phone_ids.add(owner)
                    x1, y1, x2, y2 = map(int, pbox)
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), (255, 140, 0), 2)
                    cv2.putText(annotated, f'Phone -> ID {owner}' if owner is not None else 'Phone (unassigned)',
                                (x1, max(15, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, .48, (255, 140, 0), 2)

            visible = set()
            for det in detections:
                pid = det['id']
                visible.add(pid)
                state = people.get(pid)
                if state is None:
                    state = PersonState(now, det['center'])
                    people[pid] = state
                state.last_seen = now
                state.missing_since = None
                x1, y1, x2, y2 = map(int, det['box'])
                w = max(1, x2 - x1)
                displacement = np.linalg.norm(np.array(det['center']) - state.anchor) / w
                # Position change is only a movement heuristic; it cannot prove someone left their seat.
                detected = {
                    'PHONE USE': pid in phone_ids,
                    'POSSIBLE SLEEPING': det['head_down'],
                    'STANDING': det['standing'],
                    'LEFT SEAT': displacement > 0.9,
                }
                for event, present in detected.items():
                    if state.update(event, present, now):
                        log_event(pid, event)
                active = [LABELS[name] for name in DURATIONS if state.active[name]]
                label = f'ID {pid}: ' + (', '.join(active) if active else 'NORMAL')
                color = (0, 0, 255) if active else (0, 200, 0)
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                cv2.putText(annotated, label, (x1, max(18, y1 - 12)),
                            cv2.FONT_HERSHEY_SIMPLEX, .48, color, 2)

            for pid, state in list(people.items()):
                if pid not in visible:
                    if state.missing_since is None:
                        state.missing_since = now
                    if now - state.missing_since > MISSING_SECONDS:
                        for event in DURATIONS:
                            state.update(event, False, now)
                if now - state.last_seen > STATE_EXPIRY_SECONDS:
                    del people[pid]

            if pending_snapshots:
                snapshots = REPORTS / 'snapshots'
                snapshots.mkdir(parents=True, exist_ok=True)
                for filename, pid, event in pending_snapshots:
                    snapshot = annotated.copy()
                    cv2.putText(snapshot, f'ID {pid}: {event}', (12, max(55, snapshot.shape[0]-35)),
                                cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 0, 255), 2)
                    cv2.imwrite(str(snapshots / filename), snapshot)
                pending_snapshots.clear()
            cv2.putText(annotated, f'Tracked students: {len(detections)}', (12, 26),
                        cv2.FONT_HERSHEY_SIMPLEX, .7, (255, 255, 255), 2)
            if dashboard_mode:
                if frame_client:
                    if frame_client.sock is None:
                        frame_client.connect()
                    frame_client.send_frame(annotated)
            else:
                cv2.imshow('Multi-Person Classroom Monitoring', annotated)
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                if key == ord('r'):
                    for det in detections:
                        people[det['id']].anchor = np.array(det['center'], dtype=float)
                    print('Reset anchors for visible students.', flush=True)
            if now - last_counts_send > 5:
                send_counts()
                last_counts_send = now
    except KeyboardInterrupt:
        print('Visual monitoring interrupted.', flush=True)
    finally:
        cap.release()
        if not dashboard_mode:
            cv2.destroyAllWindows()
        if frame_client:
            frame_client.close()
        if stats_client:
            stats_client.close()
        save_reports()
        print('Visual monitoring completed.', flush=True)


if __name__ == '__main__':
    main()
