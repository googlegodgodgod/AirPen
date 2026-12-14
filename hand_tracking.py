"""Measure pinch and stabilize pen motion from MediaPipe hand landmarks."""

from collections import deque
from dataclasses import dataclass
import json
from math import expm1, tau
from uuid import uuid4

import numpy as np


# Measure the visible gap in units of the final finger segments, near the contact point.
CONTACT_PRESS_LIMIT = 0.78
CONTACT_RELEASE_LIMIT = 1.05


@dataclass(frozen=True)
class HandPose:
    tip: np.ndarray
    contact: np.ndarray
    palm: np.ndarray
    gap: float
    contact_gap: float


def palm_size(points):
    return max(np.linalg.norm(points[0] - points[9]),
               np.linalg.norm(points[5] - points[17]))


def measure_hand(landmarks, world_landmarks, width, height):
    image = np.array([(p.x, p.y, p.z) for p in landmarks])
    if image.shape != (21, 3) or not np.isfinite(image).all():
        return None

    projected = image[:, :2] * (width, height)
    projected_size = palm_size(projected)
    if projected_size < 0.025 * min(width, height):
        return None
    tip_distance = np.linalg.norm(projected[4] - projected[8])
    thumb_segment = np.linalg.norm(projected[4] - projected[3])
    index_segment = np.linalg.norm(projected[8] - projected[7])
    finger_size = max((thumb_segment + index_segment) / 2, projected_size * 0.07)

    spatial = image * (width, height, width)
    if world_landmarks is not None:
        world = np.array([(p.x, p.y, p.z) for p in world_landmarks])
        if world.shape == image.shape and np.isfinite(world).all() and palm_size(world) > 1e-6:
            spatial = world
    spatial_gap = np.linalg.norm(spatial[4] - spatial[8]) / palm_size(spatial)
    # Two fingers crossing in the image can still be far apart in depth.
    gap = max(tip_distance / projected_size, spatial_gap)
    contact = (image[4, :2] + image[8, :2]) / 2
    palm = image[[0, 5, 9, 13, 17], :2].mean(axis=0)
    return HandPose(image[8, :2], contact, palm, gap, tip_distance / finger_size)


@dataclass(frozen=True)
class PinchThresholds:
    press: float = 0.40
    release: float = 0.54

    @classmethod
    def load(cls, path):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            press, release = data["press"], data["release"]
            if 0 < press < release < 2 and release - press >= 0.035:
                return cls(press, release)
        except (OSError, ValueError, TypeError, KeyError):
            pass
        return cls()

    def save(self, path):
        temporary = path.with_name(f"{path.name}.{uuid4().hex}.tmp")
        try:
            data = {"press": self.press, "release": self.release}
            temporary.write_text(json.dumps(data), encoding="utf-8")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


class PinchCalibration:
    TIMEOUT = 20.0
    MIN_SEPARATION = 0.14

    def __init__(self, now):
        self.deadline = now + self.TIMEOUT
        self.open_gap = None
        self.samples = deque()

    @property
    def instruction(self):
        if self.open_gap is None:
            return "校准 1/2 · 自然分开拇指和食指，保持不动"
        return "校准 2/2 · 轻碰拇指和食指指尖，保持不动"

    def sample(self, pose, now):
        eligible = False
        if pose is not None and self.open_gap is None:
            eligible = pose.contact_gap >= CONTACT_RELEASE_LIMIT and 0.20 <= pose.gap <= 1.8
        elif pose is not None:
            eligible = (pose.contact_gap <= CONTACT_PRESS_LIMIT and
                        pose.gap <= self.open_gap - self.MIN_SEPARATION)
        if not eligible:
            self.samples.clear()
            return None

        self.samples.append((now, pose.gap))
        while now - self.samples[0][0] > 0.7:
            self.samples.popleft()
        if len(self.samples) < 5 or now - self.samples[0][0] < 0.42:
            return None

        lower, upper = np.quantile([value for _, value in self.samples], [0.2, 0.8])
        if upper - lower > 0.09:
            return None
        self.samples.clear()
        if self.open_gap is None:
            self.open_gap = lower
            return None

        separation = self.open_gap - upper
        return PinchThresholds(float(upper + 0.30 * separation),
                               float(upper + 0.65 * separation))


class HandPen:
    PRESS_TIME = 0.055
    RELEASE_TIME = 0.035
    LOST_TIMEOUT = 0.12

    def __init__(self, size, thresholds):
        self.extent = np.asarray(size, dtype=float) - 1
        self.thresholds = thresholds
        self.reset()

    def reset(self):
        self.cursor = None
        self.down = False
        self.armed = False
        self._pending_since = None
        self._last_seen = None
        self._last_palm = None
        self._last_contact = None
        self._last_target = None
        self._velocity = np.zeros(2)
        self._missing = False

    def _lose_hand(self, now):
        self._pending_since = None
        self._missing = True
        if self._last_seen is not None and now - self._last_seen >= self.LOST_TIMEOUT:
            self.reset()

    def _confirmed(self, now, duration):
        if self._pending_since is None:
            self._pending_since = now
            return False
        return now - self._pending_since >= duration

    def update(self, pose, now):
        """Update the cursor and report whether this frame should add ink."""
        if pose is None:
            self._lose_hand(now)
            return False

        tip = pose.tip * self.extent
        contact = pose.contact * self.extent
        palm = pose.palm * self.extent
        released = (pose.contact_gap >= CONTACT_RELEASE_LIMIT or
                    pose.gap >= self.thresholds.release)
        elapsed = 0 if self._last_seen is None else now - self._last_seen
        if self._last_palm is not None:
            jump = np.linalg.norm(palm - self._last_palm)
            if self.down and not released:
                jump = max(jump, np.linalg.norm(contact - self._last_contact))
            if elapsed >= 0.25 or (self._missing and
                                   (elapsed >= self.LOST_TIMEOUT or jump > 24)):
                self.reset()
            elif self.down and jump > max(40, 1000 * elapsed):
                self._lose_hand(now)
                return False

        self._last_palm = palm
        self._last_contact = contact
        self._last_seen = now
        self._missing = False
        if not self.armed:
            self.armed = released and self._confirmed(now, self.RELEASE_TIME)
            if not released or self.armed:
                self._pending_since = None
            self._move_cursor(tip, elapsed)
            return False

        touching = (pose.contact_gap <= CONTACT_PRESS_LIMIT and
                    pose.gap <= self.thresholds.press)
        if not self.down and touching:
            if self._confirmed(now, self.PRESS_TIME):
                self.down = True
                self._pending_since = None
                self.cursor = np.clip(contact, 0, self.extent)
                self._last_target = self.cursor.copy()
                self._velocity.fill(0)
            return self.down

        if self.down and released:
            if self._confirmed(now, self.RELEASE_TIME):
                self.down = False
                self._pending_since = None
            return False

        self._pending_since = None
        self._move_cursor(contact if self.down else tip, elapsed)
        return self.down

    def _move_cursor(self, target, elapsed):
        target = np.clip(target, 0, self.extent)
        if self.cursor is None:
            self.cursor = target.copy()
            self._last_target = target
            return

        # Speed-adaptive filtering (1 Euro filter). Stay steadier at low speed.
        elapsed = max(elapsed, 0.001)
        velocity = (target - self._last_target) / elapsed
        self._last_target = target
        self._velocity += -expm1(-tau * 2 * elapsed) * (velocity - self._velocity)
        min_cutoff = 1.6 if self.down else 2.8
        cutoff = min_cutoff + 0.018 * np.linalg.norm(self._velocity)
        movement = -expm1(-tau * cutoff * elapsed) * (target - self.cursor)
        if np.linalg.norm(movement) >= 0.9:
            self.cursor += movement
