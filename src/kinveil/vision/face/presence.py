from __future__ import annotations

from dataclasses import dataclass, field
from threading import RLock
from time import monotonic
from uuid import uuid4

import numpy as np

from .backend import FaceBackend, normalize
from .models import DetectedFace, FaceBox, Person, TrackSnapshot
from .recognizer import FaceRecognizer
from .store import FaceStore


@dataclass(frozen=True)
class PresencePermissions:
    camera_allowed: bool
    transient_processing_allowed: bool


@dataclass
class _Track:
    id: str
    visitor_number: int
    box: FaceBox
    last_seen: float
    person_id: str | None = None
    visitor_id: str | None = None
    label: str = ""
    identity_confidence: float = 0.0
    observations: int = 0
    embeddings: list[np.ndarray] = field(default_factory=list)
    pose_labels: list[str] = field(default_factory=list)
    quality_scores: list[float] = field(default_factory=list)
    landmarks: tuple[tuple[float, float], ...] | None = None

    @property
    def centroid(self) -> np.ndarray:
        return normalize(np.mean(np.vstack(self.embeddings), axis=0))


class PresenceEngine:
    """Resolve faces while keeping a bounded on-disk cache of unknown visitors."""

    def __init__(
        self,
        backend: FaceBackend,
        store: FaceStore,
        permissions: PresencePermissions,
        *,
        identity_threshold: float = 0.48,
        identity_margin: float = 0.06,
        track_threshold: float = 0.72,
        track_ttl_seconds: float = 8.0,
        max_transient_samples: int = 12,
        max_transient_visitors: int = 10,
        max_persistent_samples: int = 24,
        max_samples_per_pose: int = 8,
        template_update_threshold: float = 0.60,
        min_detection_score: float = 0.70,
        min_face_size: int = 80,
    ) -> None:
        if not permissions.camera_allowed:
            raise PermissionError("camera permission is required")
        if not permissions.transient_processing_allowed:
            raise PermissionError("transient face processing permission is required")
        self.backend = backend
        self.store = store
        self.recognizer = FaceRecognizer(store, identity_threshold, identity_margin)
        self.track_threshold = track_threshold
        self.track_ttl_seconds = track_ttl_seconds
        self.max_transient_samples = max_transient_samples
        self.max_transient_visitors = max_transient_visitors
        self.max_persistent_samples = max_persistent_samples
        self.max_samples_per_pose = max_samples_per_pose
        self.template_update_threshold = template_update_threshold
        self.min_detection_score = min_detection_score
        self.min_face_size = min_face_size
        self._tracks: dict[str, _Track] = {}
        self._lock = RLock()

    def process_frame(
        self, frame: np.ndarray, *, observed_at: float | None = None
    ) -> tuple[TrackSnapshot, ...]:
        with self._lock:
            now = monotonic() if observed_at is None else observed_at
            self._expire_tracks(now)
            faces = tuple(
                face
                for face in self.backend.detect_and_embed(frame)
                if face.detection_score >= self.min_detection_score
                and min(face.box.width, face.box.height) >= self.min_face_size
            )
            assigned: set[str] = set()
            snapshots: list[TrackSnapshot] = []
            for face in faces:
                track = self._resolve_face(face, now, assigned)
                assigned.add(track.id)
                snapshots.append(self._snapshot(track))
            return tuple(snapshots)

    def active_tracks(self) -> tuple[TrackSnapshot, ...]:
        with self._lock:
            return tuple(self._snapshot(track) for track in self._tracks.values())

    def persist_track(
        self,
        track_id: str,
        *,
        biometric_consent: bool,
        display_name: str | None = None,
    ) -> Person:
        with self._lock:
            if not biometric_consent:
                raise ValueError("explicit biometric consent is required")
            track = self._require_track(track_id)
            if track.person_id:
                person = self.store.get_person(track.person_id)
                if display_name:
                    person = self.store.set_display_name(person.id, display_name)
                return person
            if not track.embeddings:
                raise ValueError("track has no usable face samples")
            person = self.store.create_person(display_name, consent=True)
            for embedding, pose_label, quality_score in zip(
                track.embeddings,
                track.pose_labels,
                track.quality_scores,
                strict=True,
            ):
                self.store.maintain_embedding_pool(
                    person.id,
                    embedding,
                    pose_label=pose_label,
                    quality_score=quality_score,
                    max_samples=self.max_persistent_samples,
                    max_samples_per_pose=self.max_samples_per_pose,
                )
            if track.visitor_id:
                self.store.delete_transient_visitor(track.visitor_id)
            track.person_id = person.id
            track.visitor_id = None
            track.label = person.name
            track.identity_confidence = 1.0
            return self.store.get_person(person.id)

    def persist_visitor(
        self,
        visitor_id: str,
        *,
        biometric_consent: bool,
        display_name: str | None = None,
    ) -> Person:
        """Promote the currently visible transient visitor after confirmation."""
        with self._lock:
            track = next(
                (item for item in self._tracks.values() if item.visitor_id == visitor_id),
                None,
            )
            if track is None:
                raise KeyError("the visitor is no longer visible; ask them to face the camera")
            return self.persist_track(
                track.id,
                biometric_consent=biometric_consent,
                display_name=display_name,
            )

    def confirm_display_name(
        self, person_id: str, display_name: str, *, confirmed: bool
    ) -> Person:
        with self._lock:
            if not confirmed:
                raise ValueError("a conversational name must be confirmed before saving")
            person = self.store.set_display_name(person_id, display_name)
            for track in self._tracks.values():
                if track.person_id == person_id:
                    track.label = person.name
            return person

    def forget_track(self, track_id: str) -> None:
        with self._lock:
            self._tracks.pop(track_id, None)

    def _resolve_face(
        self, face: DetectedFace, now: float, assigned: set[str]
    ) -> _Track:
        embedding = normalize(face.embedding)
        match = self.recognizer.match(embedding)
        if match.accepted and match.person_id:
            track = next(
                (
                    item
                    for item in self._tracks.values()
                    if item.person_id == match.person_id and item.id not in assigned
                ),
                None,
            )
            if track is None:
                track = self._new_track(face.box, now)
            track.person_id = match.person_id
            track.label = match.name or track.label
            track.identity_confidence = match.similarity
            if (
                match.similarity >= self.template_update_threshold
                and face.detection_score >= 0.85
            ):
                self.store.maintain_embedding_pool(
                    match.person_id,
                    embedding,
                    pose_label=face.pose_label,
                    quality_score=face.detection_score,
                    max_samples=self.max_persistent_samples,
                    max_samples_per_pose=self.max_samples_per_pose,
                )
        else:
            track = self._closest_transient_track(embedding, assigned)
            if track is None:
                occupied_visitors = {
                    item.visitor_id
                    for item in self._tracks.values()
                    if item.id in assigned and item.visitor_id is not None
                }
                visitor = self._match_cached_visitor(embedding, occupied_visitors)
                if visitor is not None:
                    visitor_id, alias, similarity = visitor
                    track = self._new_track(
                        face.box,
                        now,
                        visitor_id=visitor_id,
                        label=alias,
                    )
                    track.identity_confidence = similarity
                    self.store.mark_transient_reappearance(visitor_id)
                else:
                    protected = frozenset(
                        item.visitor_id
                        for item in self._tracks.values()
                        if item.visitor_id is not None
                    )
                    cached = self.store.create_transient_visitor(
                        embedding,
                        quality_score=face.detection_score,
                        maximum_visitors=self.max_transient_visitors,
                        protected_ids=protected,
                    )
                    track = self._new_track(
                        face.box,
                        now,
                        visitor_id=cached.id,
                        label=cached.local_alias,
                    )
            track.identity_confidence = max(
                track.identity_confidence, max(0.0, match.similarity)
            )
        track.box = face.box
        track.landmarks = face.landmarks
        track.last_seen = now
        track.observations += 1
        self._add_sample(track, embedding, face.pose_label, face.detection_score)
        if track.visitor_id:
            self.store.add_transient_embedding(
                track.visitor_id,
                embedding,
                quality_score=face.detection_score,
                max_samples=min(self.max_transient_samples, 8),
            )
        return track

    def _closest_transient_track(
        self, embedding: np.ndarray, assigned: set[str]
    ) -> _Track | None:
        candidates = [
            (float(track.centroid @ embedding), track)
            for track in self._tracks.values()
            if track.person_id is None and track.id not in assigned and track.embeddings
        ]
        if not candidates:
            return None
        score, track = max(candidates, key=lambda item: item[0])
        return track if score >= self.track_threshold else None

    def _match_cached_visitor(
        self, embedding: np.ndarray, occupied_visitors: set[str]
    ) -> tuple[str, str, float] | None:
        grouped: dict[tuple[str, str], list[np.ndarray]] = {}
        for visitor_id, alias, vector in self.store.transient_embeddings():
            if visitor_id not in occupied_visitors and vector.shape == embedding.shape:
                grouped.setdefault((visitor_id, alias), []).append(vector)
        scores = sorted(
            (
                (float(np.max(np.vstack(vectors) @ embedding)), visitor_id, alias)
                for (visitor_id, alias), vectors in grouped.items()
            ),
            reverse=True,
        )
        if not scores or scores[0][0] < self.track_threshold:
            return None
        if len(scores) > 1 and scores[0][0] - scores[1][0] < 0.04:
            return None
        similarity, visitor_id, alias = scores[0]
        return visitor_id, alias, similarity

    def _new_track(
        self,
        box: FaceBox,
        now: float,
        *,
        visitor_id: str | None = None,
        label: str = "",
    ) -> _Track:
        track = _Track(
            id=str(uuid4()),
            visitor_number=0,
            box=box,
            last_seen=now,
            visitor_id=visitor_id,
            label=label,
        )
        self._tracks[track.id] = track
        return track

    def _add_sample(
        self,
        track: _Track,
        embedding: np.ndarray,
        pose_label: str,
        quality_score: float,
    ) -> None:
        if track.embeddings and float(track.centroid @ embedding) > 0.995:
            return
        track.embeddings.append(embedding)
        track.pose_labels.append(pose_label)
        track.quality_scores.append(quality_score)
        if len(track.embeddings) > self.max_transient_samples:
            track.embeddings.pop(0)
            track.pose_labels.pop(0)
            track.quality_scores.pop(0)

    def _expire_tracks(self, now: float) -> None:
        stale = [
            track_id
            for track_id, track in self._tracks.items()
            if now - track.last_seen > self.track_ttl_seconds
        ]
        for track_id in stale:
            del self._tracks[track_id]

    def _require_track(self, track_id: str) -> _Track:
        try:
            return self._tracks[track_id]
        except KeyError as exc:
            raise KeyError(f"unknown or expired track: {track_id}") from exc

    @staticmethod
    def _snapshot(track: _Track) -> TrackSnapshot:
        return TrackSnapshot(
            track_id=track.id,
            person_id=track.person_id,
            label=track.label,
            box=track.box,
            identity_confidence=track.identity_confidence,
            persistent=track.person_id is not None,
            last_seen=track.last_seen,
            observations=track.observations,
            landmarks=track.landmarks,
            subject_ref=(
                f"person:{track.person_id}"
                if track.person_id
                else f"visitor:{track.visitor_id}"
                if track.visitor_id
                else None
            ),
        )
