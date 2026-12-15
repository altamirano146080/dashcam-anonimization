"""Face whitelist: exclude a specific person from anonymization using face embeddings."""

from pathlib import Path
from typing import Optional
import numpy as np


class FaceWhitelist:
    """Compare detected face crops against a reference photo using DeepFace embeddings."""

    def __init__(
        self,
        reference_image_path: str,
        model_name: str = "ArcFace",
        threshold: float = 0.68,
    ) -> None:
        from deepface import DeepFace

        self._deepface = DeepFace
        self.model_name = model_name
        self.threshold = threshold
        self.ref_embedding = self._extract_embedding(reference_image_path)

    def _extract_embedding(self, img_or_path) -> Optional[np.ndarray]:
        try:
            reps = self._deepface.represent(
                img_path=img_or_path,
                model_name=self.model_name,
                enforce_detection=False,
            )
            if not reps:
                return None
            emb = np.array(reps[0]["embedding"], dtype=np.float32)
            norm = np.linalg.norm(emb)
            return emb / norm if norm > 0 else None
        except Exception:
            return None

    def is_whitelisted(self, face_crop_bgr: np.ndarray) -> bool:
        """Return True if the face crop matches the reference person."""
        if self.ref_embedding is None or face_crop_bgr.size == 0:
            return False
        emb = self._extract_embedding(face_crop_bgr)
        if emb is None:
            return False
        cosine_dist = 1.0 - float(np.dot(self.ref_embedding, emb))
        return cosine_dist <= self.threshold

