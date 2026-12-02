from dataclasses import dataclass
import cv2
import numpy as np
from insightface.app import FaceAnalysis

class FaceError(ValueError):
    pass

@dataclass
class FaceResult:
    embedding: np.ndarray
    yaw: float

class FaceEngine:
    MIN_DET_SCORE = 0.7
    MIN_FACE_PX = 80
    MIN_SHARPNESS = 40.0

    def __init__(self):
        self.app = FaceAnalysis(name='buffalo_l', providers=['CPUExecutionProvider'])
        self.app.prepare(ctx_id=-1, det_size=(640, 640))

    def analyze(self, image_bytes: bytes) -> FaceResult:
        img = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise FaceError("Couldn't read that image.")
        faces = self.app.get(img)
        if not faces:
            raise FaceError('No face found. Face the camera in good light.')
        if len(faces) > 1:
            raise FaceError('More than one face in the frame.')
        face = faces[0]
        if face.det_score < self.MIN_DET_SCORE:
            raise FaceError("Face isn't clear enough. Try better lighting.")
        x1, y1, x2, y2 = [int(v) for v in face.bbox]
        if x2 - x1 < self.MIN_FACE_PX:
            raise FaceError('Move closer to the camera.')
        h, w = img.shape[:2]
        crop = img[max(y1, 0):min(y2, h), max(x1, 0):min(x2, w)]
        if crop.size == 0:
            raise FaceError('Face is cut off. Center it in the frame.')
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        if cv2.Laplacian(gray, cv2.CV_64F).var() < self.MIN_SHARPNESS:
            raise FaceError('Image is blurry. Hold still.')
        pose = getattr(face, 'pose', None)
        if pose is None:
            raise FaceError("Couldn't estimate head pose.")
        return FaceResult(embedding=face.normed_embedding, yaw=float(pose[1]))
