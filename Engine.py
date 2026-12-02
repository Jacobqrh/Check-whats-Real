import cv2
import numpy as np
from insightface.app import FaceAnalysis

class FaceVerifier:
    def __init__(self, threshold=0.4):
        self.app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
        self.app.prepare(ctx_id=0, det_size=(640, 640))
        self.threshold = threshold

    def embed(self, image_path):
        img = cv2.imread(image_path)
        faces = self.app.get(img)  # detect + align + embed
        if len(faces) == 0:
            raise ValueError(f"No face found in {image_path}")
        if len(faces) > 1:
            raise ValueError(f"Multiple faces in {image_path}")
        return faces[0].normed_embedding  # already unit length

    def verify(self, img_a, img_b):
        a, b = self.embed(img_a), self.embed(img_b)
        score = float(np.dot(a, b))  # cosine similarity
        return score >= self.threshold, score

if __name__ == "__main__":
    v = FaceVerifier()
    match, score = v.verify("person1.jpg", "person2.jpg")
    print(f"Match: {match} (score {score:.3f})")
