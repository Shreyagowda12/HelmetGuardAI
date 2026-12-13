"""Helmet presence checks on an individual person's upper body."""
from pathlib import Path

import torch
from PIL import ImageOps
from torchvision.models import ResNet18_Weights, resnet18
from image_screening import match_group_helmets
from ultralytics import YOLO


class HeadStatus:
    def __init__(self, directory: Path):
        self.detector = YOLO(directory / "head-status.pt")
        weights = ResNet18_Weights.DEFAULT
        self.context = resnet18()
        self.context.load_state_dict(torch.load(directory / "helmet-context.pth", map_location="cpu", weights_only=True))
        self.context.eval()
        self.transform = weights.transforms()
        self.helmet_index = weights.meta["categories"].index("crash helmet")

    @torch.inference_mode()
    def helmet_object(self, image, device):
        boxes = self.detector.predict(image, device=device, verbose=False, conf=0.60)[0].boxes
        if any(self.detector.names[int(box.cls.item())] == "helmet" for box in boxes):
            return True
        views = (image, ImageOps.pad(image, (224, 224), color=(124, 116, 104)))
        return self._helmet_score(views, threshold=0.45) is not None

    def _helmet_score(self, views, threshold):
        batch = torch.stack([self.transform(view) for view in views])
        scores = self.context(batch).softmax(dim=1)
        matches = [
            float(row[self.helmet_index]) for row in scores
            if row.argmax().item() == self.helmet_index and row[self.helmet_index].item() >= threshold
        ]
        return max(matches, default=None)

    def group_helmets(self, image, people, device):
        """Match each visible helmet to at most one person's upper body."""
        boxes = self.detector.predict(image, device=device, verbose=False, conf=0.60)[0].boxes
        helmets = [
            tuple(box.xyxy[0].tolist())
            for box in boxes
            if self.detector.names[int(box.cls.item())] == "helmet"
        ]
        return match_group_helmets(people, helmets)


    @torch.inference_mode()
    def classify(self, image, bounds, device):
        left, top, right, bottom = bounds
        region = image.crop((left, top, right, top + (bottom - top) * 0.65))
        detections = self.detector.predict(image, device=device, verbose=False, conf=0.45)[0].boxes
        heads = []
        for box in detections:
            name = self.detector.names[int(box.cls.item())]
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            if name in {"head", "helmet"} and left <= (x1+x2)/2 <= right and top <= (y1+y2)/2 <= top+(bottom-top)*0.65:
                heads.append((name, float(box.conf.item()), (x1,y1,x2,y2)))
        if len(heads) == 1:
            name, score, box = heads[0]
            if score >= 0.60:
                if name == "head":
                    return "bare", None, score
                x1,y1,x2,y2 = box
                pad = 0.25 * max(x2-x1,y2-y1)
                return "helmet", image.crop((max(0,x1-pad),max(0,y1-pad),min(image.width,x2+pad),min(image.height,y2+pad))), score
        if heads:
            return "unknown", None, None
        # A padded view preserves edge details on narrow and off-center photos.
        padded = ImageOps.pad(region, (224, 224), color=(124, 116, 104))
        score = self._helmet_score((region, image, padded), threshold=0.20)
        if score is not None:
            return "helmet", region, score
        return "unknown", None, None
