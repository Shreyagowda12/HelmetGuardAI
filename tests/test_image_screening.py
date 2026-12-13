import unittest
from io import BytesIO
from types import SimpleNamespace

from PIL import Image

import helmet_logic as hl
from image_screening import ImageInputError, decode_image, screen_image


class Boxes(list):
    @property
    def xyxy(self):
        return [SimpleNamespace(tolist=lambda coordinates=coordinates: coordinates) for coordinates, _ in self]

    @property
    def conf(self):
        return [confidence for _, confidence in self]


def detector(*boxes):
    return SimpleNamespace(names={0: "person"}, predict=lambda *a, **kw: [SimpleNamespace(boxes=Boxes(boxes))])


class DecodeTests(unittest.TestCase):
    def test_decode_valid_png(self):
        buffer = BytesIO()
        Image.new("RGB", (16, 16)).save(buffer, format="PNG")
        self.assertEqual(decode_image(buffer.getvalue()).size, (16, 16))

    def test_reject_corrupt_and_unsupported(self):
        with self.assertRaises(ImageInputError):
            decode_image(b"corrupt")
        buffer = BytesIO()
        Image.new("RGB", (16, 16)).save(buffer, format="GIF")
        with self.assertRaises(ImageInputError):
            decode_image(buffer.getvalue())


class ScreeningTests(unittest.TestCase):
    image = Image.new("RGB", (300, 300))
    full_classes = {hl.PROPER, hl.IMPROPER, hl.NO_HELMET}
    clear = ([5, 5, 225, 260], 0.9)

    def test_no_detector_abstains(self):
        result = screen_image(None, self.image, "cpu", self.full_classes)
        self.assertEqual(result["screening"], "UNABLE TO DETERMINE")

    def test_no_person_rejected(self):
        result = screen_image(detector(), self.image, "cpu", self.full_classes)
        self.assertEqual(result["screening"], "INVALID IMAGE")

    def test_group_and_weak_person_abstain(self):
        for boxes in [(self.clear, self.clear), (([0, 0, 30, 30], 0.9),), (([5, 5, 225, 260], 0.4),)]:
            with self.subTest(boxes=boxes):
                result = screen_image(detector(*boxes), self.image, "cpu", self.full_classes)
                self.assertEqual(result["screening"], "UNABLE TO DETERMINE")

    def test_supported_models_can_proceed(self):
        self.assertIsNone(screen_image(detector(self.clear), self.image, "cpu", {hl.PROPER, hl.IMPROPER}))
        self.assertIsNone(screen_image(detector(self.clear), self.image, "cpu", self.full_classes))

    def test_single_person_allows_two_class_fit_without_bypassing_screening(self):
        classes = {hl.PROPER, hl.IMPROPER}
        self.assertIsNone(screen_image(detector(self.clear), self.image, "cpu", classes))
        for boxes in ((), (self.clear, self.clear)):
            with self.subTest(boxes=boxes):
                self.assertIsNotNone(screen_image(detector(*boxes), self.image, "cpu", classes))

    def test_helmet_without_wearer_has_its_own_result(self):
        head_model = SimpleNamespace(helmet_object=lambda image, device: True)
        result = screen_image(detector(), self.image, "cpu", self.full_classes, head_status=head_model)
        self.assertEqual(result["screening"], "HELMET DETECTED")

    def test_group_boxes_are_returned_in_left_to_right_order(self):
        far_right = ([150, 10, 240, 190], 0.8)
        result = screen_image(detector(far_right, self.clear), self.image, "cpu", self.full_classes, allow_group=True)
        self.assertEqual(result["people"], [self.clear[0], far_right[0]])


    def test_recovers_missed_wearer_with_matching_helmet_evidence(self):
        class_candidates = {hl.PROPER, hl.IMPROPER}
        crop = self.image.crop((0, 0, 120, 120))
        person_model = detector()
        person_model.predict = lambda *a, **kw: [
            SimpleNamespace(boxes=Boxes([self.clear] if kw["conf"] == 0.10 else []))
        ]
        head_model = SimpleNamespace(helmet_object=lambda *a: True,
                                     classify=lambda *a: ("helmet", crop, 0.95))
        result = screen_image(person_model, self.image, "cpu", class_candidates, head_status=head_model)
        self.assertEqual(result, {"head_status": "helmet", "crop": crop})

        head_model.classify = lambda *a: ("helmet", crop, 0.50)
        result = screen_image(person_model, self.image, "cpu", class_candidates, head_status=head_model)
        self.assertEqual(result["screening"], "HELMET DETECTED")
