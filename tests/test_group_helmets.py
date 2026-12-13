import unittest

from image_screening import match_group_helmets


class GroupHelmetTests(unittest.TestCase):
    def test_overlapping_people_get_distinct_helmets(self):
        people = [(0, 0, 100, 180), (50, 0, 150, 180)]
        helmets = [(65, 5, 85, 40), (95, 5, 115, 40)]
        self.assertEqual(match_group_helmets(people, helmets), dict(enumerate(helmets)))

    def test_one_helmet_cannot_count_for_two_people(self):
        people = [(0, 0, 100, 180), (45, 0, 145, 180)]
        helmet = (40, 5, 60, 40)
        self.assertEqual(match_group_helmets(people, [helmet]), {0: helmet})

    def test_helmet_near_waist_is_not_assigned(self):
        self.assertEqual(match_group_helmets([(0, 0, 100, 180)], [(35, 100, 65, 130)]), {})
