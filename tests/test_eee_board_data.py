"""Integrity checks for the dated EEE department-board dataset."""

from __future__ import annotations

import json
import re
import unittest
from pathlib import Path


DATA_FILE = Path(__file__).resolve().parents[1] / "scraper" / "curated_eee_department_board.json"


def normalized_name(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", value.lower())


class EEEBoardDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = json.loads(DATA_FILE.read_text(encoding="utf-8"))
        cls.by_id = {record["id"]: record for record in cls.records}

    def test_record_schema_date_and_unique_ids(self):
        self.assertEqual(len(self.records), len(self.by_id))
        self.assertTrue(all(record["department"] == "EEE" for record in self.records))
        self.assertTrue(all(record["source_type"] == "curated_department_board" for record in self.records))
        self.assertTrue(all(record["data_as_of"] == "2026-04-01" for record in self.records))
        self.assertTrue(all("user" in record["provenance"] for record in self.records))
        self.assertTrue(all(".." not in record["content"] for record in self.records))

    def test_department_profile_and_hod(self):
        profile = self.by_id["eee_board_2026_established"]
        self.assertEqual(profile["year_of_establishment"], 1980)
        self.assertEqual(profile["sanctioned_intake"], 60)
        self.assertEqual(profile["hod_person_name"], "Dr. H.B. Suresh")
        hod = self.by_id["eee_board_2026_hod"]
        self.assertEqual(hod["person_name"], "Dr. H.B. Suresh")
        self.assertEqual(hod["qualification"], "M.E., Ph.D.")
        self.assertEqual(hod["designation"], "Professor & Head")
        self.assertTrue(hod["is_hod"])

    def test_complete_people_rosters_without_duplicate_people(self):
        expected = {
            "faculty": {
                "Dr. H.B. Suresh", "Dr. A.H. Thejaswi", "Ms. Shailashree K.",
                "Mr. N.G. Ajjanna", "Ms. K.T. Soumya",
                "Dr. K.B. Veeresha", "Ms. M.G. Manjula", "Ms. M.R. Supritha",
                "Mr. Vidyashankar. M.", "Ms. Padmashree H.R.", "Mr. Chandan K.R.",
            },
            "technical_staff": {
                "Mr. Chandrashekhara S.", "Mr. Shambuling S.J.", "Mr. Sreekanth P.R.",
                "Mr. Rajath L.", "Mr. Vinay Varma S.K.", "Mr. Ramesh B.",
            },
            "supporting_staff": {
                "Mr. K. Hanumanthappa", "Mr. Pawan Kumar", "Mr. Rushvanth H. Kambli",
            },
        }
        exact_details = {
            "Dr. H.B. Suresh": ("M.E., Ph.D.", "Professor & Head"),
            "Dr. A.H. Thejaswi": ("M.Tech., Ph.D.", "Professor"),
            "Ms. Shailashree K.": ("M.Tech. (L S & E)", "Assoc. Professor"),
            "Mr. N.G. Ajjanna": ("M.Tech. (Energy Sys), (Ph.D.)", "Asst. Professor"),
            "Ms. K.T. Soumya": ("M.Tech. (C S & E), (Ph.D.)", "Asst. Professor"),
            "Dr. K.B. Veeresha": ("M.Tech., Ph.D.", "Asst. Professor"),
            "Ms. M.G. Manjula": ("M.E. (C S & E), (Ph.D.)", "Asst. Professor"),
            "Ms. M.R. Supritha": ("M.Tech. (VLSI & ES), (Ph.D.)", "Asst. Professor"),
            "Mr. Vidyashankar. M.": ("M.Tech. (Power Elecs.)", "Asst. Professor"),
            "Ms. Padmashree H.R.": ("M.Tech. (Power Elecs.), (Ph.D.)", "Asst. Professor"),
            "Mr. Chandan K.R.": ("M.Tech. (Power Sys. Engg.)", "Asst. Professor"),
            "Mr. Chandrashekhara S.": ("D.E.E.", "Foreman (Sel. Grade)"),
            "Mr. Shambuling S.J.": ("D.&C.E.", "Instructor"),
            "Mr. Sreekanth P.R.": ("J.O.C.", "Instructor (Jr. Scale)"),
            "Mr. Rajath L.": ("D.E.&C.E.", "Asst. Instructor"),
            "Mr. Vinay Varma S.K.": ("I.T.I.", "Mechanic"),
            "Mr. Ramesh B.": ("I.T.I.", "Mechanic"),
            "Mr. K. Hanumanthappa": (None, "Attender (Sel. Grade)"),
            "Mr. Pawan Kumar": ("I.T.I.", "C.M.S."),
            "Mr. Rushvanth H. Kambli": ("I.T.I.", "C.M.S."),
        }
        for group, names in expected.items():
            with self.subTest(group=group):
                people = [record for record in self.records if record.get("staff_group") == group]
                actual_names = [record["person_name"] for record in people]
                self.assertEqual(set(actual_names), names)
                self.assertEqual(len(actual_names), len(set(map(normalized_name, actual_names))))
                self.assertTrue(all("designation" in record for record in people))
                self.assertTrue(all("qualification" in record for record in people))
                for record in people:
                    self.assertEqual(
                        (record["qualification"], record["designation"]),
                        exact_details[record["person_name"]],
                    )

    def test_strength_tables_and_equipment(self):
        faculty = [record for record in self.records if record.get("staff_group") == "faculty"]
        designations = [record["designation"] for record in faculty]
        calculated = {
            "Professors": sum(value in {"Professor", "Professor & Head"} for value in designations),
            "Assoc. Professors": sum(value in {"Assoc. Professor", "Associate Professor"} for value in designations),
            "Asst. Professors": sum(value in {"Asst. Professor", "Assistant Professor"} for value in designations),
        }
        strength_record = self.by_id["eee_board_2026_faculty_strength"]
        self.assertEqual(
            strength_record["faculty_strength"],
            calculated,
        )
        self.assertEqual(calculated, {"Professors": 2, "Assoc. Professors": 1, "Asst. Professors": 8})
        self.assertEqual(sum(calculated.values()), len(faculty))
        self.assertEqual(sum(calculated.values()), 11)
        self.assertIn("Total faculty 11", strength_record["content"])
        self.assertEqual(strength_record["updated_at"], "2026-10-27")
        self.assertEqual(
            self.by_id["eee_board_2026_technical_staff_strength"]["technical_staff_strength"],
            {"Foreman": 1, "Instructors": 2, "Asst. Instructors": 1, "Mechanics": 2},
        )
        self.assertEqual(
            self.by_id["eee_board_2026_technical_staff_strength"]["supporting_staff_strength"],
            3,
        )
        self.assertEqual(
            self.by_id["eee_board_2026_student_strength"]["student_strength"],
            {
                "I Year": {"boys": 31, "girls": 32, "total": 63},
                "II Year": {"boys": 24, "girls": 30, "total": 54},
                "III Year": {"boys": 38, "girls": 31, "total": 69},
                "IV Year": {"boys": 37, "girls": 26, "total": 63},
                "Total Strength": {"boys": 130, "girls": 119, "total": 249},
            },
        )
        self.assertEqual(
            [(item["name"], item["display_count"]) for item in self.by_id["eee_board_2026_e_facilities"]["e_facilities"]],
            [("Computers", "61"), ("Laptops", "04"), ("Laser Printers", "04"),
             ("Colour Printers", "01"), ("LCD Projectors", "06")],
        )

    def test_all_board_categories_and_blank_placement_values(self):
        self.assertEqual(len(self.by_id["eee_board_2026_laboratories"]["laboratories"]), 8)
        self.assertEqual(len(self.by_id["eee_board_2026_laboratories"]["simulation_lab_computer_centre"]), 7)
        self.assertEqual(self.by_id["eee_board_2026_research_centre"]["research"], {
            "Ph.D.s Awarded": 6, "M.Sc. (Engg.) Awarded": 1, "Ph.D. Pursuing": 4,
        })
        self.assertEqual(self.by_id["eee_board_2026_workshops"]["workshops"], {
            "ISTE-STTP conducted": 5, "ATAL FDP conducted": 2,
        })
        self.assertEqual(self.by_id["eee_board_2026_student_forums"]["student_forums"], [
            "POWERTRON Association", "IEEE-PES",
        ])
        self.assertEqual(self.by_id["eee_board_2026_placements"]["placements"], {
            "2017-18": 23, "2018-19": 22, "2019-20": 16, "2020-21": 39,
            "2021-22": 34, "2022-23": 29, "2023-24": None, "2024-25": None,
        })
        self.assertEqual(self.by_id["eee_board_2026_software"]["software"], [
            "Mi power", "PSCAD", "ETAP", "CAED", "MATLAB", "PSPICE",
        ])
        self.assertEqual(self.by_id["eee_board_2026_mou"]["display_mou_count"], "05")
        self.assertEqual(self.by_id["eee_board_2026_books"]["display_books_published"], "01")
        self.assertEqual(self.by_id["eee_board_2026_library"]["library"]["total_books"], 2500)
        self.assertEqual(self.by_id["eee_board_2026_journal_papers"]["journal_papers"], {
            "National": 10, "International": 40,
        })
        self.assertEqual([grant["amount_lakhs"] for grant in self.by_id["eee_board_2026_grants"]["grants"]], [
            "5.00", "3.85", "62.08",
        ])
        self.assertEqual(self.by_id["eee_board_2026_services"]["services"], [
            "Consultancy", "Campus Electrical Maintenance",
            "400kW Roof Top Solar PV System Maintenance",
        ])
        placements = self.by_id["eee_board_2026_placements"]
        self.assertIn("no values are provided", placements["content"])


if __name__ == "__main__":
    unittest.main()
