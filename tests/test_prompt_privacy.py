import unittest

from rag.conversation import build_contextualization_messages
from rag.prompt import build_general_messages, build_messages


USN = "4ZZ99EE999"


class PromptPrivacyTests(unittest.TestCase):
    def test_formatted_student_ids_are_redacted_before_generation(self):
        for separator in ("  ", "/", "\u2011", " - ", "\u00a0"):
            with self.subTest(separator=separator):
                identifier = separator.join(("4ZZ", "99", "CS", "001"))
                messages = build_general_messages(f"Please check {identifier}")
                self.assertIn("[student identifier omitted]", messages[-1]["content"])
                self.assertNotIn("4ZZ", str(messages))

    def test_personal_contacts_and_other_branches_are_removed_from_every_user_turn(self):
        private = "4zz-99-cs-001, +91 91234 56789, student@example.test"
        history = [{"role": "user", "content": private}]
        question = f"How can I contact them? {private}"
        for messages in (
            build_contextualization_messages(question, history),
            build_general_messages(question, history, interpreted_question=private),
            build_messages(question, [], history, interpreted_question=private),
        ):
            serialized = "\n".join(item["content"] for item in messages)
            for fragment in ("4zz", "91234", "student@example.test"):
                self.assertNotIn(fragment, serialized)
        self.assertEqual(history[0]["content"], private)

    def test_usn_is_removed_from_context_and_history(self):
        chunk = {
            "id": "placement",
            "title": "Placement record",
            "category": "neobyte_eee_placement",
            "source": "user-supplied poster",
            "content": f"Demo Member 4 was selected at Texas Instruments. USN: {USN}.",
        }
        messages = build_messages(
            "Tell me about Demo Member 4's placement.",
            [chunk],
            history=[{"role": "assistant", "content": f"His USN is {USN}."}],
        )
        serialized = "\n".join(message["content"] for message in messages)
        self.assertNotIn(USN, serialized)
        self.assertIn("[student identifier omitted]", serialized)

    def test_explicit_usn_question_cannot_release_the_identifier_to_a_provider(self):
        chunk = {
            "id": "creator",
            "title": "NeoByte creator",
            "category": "neobyte_creator",
            "source": "user-supplied project record",
            "content": f"Demo Member 4 is a NeoByte creator. USN: {USN}.",
        }
        messages = build_messages("What is Demo Member 4's USN?", [chunk])
        serialized = "\n".join(message["content"] for message in messages)
        self.assertNotIn(USN, serialized)

    def test_general_follow_up_history_also_redacts_unrequested_usns(self):
        messages = build_general_messages(
            "Tell me more about the placement.",
            [{"role": "assistant", "content": f"The student's USN is {USN}."}],
        )
        serialized = "\n".join(message["content"] for message in messages)
        self.assertNotIn(USN, serialized)

    def test_contact_details_are_minimized_unless_the_user_asks_for_them(self):
        chunk = {
            "id": "admissions-contact",
            "title": "Admissions contact details",
            "category": "admissions",
            "source": "official JNNCE page",
            "content": "Call 9123456789 or 080-00000000, or email admissions@example.edu.",
        }
        ordinary = build_messages("What programmes are offered?", [chunk])
        ordinary_text = "\n".join(message["content"] for message in ordinary)
        self.assertNotIn("9123456789", ordinary_text)
        self.assertNotIn("080-00000000", ordinary_text)
        self.assertNotIn("admissions@example.edu", ordinary_text)
        self.assertIn("[contact number omitted]", ordinary_text)
        self.assertIn("[contact email omitted]", ordinary_text)

        requested = build_messages("What is the admissions phone number and email?", [chunk])
        requested_text = "\n".join(message["content"] for message in requested)
        self.assertIn("9123456789", requested_text)
        self.assertIn("080-00000000", requested_text)
        self.assertIn("admissions@example.edu", requested_text)


if __name__ == "__main__":
    unittest.main()
