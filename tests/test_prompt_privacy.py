import unittest

from rag.prompt import build_general_messages, build_messages


USN = "4JN23EE058"


class PromptPrivacyTests(unittest.TestCase):
    def test_usn_is_removed_from_context_and_history_unless_requested(self):
        chunk = {
            "id": "placement",
            "title": "Placement record",
            "category": "neobyte_eee_placement",
            "source": "user-supplied poster",
            "content": f"Syed Sahil N was selected at Texas Instruments. USN: {USN}.",
        }
        messages = build_messages(
            "Tell me about Syed Sahil N's placement.",
            [chunk],
            history=[{"role": "assistant", "content": f"His USN is {USN}."}],
        )
        serialized = "\n".join(message["content"] for message in messages)
        self.assertNotIn(USN, serialized)
        self.assertIn("[student identifier omitted]", serialized)

    def test_usn_remains_available_for_an_explicit_usn_question(self):
        chunk = {
            "id": "creator",
            "title": "NeoByte creator",
            "category": "neobyte_creator",
            "source": "user-supplied project record",
            "content": f"Syed Sahil N is a NeoByte creator. USN: {USN}.",
        }
        messages = build_messages("What is Syed Sahil N's USN?", [chunk])
        serialized = "\n".join(message["content"] for message in messages)
        self.assertIn(USN, serialized)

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
