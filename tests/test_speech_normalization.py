"""Regression coverage for speech-only cleanup and contextual pronunciation."""

from __future__ import annotations

import io
import unittest
import wave
from types import SimpleNamespace
from unittest.mock import Mock, patch

from rag.llm_client import GroqConfig
from services.speech_normalization import prepare_speech_text
from services.text_to_speech import GroqTTSProvider, MAX_PROVIDER_CHUNK, TTSProviderError, split_text


def sample_wav():
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(8000)
        audio.writeframes(b"\x00\x00")
    return buffer.getvalue()


class SpeechNormalizationTests(unittest.TestCase):
    def test_emoji_sequences_are_removed_but_sentence_text_remains(self):
        cases = {
            "That's amazing 😂🔥": "That's amazing.",
            "Well done! 🎉🔥": "Well done!",
            "A family 👨‍👩‍👧‍👦 visited India 🇮🇳.": "A family visited India.",
            "A coder 👨🏽‍💻 sent ❤️‍🔥 feedback.": "A coder sent feedback.",
            "Keycap 1️⃣ and flag 🇮🇳": "Keycap and flag.",
        }
        for original, expected in cases.items():
            with self.subTest(original=original):
                spoken = prepare_speech_text(original)
                self.assertEqual(spoken, expected)
                self.assertFalse(any(ord(char) >= 0x1F000 for char in spoken))

    def test_phone_numbers_are_digit_spoken_with_contextual_grouping(self):
        self.assertEqual(
            prepare_speech_text("Call me on 9876543210."),
            "Call me on nine eight seven six five, four three two one zero.",
        )
        self.assertEqual(
            prepare_speech_text("Contact: +91 9876543210"),
            "Contact, plus nine one, nine eight seven six five, four three two one zero",
        )
        self.assertEqual(
            prepare_speech_text("The total was 9876543210."),
            "The total was nine billion eight hundred seventy-six million five hundred forty-three thousand two hundred ten.",
        )

    def test_currency_percentages_decimals_and_counts_use_numeric_meaning(self):
        self.assertEqual(prepare_speech_text("It costs ₹1,500."), "It costs one thousand five hundred rupees.")
        self.assertEqual(prepare_speech_text("It costs ₹2,500, and delivery is free."), "It costs two thousand five hundred rupees, and delivery is free.")
        self.assertEqual(prepare_speech_text("The efficiency is 92.5%."), "The efficiency is ninety-two point five percent.")
        self.assertEqual(prepare_speech_text("The result is 3.14."), "The result is three point one four.")
        self.assertEqual(prepare_speech_text("There are 25 students."), "There are twenty-five students.")
        self.assertEqual(prepare_speech_text("It costs $1.50."), "It costs one dollar and fifty cents.")

    def test_years_and_dates_follow_context_and_configured_date_order(self):
        self.assertEqual(prepare_speech_text("The project started in 2026."), "The project started in twenty twenty-six.")
        self.assertEqual(prepare_speech_text("The intake is 2026 students."), "The intake is two thousand twenty-six students.")
        self.assertEqual(prepare_speech_text("The deadline is 15 October 2026."), "The deadline is the fifteenth of October, twenty twenty-six.")
        self.assertEqual(prepare_speech_text("The deadline is 11/10/2026."), "The deadline is the eleventh of October, twenty twenty-six.")
        with patch.dict("os.environ", {"SPEECH_DATE_FORMAT": "MDY"}):
            self.assertEqual(prepare_speech_text("The deadline is 11/10/2026."), "The deadline is the tenth of November, twenty twenty-six.")

    def test_academic_year_ranges_preserve_both_years(self):
        self.assertEqual(prepare_speech_text("Fees for 2026-27."), "Fees for twenty twenty-six to twenty-seven.")
        self.assertEqual(prepare_speech_text("Term 2026–2027."), "Term twenty twenty-six to twenty twenty-seven.")

    def test_long_numeric_lists_preserve_order_and_ignore_user_placeholder_characters(self):
        self.assertEqual(
            prepare_speech_text("\U000F0000" + "1 2 3 " * 400),
            ("one two three " * 400).strip(),
        )

    def test_times_measurements_and_ages_are_spoken_naturally(self):
        self.assertEqual(prepare_speech_text("The meeting is at 10:30 PM."), "The meeting is at ten thirty p m.")
        self.assertEqual(prepare_speech_text("The distance is 5.8 km."), "The distance is five point eight kilometres.")
        self.assertEqual(prepare_speech_text("The room is 21 years old."), "The room is twenty-one years old.")
        self.assertEqual(prepare_speech_text("It is 25°C."), "It is twenty-five degrees Celsius.")

    def test_codes_and_identifiers_are_spelled_without_changing_quantities(self):
        self.assertEqual(prepare_speech_text("Your OTP is 482913."), "Your O T P, four eight two nine one three.")
        self.assertEqual(prepare_speech_text("Roll No. 12345."), "Roll number, one two three four five.")
        self.assertEqual(prepare_speech_text("BEE702 is tomorrow."), "bee ee ee seven zero two is tomorrow.")
        self.assertEqual(prepare_speech_text("Model X5 is ready."), "Model ex five is ready.")
        self.assertEqual(prepare_speech_text("The model is useful."), "The model is useful.")
        self.assertEqual(prepare_speech_text("Room 205 is open."), "Room two oh five is open.")
        self.assertEqual(prepare_speech_text("Room 219 is open."), "Room two hundred nineteen is open.")

    def test_acronyms_abbreviations_and_arithmetic_are_readable(self):
        self.assertEqual(prepare_speech_text("JNNCE HOD AI EEE."), "jay en en see ee aitch oh dee ay eye ee ee ee.")
        self.assertEqual(prepare_speech_text("Dr. Rao reviewed it, e.g. the abstract, etc."), "Doctor Rao reviewed it, for example the abstract, etcetera.")
        spoken = prepare_speech_text("Dr. H.B. Suresh, M.E., Ph.D., Asst. Professor; J.O.C. and I.T.I.")
        self.assertEqual(
            spoken,
            "Doctor aitch bee Suresh, Master of Engineering, Doctor of Philosophy, Assistant Professor; jay oh see and eye tee eye.",
        )
        self.assertEqual(
            prepare_speech_text("Ms. K.T. Soumya, M.Tech. (C S & E), (Ph.D.), Asst. Professor."),
            "Miss kay tee Soumya, Master of Technology (see ess and ee), (Doctor of Philosophy), Assistant Professor.",
        )
        self.assertEqual(prepare_speech_text("2 + 2 = 4; 9 - 3 = 6."), "two plus two equals four; nine minus three equals six.")

    def test_markdown_and_links_are_speech_only_content(self):
        text = "### Results\n\n**Great work!** 🎉🔥\n\n- 25 students scored 92.5%.\n\nRead [the policy](https://example.com/policy)."
        self.assertEqual(
            prepare_speech_text(text),
            "Results\n\nGreat work!\n\ntwenty-five students scored ninety-two point five percent.\n\nRead the policy.",
        )
        self.assertEqual(prepare_speech_text("The URL is https://jnnce.ac.in/jnndemo/"), "The URL is jay en en see ee dot ay see dot eye en slash jnndemo")
        email = prepare_speech_text("Email admissions@jnnce.ac.in for help.")
        self.assertEqual(email, "Email admissions at jay en en see ee dot ay see dot eye en for help.")
        self.assertEqual(
            prepare_speech_text('{"answer":"The fee is ₹1,500.","sources":["https://example.com"],"id":"internal-7"}'),
            "The fee is one thousand five hundred rupees.",
        )

    def test_domain_punctuation_and_malformed_links_do_not_break_speech(self):
        self.assertEqual(
            prepare_speech_text("Email info@a-b.in"),
            "Email info at ay dash bee dot eye en",
        )
        self.assertEqual(
            prepare_speech_text("Link: https://user:pass@a-b.in:80/help?key=hidden"),
            "Link, ay dash bee dot eye en port eight zero slash help",
        )
        self.assertEqual(prepare_speech_text("Link: https://[ Try again."), "Link, Try again.")

    def test_non_english_mode_strips_visual_content_without_rewriting_digits(self):
        self.assertEqual(prepare_speech_text("નમસ્તે 21 😂", normalize_numbers=False), "નમસ્તે 21.")

    def test_normalized_text_is_what_groq_receives_and_display_text_is_untouched(self):
        display = "That's amazing 😂. The fee is ₹1,500."
        speech = Mock()
        wav = sample_wav()
        speech.create.return_value = SimpleNamespace(content=wav)
        provider = GroqTTSProvider(
            client=SimpleNamespace(audio=SimpleNamespace(speech=speech)),
            config=GroqConfig(api_key="test-secret"),
        )
        self.assertEqual(provider.synthesize(display), wav)
        self.assertEqual(display, "That's amazing 😂. The fee is ₹1,500.")
        self.assertEqual(speech.create.call_args.kwargs["input"], "That's amazing. The fee is one thousand five hundred rupees.")
        self.assertNotIn("😂", speech.create.call_args.kwargs["input"])

    def test_speech_chunks_stay_within_the_provider_limit_and_keep_paragraphs(self):
        text = "First sentence.\n\n" + ("Readable words, with natural pauses. " * 12)
        pieces = split_text(text, limit=120)
        self.assertGreater(len(pieces), 1)
        self.assertTrue(all(len(piece) <= 120 for piece in pieces))
        self.assertTrue(any("\n\n" in piece for piece in pieces) or "\n\n" in text)

    def test_speech_chunk_boundaries_never_exceed_200_characters_or_split_words(self):
        exact = "x " * 99 + "xx"
        self.assertEqual(len(exact), MAX_PROVIDER_CHUNK)
        self.assertEqual(split_text(exact), [exact])
        around = "x " * 99 + "xxx"
        chunks = split_text(around)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk) <= MAX_PROVIDER_CHUNK for chunk in chunks))
        self.assertEqual(" ".join(chunks), around)
        with self.assertRaises(TTSProviderError):
            split_text("identifier" * 30)


if __name__ == "__main__":
    unittest.main()
