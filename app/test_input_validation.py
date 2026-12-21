import unittest
import main
from unittest import mock


class InputValidationTests(unittest.TestCase):

    def setUp(self):
        main.app.config["TESTING"] = True
        self.client = main.app.test_client()
    def test_valid_prompt(self):
        mock_result = {
            "text": "Test response",
            "input_tokens": 5,
            "output_tokens": 10,
            "total_tokens": 15
        }

        with mock.patch.object(main, "MOCK_MODE", True), \
             mock.patch.object(
                 main, "mock_llm_response", return_value=mock_result
             ):
            response = self.client.post(
                "/chat",
                json={"message": "Hello"}
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["response"], "Test response")


    def test_missing_prompt(self):
        response = self.client.post("/chat", json={})
        self.assertEqual(response.status_code, 400)

    def test_whitespace_prompt(self):
        response = self.client.post(
            "/chat", json={"message": "   "}
        )
        self.assertEqual(response.status_code, 400)

    def test_non_string_prompt(self):
        response = self.client.post(
            "/chat", json={"message": 123}
        )
        self.assertEqual(response.status_code, 400)

    def test_invalid_json(self):
        response = self.client.post(
            "/chat",
            data="{invalid",
            content_type="application/json"
        )
        self.assertEqual(response.status_code, 400)

    def test_json_array(self):
        response = self.client.post(
            "/chat",
            json=["Hello"]
        )
        self.assertEqual(response.status_code, 400)

    def test_prompt_too_long(self):
        response = self.client.post(
            "/chat",
            json={"message": "A" * (main.MAX_PROMPT_LENGTH + 1)}
        )
        self.assertEqual(response.status_code, 400)


if __name__ == "__main__":
    unittest.main(verbosity=2)
