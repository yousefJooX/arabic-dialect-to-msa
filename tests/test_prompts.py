import pytest

from dialect_msa.prompts import SYSTEM_PROMPT, build_messages


def test_messages_have_system_then_user():
    messages = build_messages("CAI", "هقعد يومين .")
    assert len(messages) == 2 #get 2  massages    only  system and the user  no assistaint
    assert messages[0] == {"role": "system", "content": SYSTEM_PROMPT}
    assert messages[1]["role"] == "user"


def test_user_message_has_city_and_sentence():
    user_content = build_messages("CAI", "هقعد يومين .")[1]["content"]
    assert "القاهرة" in user_content
    assert "هقعد يومين ." in user_content


def test_unknown_city_raises():
    with pytest.raises(ValueError):
        build_messages("XXX", "هقعد يومين .")