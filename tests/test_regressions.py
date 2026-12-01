"""Regression tests for bugs found in the code review (pure helpers, no models needed)."""
import pytest

from app.utils import (KeyedDailyLimiter, answer_lang, arabic_ratio, clean_question, is_broad, is_idk,
                       is_lang_only, is_smalltalk)


@pytest.mark.parametrize("q", [
    "What BLEU does the model get on English-to-German?",
    "how does English to French translation work",
    "What is the BLEU for translating German to English?",
])
def test_language_word_in_topic_is_kept(q):
    assert clean_question(q) == q
    assert not is_lang_only(q)
    assert answer_lang(q) == "auto"


@pytest.mark.parametrize("q,lang", [
    ("and in english?", "en"), ("what is it in arabic", "ar"), ("answer in arabic please", "ar"),
    ("translate it to arabic", "ar"), ("arabic please", "ar"), ("جاوب بالعربي", "ar"), ("وبالانجليزي؟", "en"),
])
def test_real_language_requests_still_work(q, lang):
    assert is_lang_only(q)
    assert answer_lang(q) == lang


def test_clean_question_strips_instruction_only():
    assert clean_question("what is attention (in english)") == "what is attention"
    assert clean_question("what is it in arabic") == "what is it"


@pytest.mark.parametrize("q", ["hey what's BLEU", "hello what's RAG", "ok explain attention"])
def test_questions_after_a_greeting_are_not_smalltalk(q):
    assert not is_smalltalk(q)


@pytest.mark.parametrize("q", ["hi", "hi there", "thanks a lot", "good morning", "how are you", "what's up", "شكرا", "مرحبا"])
def test_real_smalltalk_still_detected(q):
    assert is_smalltalk(q)


@pytest.mark.parametrize("q", [
    "what are all my files about?", "summarize each file in one sentence", "What are the key points in my documents?",
    "Explain the main ideas in simple words", "what is this pdf about", "summarize the paper",
    "what are the main contributions of this paper", "لخص ملفاتي بالعربي", "عن ايه الملف ده",
])
def test_whole_document_questions_are_broad(q):
    assert is_broad(q)


@pytest.mark.parametrize("q", [
    "summarize the section about positional encoding", "what is the summary of the loss function",
    "key points of multi-head attention",
])
def test_topic_questions_are_not_broad(q):
    assert not is_broad(q)


def test_idk_with_curly_apostrophe():
    assert is_idk("I don\u2019t know based on the documents.")
    assert is_idk("I don't know based on the documents.")
    assert not is_idk("Attention lets the model weigh all positions [1].")


def test_arabic_ratio():
    assert arabic_ratio("ملخص الملفات") == 1.0
    assert arabic_ratio("The BLEU score is 28.4 (الإنجليزية)") < 0.5
    assert arabic_ratio("1234 !!") == 0.0


def test_keyed_daily_limiter():
    lim = KeyedDailyLimiter(2)
    assert [lim.allow("a", "d1"), lim.allow("a", "d1"), lim.allow("a", "d1")] == [True, True, False]
    assert lim.allow("b", "d1")          # another visitor has their own budget
    assert lim.allow("a", "d2")          # budget resets the next day


# ---- quiz requests and topic summaries
from app.utils import is_quiz_request, is_summary_request, quiz_count, topic_query  # noqa: E402


@pytest.mark.parametrize("q", [
    "make 5 quiz questions from my files", "quiz me on attention", "generate some questions about BLEU",
    "write a quiz", "create ten practice questions", "اعمل 5 اسئلة من ملفاتي",
])
def test_quiz_requests_detected(q):
    assert is_quiz_request(q)


@pytest.mark.parametrize("q", [
    "give me the answer to question 3 in sheet 4", "give me the questions of sheet 4",
    "what questions does the paper ask?", "summarize my files", "what is attention",
])
def test_normal_questions_are_not_quiz_requests(q):
    assert not is_quiz_request(q)


def test_quiz_count():
    assert quiz_count("make 5 quiz questions") == 5
    assert quiz_count("create ten practice questions") == 10
    assert quiz_count("write a quiz") == 5          # default
    assert quiz_count("make 99 questions") == 15    # capped


def test_topic_query_strips_the_instruction():
    assert topic_query("summarize the section about positional encoding") == "positional encoding"
    assert topic_query("what is the summary of the loss function") == "loss function"
    assert topic_query("give me an overview of multi-head attention") == "multi-head attention"
    assert topic_query("what is attention") == "what is attention"
    assert is_summary_request("summarize the section about positional encoding")


def test_strip_latex_keeps_exponent_grouping():
    from app.utils import strip_latex
    assert strip_latex(r"PE = \sin(pos/10000^{2i/d_{model}})") == "PE = sin(pos/10000^(2i/d_model))"
    assert strip_latex(r"$x^{2} + W_{Q}$") == "x^2 + W_Q"
    assert strip_latex(r"$10^{-3}$") == "10^-3"


def test_parse_retry_after():
    from app.utils import parse_retry_after
    assert abs(parse_retry_after("Rate limit reached. Please try again in 389.999999ms. Need more tokens?") - 0.39) < 0.01
    assert parse_retry_after("try again in 2m3.5s.") == 123.5
    assert abs(parse_retry_after("Please try again in 14m32.4s") - 872.4) < 0.01
    assert parse_retry_after("try again in 1h2m3s") == 3723.0
    assert parse_retry_after("try again in 5.2s. Need") == 5.2
    assert parse_retry_after("some other error") is None
