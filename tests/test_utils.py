from app.utils import (answer_lang, chunk_words, clean_question, extract_json, is_broad,
                       is_lang_only, needs_followup, rrf, sample_evenly)


def test_chunking():
    assert chunk_words("") == []
    text = " ".join(str(i) for i in range(500))
    chunks = chunk_words(text, size=100, overlap=20)
    assert chunks[0].split()[0] == "0" and chunks[-1].split()[-1] == "499"
    assert chunks[1].split()[0] == "80"
    assert all(len(c.split()) <= 100 for c in chunks)


def test_clean_question_strips_language_instructions():
    assert clean_question("what is a feed forward in arabic") == "what is a feed forward"
    assert clean_question("what is a feed forward (answer in arabic)") == "what is a feed forward"
    c = clean_question("جاوب بالعربي ايه معني فييد فوروورد")
    assert "عربي" not in c and "فييد فوروورد" in c


def test_language_only_requests():
    for q in ["and in english?", "what is it in arabic", "جاوب بالعربي", "بالانجليزي"]:
        assert is_lang_only(q), q
    for q in ["what is a feed forward in arabic", "what is a feed forward"]:
        assert not is_lang_only(q), q


def test_answer_lang():
    assert answer_lang("what is it", "auto") == "auto"
    assert answer_lang("ايه معني", "auto") == "ar"
    assert answer_lang("what is it in arabic", "auto") == "ar"
    assert answer_lang("بالانجليزي", "auto") == "en"
    assert answer_lang("anything", "ar") == "ar"


def test_broad_detection():
    for q in ["what is the most important info about this pdf", "summarize the document",
              "what is this pdf about", "what is all my pdfs about", "what is my pdfs", "what are my files", "tell me about my documents", "what is this about", "what do these documents cover", "ملخص الملف", "ايه اهم النقاط", "عن ايه الملف ده"]:
        assert is_broad(q), q
    for q in ["what is a feed forward", "how many attention heads", "ما أهمية الانتباه"]:
        assert not is_broad(q), q


def test_followup_detection():
    h = [{"role": "assistant", "content": "x"}]
    assert needs_followup("why is that?", h)
    assert not needs_followup("what is the dimensionality of the inner feed-forward layer in the model", h)
    assert not needs_followup("why is that?", [])


def test_sampling_and_fusion():
    assert sample_evenly(list(range(100)), 4) == [0, 25, 50, 75]
    assert sample_evenly([1, 2], 5) == [1, 2]
    assert rrf([["a", "b", "c"], ["b", "a", "d"]])[:2] in (["a", "b"], ["b", "a"])
    assert rrf([["a", "b"], ["c", "b"]])[0] == "b"


def test_extract_json():
    assert extract_json('noise {"a": 1} tail') == {"a": 1}
    assert extract_json("no json") is None
    assert extract_json("{bad json}") is None


def test_strip_latex():
    from app.utils import strip_latex
    assert strip_latex(r"\(1/\sqrt{d_k}\)") == "1/sqrt(d_k)"
    assert strip_latex(r"\text{FFN}(x)=\max(0,xW_1+b_1)W_2+b_2") == "FFN(x)=max(0,xW_1+b_1)W_2+b_2"
    assert strip_latex(r"\frac{a}{b} and $x^2$") == "(a)/(b) and x^2"
    assert strip_latex("plain text [1]") == "plain text [1]"


def test_rewrite_requests():
    from app.utils import is_rewrite
    for q in ["simpler answer in arabic pls", "make it shorter", "explain like I'm 12", "keep it simple",
              "اشرحها ببساطة", "اختصر لو سمحت"]:
        assert is_rewrite(q), q
    for q in ["what is a simpler feed forward network", "what is a feed forward", "summarize the document"]:
        assert not is_rewrite(q), q


def test_smalltalk():
    from app.utils import is_smalltalk
    for q in ["hi", "Hello there", "thanks!", "انت عامل ايه", "انا زعلان", "i'm sad", "شكرا ليك", "how are you today"]:
        assert is_smalltalk(q), q
    for q in ["what is attention", "ايه معني فييد فوروورد", "i am looking for the model dimension",
              "ok what is ffn", "hello what is attention"]:
        assert not is_smalltalk(q), q


def test_detail_requests():
    from app.utils import wants_detail
    assert wants_detail("can you get into more details i want a very long specific answer")
    assert wants_detail("بالتفصيل")
    assert not wants_detail("what is attention")


def test_library_questions():
    from app.utils import is_library_question
    for q in ["how many files do i have", "list my files", "no i have 5 files", "thats not all of my pdfs",
              "which pdfs are indexed", "كام ملف عندي"]:
        assert is_library_question(q), q
    for q in ["what is all my pdfs about", "what is a feed forward", "i have a question about the pdf"]:
        assert not is_library_question(q), q


def test_refers_back():
    from app.utils import refers_back
    assert refers_back("why is that important") and refers_back("summarize it")
    assert not refers_back("what is all my pdfs about") and not refers_back("what is this pdf about")


def test_answer_requests():
    from app.utils import is_answer_request
    for q in ["now answer them", "answer", "answer all questions", "answer each of them", "جاوب عليهم"]:
        assert is_answer_request(q), q
    for q in ["what is the answer", "answer me this: what is attention", "how do i answer"]:
        assert not is_answer_request(q), q


def test_embedding_helpers():
    from app.utils import collection_name, with_prefix
    assert with_prefix("intfloat/multilingual-e5-small", "hello", "query") == "query: hello"
    assert with_prefix("intfloat/multilingual-e5-small", "hello", "passage") == "passage: hello"
    assert with_prefix("sentence-transformers/all-MiniLM-L6-v2", "hello", "query") == "hello"
    assert collection_name("intfloat/multilingual-e5-small") == "docs_multilingual_e5_small"
    assert collection_name("sentence-transformers/all-MiniLM-L6-v2") == "docs_all_minilm_l6_v2"


def test_daily_limiter():
    from app.utils import DailyLimiter
    lim = DailyLimiter(2)
    assert lim.allow("2026-01-01") and lim.allow("2026-01-01")
    assert not lim.allow("2026-01-01")
    assert lim.allow("2026-01-02")  # new day resets


def test_specific_paper_questions_are_not_overviews():
    from app.utils import is_broad
    assert is_broad("what is this paper about") and is_broad("what does the pdf say?")
    assert not is_broad("What does the paper say about quantum computing?")
    assert not is_broad("what does the document contain about NAND gates")


def test_normalize_numbers():
    from app.utils import normalize_numbers
    assert normalize_numbers("about 37 000 tokens") == "about 37000 tokens"
    assert normalize_numbers("4\u202f000 steps and 25,000 tokens") == "4000 steps and 25000 tokens"
    assert normalize_numbers("28.4 BLEU, 1 000 000") == "28.4 BLEU, 1000000"
