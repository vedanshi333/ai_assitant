import sys
sys.path.insert(0, 'c:/Users/maule/Downloads/RAG/assistant')

from utils import apply_response_filter


def test_filter_no_context():
    # when no context is supplied, filter should return the standard fallback message
    resp = apply_response_filter("The sky is blue.", context_texts=[])
    assert resp == "I don't have enough information in the document to answer that question."


def test_filter_with_overlap():
    ctx = ["Tata Consultancy Services was founded in 1968."]
    # response contains overlapping words -> return original
    resp = apply_response_filter("Tata Consultancy Services was founded in 1968.", context_texts=ctx)
    assert "1968" in resp


def test_filter_without_overlap():
    ctx = ["Some unrelated text"]
    # response has no words in common -> fallback
    resp = apply_response_filter("This answer is completely made up.", context_texts=ctx)
    assert resp.startswith("I don't have enough information")


if __name__ == '__main__':
    # simple run when invoked directly
    test_filter_no_context()
    test_filter_with_overlap()
    test_filter_without_overlap()
    print('utils tests passed')
