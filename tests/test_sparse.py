from pipeline.sparse import BM25SparseEncoder


def test_tokenize_keeps_vietnamese_diacritics_and_adds_bigrams():
    enc = BM25SparseEncoder()
    terms = enc.tokenize("Nhân viên được nghỉ phép 12 ngày mỗi năm")
    assert "nghỉ" in terms and "phép" in terms
    assert "nghỉ_phép" in terms
    assert "12" in terms
    assert "được" not in terms  # stopword


def test_diacritics_distinguish_words():
    enc = BM25SparseEncoder()
    assert enc.encode_query("má").indices != enc.encode_query("mà").indices


def test_unicode_normalisation_nfd_equals_nfc():
    import unicodedata

    enc = BM25SparseEncoder()
    nfc = unicodedata.normalize("NFC", "nghỉ phép")
    nfd = unicodedata.normalize("NFD", nfc)
    assert nfc != nfd
    assert enc.encode_query(nfc).indices == enc.encode_query(nfd).indices


def test_document_term_frequency_saturates():
    enc = BM25SparseEncoder()
    once = enc.encode_document("hợp đồng lao động")
    many = enc.encode_document("hợp đồng " * 5 + "lao động")
    idx = enc.encode_query("hợp").indices[0]
    w_once = dict(zip(once.indices, once.values))[idx]
    w_many = dict(zip(many.indices, many.values))[idx]
    assert w_many > w_once
    assert w_many < enc.k1 + 1  # BM25 saturation bound


def test_query_vector_unique_unit_weights():
    enc = BM25SparseEncoder()
    q = enc.encode_query("chính sách chính sách")
    assert len(q.indices) == len(set(q.indices))
    assert all(v == 1.0 for v in q.values)


def test_empty_text():
    enc = BM25SparseEncoder()
    assert enc.encode_document("").is_empty()
    assert enc.encode_query("và là của").is_empty()
