from hybrid_rag.text import raw_tokens, stem, tokenize


def test_tokenize_drops_stopwords_and_lowercases() -> None:
    assert tokenize("The Leader sends the Heartbeats") == ["leader", "send", "heartbeat"]


def test_identifiers_survive_tokenization() -> None:
    toks = raw_tokens("Set max.poll.interval.ms and ERR_CONN_RESET, then fsync().")
    assert "max.poll.interval.ms" in toks
    assert "err_conn_reset" in toks
    assert "fsync" in toks


def test_trailing_punctuation_is_stripped() -> None:
    assert raw_tokens("end. next-") == ["end", "next"]


def test_stem_is_conservative() -> None:
    assert stem("queries") == "query"
    assert stem("caches") == "cache"
    assert stem("status") == "status"  # -us is not a plural
    assert stem("class") == "class"
    assert stem("bus") == "bus"
    assert stem("k8s") == "k8s"  # non-alphabetic tokens untouched
    assert stem("replicated") == stem("replicat" + "ed")


def test_stemming_matches_inflections() -> None:
    assert tokenize("partitions")[0] == tokenize("partition")[0]
    assert tokenize("timeouts")[0] == tokenize("timeout")[0]
