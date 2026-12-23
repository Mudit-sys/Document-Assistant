from scripts.ingest_corpus import parse_args


def test_parse_args_defaults():
    args = parse_args([])
    assert args.corpus == "research-papers"
    assert args.db_path == "faiss_index"
    assert args.chunk_size == 1000
    assert args.chunk_overlap == 200


def test_parse_args_overrides():
    args = parse_args(["--corpus", "papers", "--db-path", "tmp_index", "--chunk-size", "500", "--chunk-overlap", "50"])
    assert args.corpus == "papers"
    assert args.db_path == "tmp_index"
    assert args.chunk_size == 500
    assert args.chunk_overlap == 50
