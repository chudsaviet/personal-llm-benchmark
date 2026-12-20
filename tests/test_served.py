import pytest

from personal_llm_benchmark.served import ServedModel, pick_served_model, short_quantization


@pytest.mark.parametrize(
    ("ftype", "short"),
    [
        ("Q5_K - Medium", "Q5_K_M"),
        ("Q4_K - Small", "Q4_K_S"),
        ("Q3_K - Large", "Q3_K_L"),
        ("Q8_0", "Q8_0"),
        ("Q6_K", "Q6_K"),
        ("F16", "F16"),
        ("BF16", "BF16"),
        ("all F32", "F32"),
        ("IQ2_XS - 2.3125 bpw", "IQ2_XS"),
        ("IQ4_NL - 4.5 bpw", "IQ4_NL"),
        ("IQ3_S mix - 3.66 bpw", "IQ3_M"),
        ("MXFP4 MoE", "MXFP4_MOE"),
        ("TQ1_0 - 1.69 bpw ternary", "TQ1_0"),
        ("Q4_K - Medium (guessed)", "Q4_K_M"),
        ("unknown, may not work", None),
        ("", None),
    ],
)
def test_short_quantization(ftype, short):
    assert short_quantization(ftype) == short


def test_served_model_name_drops_path_extension_and_quantization():
    served = ServedModel(id="/srv/llama/models/qwen3.8-27b-Q5_K_M.gguf", ftype="Q5_K - Medium")

    assert served.name == "qwen3.8-27b"
    assert served.quantization == "Q5_K_M"
    assert served.label == "qwen3.8-27b_Q5_K_M"


def test_served_model_name_drops_shard_suffix_and_matches_case_insensitively():
    served = ServedModel(id="/m/Big-Model.q4_k_m-00001-of-00003.gguf", ftype="Q4_K - Medium")

    assert served.name == "Big-Model"


def test_served_model_keeps_an_alias_without_the_quantization():
    served = ServedModel(id="org/my model", ftype="Q8_0")

    assert served.name == "my model"
    assert served.label == "my-model_Q8_0"


def test_served_model_without_known_quantization_is_named_alone():
    served = ServedModel(id="model.gguf", ftype="unknown, may not work")

    assert served.label == "model"
    assert served.manifest() == {
        "id": "model.gguf",
        "name": "model",
        "quantization": None,
        "ftype": "unknown, may not work",
    }


def _entry(model_id, ftype="Q8_0", aliases=()):
    return {"id": model_id, "aliases": list(aliases), "meta": {"ftype": ftype}}


def test_pick_takes_the_only_loaded_model_whatever_name_was_asked():
    served = pick_served_model([_entry("/m/a-Q8_0.gguf")], "local-model")

    assert served == ServedModel(id="/m/a-Q8_0.gguf", ftype="Q8_0")


def test_pick_matches_id_or_alias_among_several():
    entries = [_entry("/m/a.gguf"), _entry("/m/b.gguf", "F16", aliases=["bee"])]

    assert pick_served_model(entries, "bee") == ServedModel(id="/m/b.gguf", ftype="F16")
    assert pick_served_model(entries, "/m/a.gguf") == ServedModel(id="/m/a.gguf", ftype="Q8_0")
    assert pick_served_model(entries, "other") is None


def test_pick_needs_llama_cpp_metadata():
    assert pick_served_model([{"id": "gpt-x", "object": "model"}], "gpt-x") is None
    assert pick_served_model([], "x") is None


def test_pick_ignores_aliases_that_are_not_a_list():
    entries = [{"id": "a", "aliases": "bee-model", "meta": {"ftype": "Q8_0"}}, _entry("b")]

    assert pick_served_model(entries, "bee") is None


def test_pick_skips_entries_of_another_shape():
    assert pick_served_model(["x", 3, None, _entry("/m/a.gguf")], "m") == ServedModel(
        id="/m/a.gguf", ftype="Q8_0"
    )


@pytest.mark.parametrize("model_id", [".", "..", ".gguf", "-", "/", "./.."])
def test_label_is_never_a_special_or_empty_name(model_id):
    assert ServedModel(id=model_id, ftype=None).label == "model"


def test_label_is_kept_short():
    label = ServedModel(id="x" * 300 + ".gguf", ftype="Q8_0").label

    assert label == "x" * 100 + "_Q8_0"
