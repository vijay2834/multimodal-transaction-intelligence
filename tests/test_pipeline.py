import pandas as pd
import pytest

from mti.generate import generate


@pytest.fixture(scope="module")
def raw(tmp_path_factory):
    d = tmp_path_factory.mktemp("raw")
    for k, v in generate(n_cases=3000, seed=1).items():
        v.to_parquet(d / f"{k}.parquet", index=False)
    return d


def test_generator_keys_align(raw):
    t = pd.read_parquet(raw / "transactions.parquet"); n = pd.read_parquet(raw / "agent_notes.parquet")
    assert len(t) == len(n) == 3000 and set(t.case_id) == set(n.case_id)


def test_spark_features(raw, tmp_path):
    pyspark = pytest.importorskip("pyspark")
    from pyspark.sql import SparkSession
    import sys, importlib.util
    spec = importlib.util.spec_from_file_location("bf", "jobs/build_features.py"); bf = importlib.util.module_from_spec(spec); spec.loader.exec_module(bf)
    spark = SparkSession.builder.master("local[2]").appName("t").getOrCreate()
    try:
        bf.build(spark, str(raw), str(tmp_path / "f"))
    finally:
        spark.stop()
    f = pd.read_parquet(tmp_path / "f")
    assert len(f) == 3000
    assert {"contacts_30d", "frustration_hits", "crm_contacts_30d", "text"} <= set(f.columns)
    assert (f.contacts_30d >= 0).all() and f.frustration_hits.max() > 0


def test_multimodal_beats_tabular(raw, tmp_path):
    pytest.importorskip("pyspark")
    from pyspark.sql import SparkSession
    import importlib.util
    spec = importlib.util.spec_from_file_location("bf", "jobs/build_features.py"); bf = importlib.util.module_from_spec(spec); spec.loader.exec_module(bf)
    spark = SparkSession.builder.master("local[2]").getOrCreate()
    bf.build(spark, str(raw), str(tmp_path / "f")); spark.stop()
    from mti.train import main
    s = main(str(tmp_path / "f"), str(raw / "labels.parquet"), str(tmp_path / "out"))
    assert s["escalation"]["Multimodal (tabular + text)"]["roc_auc"] > s["escalation"]["Tabular only"]["roc_auc"]
    assert s["intent_macro_f1"] > 0.7
