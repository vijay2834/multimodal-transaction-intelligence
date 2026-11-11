"""PySpark feature pipeline: joins transactions, agent notes and call transcripts.

Local:     spark-submit jobs/build_features.py data/raw data/features
Dataproc:  gcloud dataproc jobs submit pyspark jobs/build_features.py --cluster=<c> --region=<r> \
               -- gs://<bucket>/raw gs://<bucket>/features
"""
import sys

from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F

FRUSTRATION_TERMS = ["supervisor", "unacceptable", "close my account", "third time", "nobody is helping",
                     "on hold forever", "upset", "supv"]


def build(spark, src, dst):
    txn = spark.read.parquet(f"{src}/transactions.parquet")
    notes = spark.read.parquet(f"{src}/agent_notes.parquet")
    calls = spark.read.parquet(f"{src}/call_transcripts.parquet")

    # operational history: prior contacts by the same customer in the previous 30 days
    w30 = Window.partitionBy("customer_id").orderBy("day").rangeBetween(-30, -1)
    w_all = Window.partitionBy("customer_id").orderBy("day").rowsBetween(Window.unboundedPreceding, -1)
    txn = (txn.withColumn("contacts_30d", F.count("*").over(w30))
              .withColumn("lifetime_contacts", F.count("*").over(w_all))
              .withColumn("avg_hold_prior", F.coalesce(F.avg("hold_seconds").over(w_all), F.lit(0.0)))
              .withColumn("high_value", (F.col("amount") > 300).cast("int")))

    text = (notes.join(calls, "case_id")
                 .withColumn("text", F.lower(F.concat_ws(" ", "agent_note", "transcript"))))
    for t in FRUSTRATION_TERMS:
        text = text.withColumn(f"kw_{t.replace(' ', '_')}", F.col("text").contains(t).cast("int"))
    kw_cols = [c for c in text.columns if c.startswith("kw_")]
    text = (text.withColumn("frustration_hits", sum(F.col(c) for c in kw_cols))
                .withColumn("customer_turns", F.size(F.split("transcript", "Customer:")) - 1)
                .withColumn("transcript_chars", F.length("transcript")))

    feats = txn.join(text.select("case_id", "text", "frustration_hits", "customer_turns", "transcript_chars", *kw_cols),
                     "case_id")
    feats.repartition(8).write.mode("overwrite").parquet(dst)
    return feats


if __name__ == "__main__":
    src, dst = sys.argv[1], sys.argv[2]
    spark = SparkSession.builder.appName("mti-features").getOrCreate()
    n = build(spark, src, dst).count()
    print(f"wrote {n} feature rows to {dst}")
    spark.stop()
