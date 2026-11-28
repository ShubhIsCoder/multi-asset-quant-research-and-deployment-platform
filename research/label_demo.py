"""Smoke test of features + labels on exported bars: python -m research.label_demo"""
import pandas as pd

from features.bar_features import build_features
from features.labels import attach_times, average_uniqueness, bar_volatility, triple_barrier


def main(path: str = "data/sample/dollar_bars.parquet") -> None:
    bars = pd.read_parquet(path)
    for sym, b in bars.groupby("symbol"):
        b = b.sort_values("bar_id").reset_index(drop=True)
        feats = build_features(b)
        lab = attach_times(triple_barrier(b["close"], bar_volatility(b["close"], span=20),
                                          horizon=10), b)
        w = average_uniqueness(lab["t0_pos"], lab["t1_pos"], len(b))
        print(f"{sym}: bars={len(b)} labelled={len(lab)} "
              f"classes={lab['label'].value_counts().to_dict()} "
              f"mean_uniqueness={w.mean():.2f} usable_feature_rows={feats.dropna().shape[0]}")


if __name__ == "__main__":
    main()