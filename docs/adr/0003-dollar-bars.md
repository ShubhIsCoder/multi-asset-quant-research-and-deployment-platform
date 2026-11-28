# ADR 0003: Dollar bars as the base sampling unit

Status: accepted.

Decision: model on dollar bars (bar closes when cumulative price*qty crosses a threshold) rather
than time bars. Each bar stores `bar_start`, `bar_end` and `known_time` (ingest time of its last
trade). Features and labels may only use bars with `known_time <= decision time`.

Thresholds: dev runs derive the threshold from all data (look-ahead, flagged in logs). Research
runs must pass a fixed or trailing-window threshold. The last, still-forming bar is never emitted.

Known limitation: Gold is rebuilt in full each run (cumulative sums depend on history). Fine at
this scale; revisit with incremental bar state if volume grows. Trade-ID gaps from producer
downtime are surfaced by Silver quality checks and not interpolated.