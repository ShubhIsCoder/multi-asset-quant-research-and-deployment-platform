"""Binance public trade stream -> Kafka/Redpanda topic raw.crypto.trades (JSON for now)."""
import asyncio
import json
import os

TOPIC = "raw.crypto.trades"


def normalize(msg: dict) -> dict | None:
    """Map a Binance trade event to our wire schema. Returns None for non-trade messages."""
    if msg.get("e") != "trade":
        return None
    return {
        "source": "binance",
        "symbol": msg["s"],
        "trade_id": msg["t"],
        "price": float(msg["p"]),
        "qty": float(msg["q"]),
        "event_time_ms": msg["E"],
        "trade_time_ms": msg["T"],
        "is_buyer_maker": msg["m"],
    }


async def run() -> None:
    import websockets
    from confluent_kafka import Producer

    symbols = os.environ.get("SYMBOLS", "BTCUSDT").split(",")
    streams = "/".join(f"{s.lower()}@trade" for s in symbols)
    url = f"{os.environ['BINANCE_WS']}/{streams}"
    producer = Producer({"bootstrap.servers": os.environ["KAFKA_BOOTSTRAP"], "linger.ms": 50})
    try:
        while True:
            try:
                async with websockets.connect(url, ping_interval=20, ping_timeout=60) as ws:
                    async for raw in ws:
                        rec = normalize(json.loads(raw))
                        if rec:
                            producer.produce(TOPIC, key=rec["symbol"], value=json.dumps(rec))
                            producer.poll(0)
            except Exception as exc:
                print(f"ws error: {exc!r}; reconnecting in 5s")
                await asyncio.sleep(5)
    finally:
        producer.flush(5)


if __name__ == "__main__":
    try:
        asyncio.run(run())
    except KeyboardInterrupt:
        pass
