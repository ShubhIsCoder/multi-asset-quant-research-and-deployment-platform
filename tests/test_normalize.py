from ingestion.binance_producer import normalize


def test_trade_is_normalized():
    msg = {"e": "trade", "E": 1, "s": "BTCUSDT", "t": 9, "p": "100.5", "q": "0.2",
           "T": 2, "m": True}
    out = normalize(msg)
    assert out["price"] == 100.5 and out["symbol"] == "BTCUSDT" and out["is_buyer_maker"]


def test_non_trade_ignored():
    assert normalize({"result": None, "id": 1}) is None
