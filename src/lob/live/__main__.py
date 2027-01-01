"""python -m lob.live [--port 8765] [--no-browser]   Stop it with Ctrl+C. Only reads public market data."""

import argparse
import asyncio
import json
import time
import webbrowser
from http import HTTPStatus
from pathlib import Path

import numpy as np
import orjson
import torch
from websockets.asyncio.client import connect
from websockets.asyncio.server import broadcast, serve
from websockets.datastructures import Headers
from websockets.exceptions import WebSocketException
from websockets.http11 import Response

from .engine import KS, TRADED, LiveBook, Models, PaperTrades, Session, activity, calibrate, fan

FEED = "wss://stream.bybit.com/v5/public/linear"
TOPIC = "orderbook.200.BTCUSDT"
PAGE = Path(__file__).with_name("page.html")


class App:
    def __init__(self):
        self.facts = calibrate()
        self.models, self.session, self.book = Models(), Session(self.facts["thresholds"]), LiveBook()
        self.pages, self.horizon, self.pushing, self.connected = set(), 1, None, False
        self.push_result, self.trades = None, PaperTrades()

    async def feed(self):
        while True:
            try:
                async with connect(FEED, max_size=None, open_timeout=10) as ws:
                    await ws.send(json.dumps({"op": "subscribe", "args": [TOPIC]}))
                    ping = asyncio.create_task(self._ping(ws))
                    try:
                        while True:  # the book changes about ten times a second, so 10 s of silence is a dead line
                            m = orjson.loads(await asyncio.wait_for(ws.recv(), 10))
                            if m.get("topic") == TOPIC:
                                self.connected = True
                                self.on_message(m)
                    finally:
                        ping.cancel()
            except (OSError, WebSocketException, asyncio.TimeoutError) as e:
                print(f"connection to Bybit lost ({type(e).__name__}), trying again", flush=True)
            self.connected = False
            self.send({"type": "offline"})
            await asyncio.sleep(2)

    @staticmethod
    async def _ping(ws):
        while True:
            await asyncio.sleep(20)
            await ws.send('{"op":"ping"}')

    def on_message(self, m):
        rows = self.book.feed(m)
        for row in rows:
            self.session.add(*row)
            self.trades.on_row(*row)
        if rows:
            self.send(self.update())

    def update(self):
        s, last = self.session, self.session.rows[-1]
        out = {"type": "row", "ts": last["ts"], "mid": last["mid"], "bid": float(last["x"][2]), "ask": float(last["x"][0]),
               "ready": s.unbroken(), "delay": round(time.time() * 1000 - last["ts"])}
        x = s.window()
        if x is None:
            return out | {"trades": self.trades.view()}
        prob, lean, memory, share = self.models.read(x)
        s.predict(prob)
        self.trades.on_prediction(prob[TRADED])
        level = int(np.searchsorted(self.facts["busy"], activity((x[:, 0].astype(float) + x[:, 2]) / 2)[0]))
        sure = [float(np.interp(p.max(), *self.facts["sure"][i])) for i, p in enumerate(prob)]
        if self.pages and (self.pushing is None or self.pushing.done()):
            self.pushing = asyncio.create_task(self._push(x, self.horizon))
        return out | {
            "prob": prob.round(4).tolist(), "sure": sure, "score": s.score, "push": self.push_result,
            "trades": self.trades.view(),
            "fan": [fan(p, a[level]).round(3).tolist() for p, a in zip(prob, self.facts["moves"])],
            "lean": (1000 * lean).round().astype(int).transpose(2, 0, 1).tolist(),  # horizon, model, row
            "memory": (100 * memory).round().astype(int).tolist(), "share": share.T.round(3).tolist(),
        }

    async def _push(self, x, horizon):
        value = await asyncio.to_thread(self.models.push, x, horizon)
        self.push_result = {"horizon": horizon, "value": value}
        await asyncio.sleep(0.5)

    def send(self, message):
        if self.pages:
            broadcast(self.pages, orjson.dumps(message).decode())

    async def page(self, ws):
        rows = [[r["ts"], r["mid"], None if r["prob"] is None else (r["prob"][:, 0] - r["prob"][:, 2]).round(4).tolist()]
                for r in self.session.rows]
        await ws.send(orjson.dumps({"type": "hello", "rows": rows, "seconds": [k / 4 for k in KS], "connected": self.connected,
                                    "thresholds": self.facts["thresholds"], "horizon": self.horizon}).decode())
        self.pages.add(ws)
        try:
            async for m in ws:
                h = json.loads(m).get("horizon")
                if h in range(len(KS)):
                    self.horizon = h
        except (ValueError, AttributeError, WebSocketException):
            pass
        finally:
            self.pages.discard(ws)


def http(connection, request):
    if request.path == "/ws":
        return None
    found = request.path == "/"
    body = PAGE.read_bytes() if found else b"not found"
    status = HTTPStatus.OK if found else HTTPStatus.NOT_FOUND
    return Response(status, status.phrase, Headers([("Content-Type", "text/html; charset=utf-8"), ("Cache-Control", "no-store"),
                                                    ("Content-Length", str(len(body))), ("Connection", "close")]), body)


async def main(port, browser):
    app = App()
    address = f"http://127.0.0.1:{port}"
    # only this computer can connect, and only from this page
    async with serve(app.page, "127.0.0.1", port, process_request=http, origins=[address, f"http://localhost:{port}"]):
        print(f"open {address}   (stop with Ctrl+C)", flush=True)
        if browser:
            webbrowser.open(address)
        await app.feed()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    try:
        asyncio.run(main(args.port, not args.no_browser))
    except KeyboardInterrupt:
        pass
