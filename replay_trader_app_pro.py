# -*- coding: utf-8 -*-
import os
import sqlite3
from dataclasses import dataclass, field
from typing import Dict, List, Optional
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
import streamlit as st

try:
    from streamlit_autorefresh import st_autorefresh
    HAVE_AUTOR = True
except Exception:
    HAVE_AUTOR = False

try:
    import plotly.graph_objects as go
    HAVE_PLOTLY = True
except Exception:
    HAVE_PLOTLY = False

# --- try import shioaji for data ingestion ---
try:
    import shioaji as sj
    HAVE_SJ = True
except Exception:
    HAVE_SJ = False

st.set_page_config(page_title="回放模擬交易 PRO（SQLite + Shioaji 下載）", layout="wide")

# -----------------------------
# Path helpers & robust read-only connect
# -----------------------------
def _norm_path(p: str) -> str:
    p = str(p or "").strip().strip('"').strip("'")
    if not p:
        return p
    p = os.path.abspath(os.path.expanduser(p))
    return p.replace("\\", "/")

def _resolve_db_path(user_p: str) -> str:
    p = _norm_path(user_p)
    if not p:
        return ""
    if os.path.isfile(p):
        return p
    if os.path.isdir(p):
        preferred = ["market.db", "market", "shioaji.db"]
        for name in preferred:
            cand = os.path.join(p, name)
            if os.path.isfile(cand):
                return _norm_path(cand)
        cands = [os.path.join(p, fn) for fn in os.listdir(p) if fn.lower().endswith((".db",".sqlite"))]
        if cands:
            cands.sort(key=lambda x: os.path.getsize(x), reverse=True)
            return _norm_path(cands[0])
        return ""
    root, ext = os.path.splitext(p)
    cands = [p + ".db", p + ".sqlite"] if ext == "" else [root]
    for cand in cands:
        if os.path.isfile(cand):
            return _norm_path(cand)
    return ""

def _connect_ro(user_p: str) -> sqlite3.Connection:
    resolved = _resolve_db_path(user_p)
    if not resolved:
        raise sqlite3.OperationalError(f"DB not found from input: {user_p}")
    uri = f"file:{resolved}?mode=ro"
    try:
        return sqlite3.connect(uri, uri=True, check_same_thread=False)
    except sqlite3.OperationalError:
        return sqlite3.connect(resolved, check_same_thread=False)

# -----------------------------
# Ingestion helpers (write) — require shioaji
# -----------------------------
def _connect_rw(db_path: str) -> sqlite3.Connection:
    p = _resolve_db_path(db_path)
    if not p:
        p = _norm_path(db_path)
        os.makedirs(os.path.dirname(p), exist_ok=True)
    conn = sqlite3.connect(p or _norm_path(db_path), check_same_thread=False)
    try:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
    except Exception:
        pass
    return conn

def ensure_schema(conn: sqlite3.Connection):
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS kbars_1m (
            symbol      TEXT NOT NULL,
            trade_date  TEXT NOT NULL,
            ts          TEXT NOT NULL,
            open        REAL,
            high        REAL,
            low         REAL,
            close       REAL,
            volume      INTEGER,
            PRIMARY KEY (symbol, ts)
        )
        """
    )
    cur.execute("CREATE INDEX IF NOT EXISTS idx_kbars_trade ON kbars_1m(symbol, trade_date)")
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS ticks (
            symbol      TEXT NOT NULL,
            trade_date  TEXT NOT NULL,
            ts          TEXT NOT NULL,
            price       REAL,
            volume      INTEGER,
            PRIMARY KEY (symbol, ts)
        )
        """
    )
    cur.execute("CREATE INDEX IF NOT EXISTS idx_ticks_trade ON ticks(symbol, trade_date)")
    conn.commit()

def _iso(ts: pd.Series) -> pd.Series:
    return pd.to_datetime(ts).dt.strftime("%Y-%m-%d %H:%M:%S")

def insert_kbars(conn: sqlite3.Connection, symbol: str, df: pd.DataFrame) -> int:
    if df.empty:
        return 0
    df = df.copy()
    df["ts"] = _iso(df["ts"])
    df["trade_date"] = pd.to_datetime(df["ts"]).dt.date.astype(str)
    df["symbol"] = symbol
    cols = ["symbol","trade_date","ts","Open","High","Low","Close","Volume"]
    df = df[cols].rename(columns={"Open":"open","High":"high","Low":"low","Close":"close","Volume":"volume"})
    cur = conn.cursor()
    cur.executemany(
        """INSERT OR IGNORE INTO kbars_1m(symbol, trade_date, ts, open, high, low, close, volume)
           VALUES(?,?,?,?,?,?,?,?)""",
        df.values.tolist(),
    )
    conn.commit()
    return cur.rowcount

def insert_ticks(conn: sqlite3.Connection, symbol: str, trade_date: str, df: pd.DataFrame) -> int:
    if df.empty:
        return 0
    df = df.copy()
    df["ts"] = _iso(df["ts"])
    df["trade_date"] = trade_date
    df["symbol"] = symbol
    cols = ["symbol","trade_date","ts","close","volume"]
    df = df[cols].rename(columns={"close":"price"})
    cur = conn.cursor()
    cur.executemany(
        """INSERT OR IGNORE INTO ticks(symbol, trade_date, ts, price, volume)
           VALUES(?,?,?,?,?)""",
        df.values.tolist(),
    )
    conn.commit()
    return cur.rowcount

def sj_login(api_key: str, secret_key: str):
    api = sj.Shioaji()
    api.login(api_key=api_key, secret_key=secret_key, subscribe_trade=False)
    return api

def sj_contract_stock(api, symbol: str):
    return api.Contracts.Stocks[symbol]

def fetch_kbars_1m(api, symbol: str, start: str, end: str) -> pd.DataFrame:
    c = sj_contract_stock(api, symbol)
    kbars = api.kbars(contract=c, start=start, end=end)
    df = pd.DataFrame({**kbars})
    df.ts = pd.to_datetime(df.ts)
    return df

def fetch_ticks(api, symbol: str, date_str: str) -> pd.DataFrame:
    c = sj_contract_stock(api, symbol)
    ticks = api.ticks(contract=c, date=date_str)
    df = pd.DataFrame({**ticks})
    df.ts = pd.to_datetime(df.ts)
    return df

# -----------------------------
# DB readers used by the app
# -----------------------------
@st.cache_data(show_spinner=False, ttl=120)
def load_kbars(db_path: str, symbol: str, trade_date: str) -> pd.DataFrame:
    with _connect_ro(db_path) as conn:
        df = pd.read_sql(
            """
            SELECT ts, open, high, low, close, volume
            FROM kbars_1m
            WHERE symbol=? AND trade_date=?
            ORDER BY ts
            """,
            conn, params=(symbol, trade_date),
        )
    if df.empty:
        return df
    df["ts"] = pd.to_datetime(df["ts"])
    for c in ["open","high","low","close","volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df

@st.cache_data(show_spinner=False, ttl=120)
def load_ticks(db_path: str, symbol: str, trade_date: str) -> pd.DataFrame:
    with _connect_ro(db_path) as conn:
        df = pd.read_sql(
            """
            SELECT ts, price, volume
            FROM ticks
            WHERE symbol=? AND trade_date=?
            ORDER BY ts
            """,
            conn, params=(symbol, trade_date),
        )
    if df.empty:
        return df
    df["ts"] = pd.to_datetime(df["ts"])
    for c in ["price","volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df

# -----------------------------
# Broker + orders
# -----------------------------
@dataclass
class Trade:
    ts: pd.Timestamp
    symbol: str
    side: str   # BUY / SELL
    qty: int
    price: float
    fees: float
    tax: float

@dataclass
class BaseOrder:
    id: int
    symbol: str
    side: str  # BUY/SELL
    qty: int
    kind: str  # 'LMT' / 'STP'
    status: str = "OPEN"
    group: Optional[str] = None  # for OCO groups

@dataclass
class LimitOrder(BaseOrder):
    limit_price: float = 0.0

@dataclass
class StopOrder(BaseOrder):
    stop_price: float = 0.0

@dataclass
class Account:
    cash: float = 1_000_000.0
    realized: float = 0.0
    positions: Dict[str, int] = field(default_factory=dict)
    avg_price: Dict[str, float] = field(default_factory=dict)

    fee_rate_buy: float = 0.001425
    fee_rate_sell: float = 0.001425
    tax_rate_sell: float = 0.0030
    allow_short: bool = False

    trades: List[Trade] = field(default_factory=list)
    open_orders: List[BaseOrder] = field(default_factory=list)
    next_order_id: int = 1

    def equity(self, last_prices: Dict[str, float]) -> float:
        eq = self.cash + self.realized
        for sym, qty in self.positions.items():
            eq += qty * float(last_prices.get(sym, 0.0))
        return eq

    def unrealized(self, last_prices: Dict[str, float]) -> float:
        upl = 0.0
        for sym, qty in self.positions.items():
            upl += qty * (float(last_prices.get(sym, 0.0)) - float(self.avg_price.get(sym, 0.0)))
        return upl

    def _fill(self, symbol: str, side: str, qty: int, price: float, ts: pd.Timestamp):
        if qty <= 0 or price is None or np.isnan(price):
            return
        pos = int(self.positions.get(symbol, 0))
        ap = float(self.avg_price.get(symbol, 0.0))
        price = float(price)
        gross = qty * price

        if side == "BUY":
            fees = gross * self.fee_rate_buy
            tax = 0.0
            self.cash -= (gross + fees)
            new_qty = pos + qty
            self.avg_price[symbol] = (pos * ap + gross + fees) / max(new_qty, 1)
            self.positions[symbol] = new_qty
        else:
            fees = gross * self.fee_rate_sell
            tax = gross * self.tax_rate_sell
            proceeds = gross - fees - tax
            self.cash += proceeds
            new_qty = pos - qty
            if pos >= 0:
                close_qty = min(qty, max(pos, 0))
                self.realized += (proceeds if qty <= pos else (qty * price - fees - tax)) - close_qty * ap
            else:
                close_qty = min(qty, -pos)
                self.realized += close_qty * (ap - price) - (fees + tax)
            self.positions[symbol] = new_qty
            if self.positions[symbol] == 0:
                self.avg_price[symbol] = 0.0

        self.trades.append(Trade(ts=ts, symbol=symbol, side=side, qty=qty, price=price, fees=fees, tax=tax))

    def market(self, symbol: str, side: str, qty: int, price: float, ts: pd.Timestamp):
        if side == "SELL" and not self.allow_short and self.positions.get(symbol, 0) - qty < 0:
            return
        self._fill(symbol, side, qty, price, ts)

    def place_limit(self, symbol: str, side: str, qty: int, limit_price: float, group: Optional[str]=None):
        o = LimitOrder(id=self.next_order_id, symbol=symbol, side=side, qty=qty, kind="LMT",
                       limit_price=float(limit_price), group=group)
        self.next_order_id += 1
        self.open_orders.append(o)
        return o.id

    def place_stop(self, symbol: str, side: str, qty: int, stop_price: float, group: Optional[str]=None):
        o = StopOrder(id=self.next_order_id, symbol=symbol, side=side, qty=qty, kind="STP",
                      stop_price=float(stop_price), group=group)
        self.next_order_id += 1
        self.open_orders.append(o)
        return o.id

    def place_bracket_sell(self, symbol: str, qty: int, take_profit_px: float, stop_loss_px: float, group: Optional[str]=None):
        group = group or f"OCO-{self.next_order_id}"
        lid = self.place_limit(symbol, "SELL", qty, take_profit_px, group=group)
        sid = self.place_stop(symbol, "SELL", qty, stop_loss_px, group=group)
        return group, (lid, sid)

    def cancel_order(self, oid: int):
        self.open_orders = [o for o in self.open_orders if o.id != oid]

    def cancel_group(self, group: str):
        self.open_orders = [o for o in self.open_orders if o.group != group]

    def _consume(self, oid: int):
        self.open_orders = [o for o in self.open_orders if o.id != oid]

    def _oco_cancel_siblings(self, group: Optional[str], filled_oid: int):
        if not group:
            return
        remain = []
        for o in self.open_orders:
            if o.group == group and o.id != filled_oid:
                continue
            remain.append(o)
        self.open_orders = remain

    def match(self, symbol: str, cur_price: float, ts: pd.Timestamp):
        for o in list(self.open_orders):
            if o.symbol != symbol or o.status != "OPEN":
                continue
            if isinstance(o, LimitOrder):
                if (o.side == "BUY" and cur_price <= o.limit_price) or (o.side == "SELL" and cur_price >= o.limit_price):
                    if o.side == "SELL" and not self.allow_short and self.positions.get(symbol, 0) - o.qty < 0:
                        continue
                    self._fill(symbol, o.side, o.qty, float(cur_price), ts)
                    o.status = "FILLED"
                    self._consume(o.id)
                    self._oco_cancel_siblings(o.group, o.id)
            elif isinstance(o, StopOrder):
                if (o.side == "BUY" and cur_price >= o.stop_price) or (o.side == "SELL" and cur_price <= o.stop_price):
                    if o.side == "SELL" and not self.allow_short and self.positions.get(symbol, 0) - o.qty < 0:
                        continue
                    self._fill(symbol, o.side, o.qty, float(cur_price), ts)
                    o.status = "FILLED"
                    self._consume(o.id)
                    self._oco_cancel_siblings(o.group, o.id)

# -----------------------------
# Strategy
# -----------------------------
class Strategy:
    name = "Base"
    def reset(self): pass
    def on_bar(self, symbol: str, bar: pd.Series, hist: pd.DataFrame, acct: Account): pass

class SmaCrossStrategy(Strategy):
    name = "SMA Cross"
    def __init__(self, fast=5, slow=20, trade_qty=1000, bracket_tp_pct=0.02, bracket_sl_pct=0.01):
        self.fast = fast
        self.slow = slow
        self.qty = trade_qty
        self.tp = bracket_tp_pct
        self.sl = bracket_sl_pct
        self.last_signal: Optional[str] = None
    def reset(self):
        self.last_signal = None
    def on_bar(self, symbol: str, bar: pd.Series, hist: pd.DataFrame, acct: Account):
        if len(hist) < self.slow:
            return
        fast_sma = hist["close"].tail(self.fast).mean()
        slow_sma = hist["close"].tail(self.slow).mean()
        price = float(bar["close"])
        ts = pd.to_datetime(bar["ts"])
        pos = acct.positions.get(symbol, 0)
        if fast_sma > slow_sma and self.last_signal != "LONG":
            if pos <= 0:
                if pos < 0:
                    acct.market(symbol, "BUY", min(self.qty, -pos), price, ts)
                acct.market(symbol, "BUY", self.qty, price, ts)
                acct.place_bracket_sell(symbol, self.qty,
                                        take_profit_px=price*(1+self.tp),
                                        stop_loss_px=price*(1-self.sl))
            self.last_signal = "LONG"
        elif fast_sma < slow_sma and self.last_signal != "FLAT":
            if pos > 0:
                acct.market(symbol, "SELL", min(self.qty, pos), price, ts)
                acct.open_orders = [o for o in acct.open_orders if not (o.symbol==symbol and o.side=="SELL")]
            self.last_signal = "FLAT"

# -----------------------------
# App state & UI
# -----------------------------
def ensure_state():
    s = st.session_state
    s.setdefault("db_path", "D:/專題/測試1/db/market.db")
    s.setdefault("mode", "1m")
    s.setdefault("symbols", ["2330"])
    s.setdefault("trade_date", date(2024,1,3))
    s.setdefault("idx", 0)
    s.setdefault("dfs", {})
    s.setdefault("acct", Account())
    s.setdefault("playing", False)
    s.setdefault("primary", "2330")
    s.setdefault("strategy_on", False)
    s.setdefault("strategy_name", "SMA Cross")
    s.setdefault("strat_fast", 5)
    s.setdefault("strat_slow", 20)
    s.setdefault("strat_qty", 1000)
    s.setdefault("strat_tp", 2.0)
    s.setdefault("strat_sl", 1.0)
    # Performance knobs
    s.setdefault("render_mode", "輕量(收盤線)")  # or "K線(Plotly)"
    s.setdefault("advance_per_frame", 5)
    s.setdefault("fps", 10)
    s.setdefault("max_points", 1200)
    # Downloader defaults
    s.setdefault("dl_symbol", "2330")
    s.setdefault("dl_date", date(2024,1,3))
    s.setdefault("dl_start", date(2024,1,2))
    s.setdefault("dl_end", date(2024,1,5))

ensure_state()

st.sidebar.header("資料與回放")
st.session_state.db_path = st.sidebar.text_input("SQLite 路徑", value=st.session_state.db_path)
norm_p = _norm_path(st.session_state.db_path)
resolved_p = _resolve_db_path(norm_p)
st.sidebar.caption(f"輸入: {norm_p}")
st.sidebar.caption(f"解析後路徑: {resolved_p if resolved_p else '(找不到)'}")
st.sidebar.caption(f"檔案存在: {os.path.isfile(resolved_p) if resolved_p else False}")

if st.sidebar.button("測試連線"):
    try:
        with _connect_ro(st.session_state.db_path) as conn:
            tbls = pd.read_sql("SELECT name FROM sqlite_master WHERE type='table'", conn)["name"].tolist()
        st.sidebar.success("連線成功，表：" + ", ".join(tbls[:8]))
    except Exception as e:
        st.sidebar.error(f"連線失敗：{e}")

# ---- Shioaji downloader ----
with st.sidebar.expander("資料下載（Shioaji）", expanded=True):
    if not HAVE_SJ:
        st.warning("未安裝 shioaji，請在終端機執行：pip install -U shioaji")
    api_key_input = st.text_input("API Key（留空使用環境變數/Secrets）", value=os.getenv("SHIOAJI_API_KEY", ""))
    secret_input = st.text_input("Secret Key（留空使用環境變數/Secrets）", value=os.getenv("SHIOAJI_SECRET_KEY",""), type="password")
    if not api_key_input:
        api_key_input = st.secrets.get("shioaji", {}).get("api_key", "") if hasattr(st, "secrets") else ""
    if not secret_input:
        secret_input = st.secrets.get("shioaji", {}).get("secret_key", "") if hasattr(st, "secrets") else ""

    st.text_input("標的", value=st.session_state.dl_symbol, key="dl_symbol")
    st.date_input("單日（tick / kbars）", value=st.session_state.dl_date,  key="dl_date")
    st.date_input("起始日（區間 K）",   value=st.session_state.dl_start, key="dl_start")
    st.date_input("結束日（不含當日）", value=st.session_state.dl_end,   key="dl_end")
    col_dl1, col_dl2, col_dl3 = st.columns(3)
    def _sj_login_checked():
        if not HAVE_SJ:
            st.error("尚未安裝 shioaji")
            return None
        if not api_key_input or not secret_input:
            st.error("缺少 API Key / Secret Key")
            return None
        try:
            api = sj_login(api_key_input, secret_input)
            return api
        except Exception as e:
            st.error(f"登入失敗：{e}")
            return None

    if col_dl1.button("下載當日 tick"):
        api = _sj_login_checked()
        if api:
            try:
                conn = _connect_rw(st.session_state.db_path)
                ensure_schema(conn)
                d = st.session_state.dl_date.strftime("%Y-%m-%d")
                with st.spinner(f"抓取 {st.session_state.dl_symbol} {d} ticks ..."):
                    df = fetch_ticks(api, st.session_state.dl_symbol, d)
                    n = insert_ticks(conn, st.session_state.dl_symbol, d, df)
                st.success(f"完成：{st.session_state.dl_symbol} {d} ticks +{n}")
            except Exception as e:
                st.error(f"下載失敗：{e}")
            finally:
                try:
                    api.logout()
                except Exception:
                    pass
                try:
                    conn.close()
                except Exception:
                    pass

    if col_dl2.button("下載當日 1m K"):
        api = _sj_login_checked()
        if api:
            try:
                conn = _connect_rw(st.session_state.db_path)
                ensure_schema(conn)
                s = st.session_state.dl_date.strftime("%Y-%m-%d")
                e = (st.session_state.dl_date + timedelta(days=1)).strftime("%Y-%m-%d")
                with st.spinner(f"抓取 {st.session_state.dl_symbol} {s} 1m K ..."):
                    df = fetch_kbars_1m(api, st.session_state.dl_symbol, s, e)
                    n = insert_kbars(conn, st.session_state.dl_symbol, df)
                st.success(f"完成：{st.session_state.dl_symbol} {s} 1m K +{n}")
            except Exception as e:
                st.error(f"下載失敗：{e}")
            finally:
                try:
                    api.logout()
                except Exception:
                    pass
                try:
                    conn.close()
                except Exception:
                    pass

    if col_dl3.button("下載區間 1m K"):
        api = _sj_login_checked()
        if api:
            try:
                conn = _connect_rw(st.session_state.db_path)
                ensure_schema(conn)
                d0 = st.session_state.dl_start
                d1 = st.session_state.dl_end
                cur = d0
                total = 0
                while cur < d1:
                    s = cur.strftime("%Y-%m-%d")
                    e = (cur + timedelta(days=1)).strftime("%Y-%m-%d")
                    with st.spinner(f"抓取 {st.session_state.dl_symbol} {s} 1m K ..."):
                        df = fetch_kbars_1m(api, st.session_state.dl_symbol, s, e)
                        n = insert_kbars(conn, st.session_state.dl_symbol, df)
                        total += n
                    cur = cur + timedelta(days=1)
                st.success(f"完成：{st.session_state.dl_symbol} {d0}~{d1} 1m K 共 +{total}")
            except Exception as e:
                st.error(f"下載失敗：{e}")
            finally:
                try:
                    api.logout()
                except Exception:
                    pass
                try:
                    conn.close()
                except Exception:
                    pass

# ----- Core controls below
st.session_state.mode = st.sidebar.radio("資料模式", ["1m","tick"], index=0, horizontal=True)
if st.session_state.mode == "1m":
    syms = st.sidebar.text_input("商品（逗號分隔）", value=",".join(st.session_state.symbols))
    st.session_state.symbols = [s.strip() for s in syms.split(",") if s.strip()]
    st.session_state.primary = st.sidebar.selectbox("主圖商品", st.session_state.symbols, index=0)
else:
    st.session_state.primary = st.sidebar.text_input("商品", value=st.session_state.primary)
    st.session_state.symbols = [st.session_state.primary]

st.session_state.trade_date = st.sidebar.date_input("交易日", value=st.session_state.trade_date)

# ---- Performance settings
st.sidebar.header("效能設定")
st.session_state.render_mode = st.sidebar.selectbox("渲染模式", ["輕量(收盤線)", "K線(Plotly)"],
                                                    index=0 if st.session_state.render_mode not in ["輕量(收盤線)","K線(Plotly)"] else ["輕量(收盤線)","K線(Plotly)"].index(st.session_state.render_mode))
st.session_state.advance_per_frame = st.sidebar.slider("每次前進根數", 1, 60, st.session_state.advance_per_frame)
st.session_state.fps = st.sidebar.slider("每秒更新次數 (FPS)", 1, 30, st.session_state.fps)
st.session_state.max_points = st.sidebar.slider("Downsample 上限點數", 300, 5000, st.session_state.max_points, step=100)

st.sidebar.header("交易設定")
acct: Account = st.session_state.acct
acct.allow_short = st.sidebar.checkbox("允許放空", value=acct.allow_short)
acct.fee_rate_buy = st.sidebar.number_input("手續費(買)", min_value=0.0, value=float(acct.fee_rate_buy), step=0.0001, format="%.6f")
acct.fee_rate_sell = st.sidebar.number_input("手續費(賣)", min_value=0.0, value=float(acct.fee_rate_sell), step=0.0001, format="%.6f")
acct.tax_rate_sell = st.sidebar.number_input("證交稅(賣)", min_value=0.0, value=float(acct.tax_rate_sell), step=0.0005, format="%.6f")
reset_acct = st.sidebar.button("重置帳戶（100萬現金）")
if reset_acct:
    st.session_state.acct = Account(fee_rate_buy=acct.fee_rate_buy, fee_rate_sell=acct.fee_rate_sell,
                                    tax_rate_sell=acct.tax_rate_sell, allow_short=acct.allow_short)
    st.success("帳戶已重置")

st.sidebar.header("策略回測")
st.session_state.strategy_on = st.sidebar.checkbox("啟用策略", value=st.session_state.strategy_on)
st.session_state.strategy_name = st.sidebar.selectbox("策略", ["SMA Cross"], index=0)
st.session_state.strat_fast = st.sidebar.number_input("快線 SMA 期數", 2, 100, st.session_state.strat_fast)
st.session_state.strat_slow = st.sidebar.number_input("慢線 SMA 期數", 2, 300, st.session_state.strat_slow)
st.session_state.strat_qty  = st.sidebar.number_input("下單口數", 1, 1_000_000, st.session_state.strat_qty, step=100)
st.session_state.strat_tp   = st.sidebar.number_input("停利 %", 0.1, 50.0, st.session_state.strat_tp, step=0.1)
st.session_state.strat_sl   = st.sidebar.number_input("停損 %", 0.1, 50.0, st.session_state.strat_sl, step=0.1)

# Data loader
if st.sidebar.button("載入資料"):
    dfs = {}
    try:
        if st.session_state.mode == "1m":
            for sym in st.session_state.symbols:
                df = load_kbars(st.session_state.db_path, sym, str(st.session_state.trade_date))
                dfs[sym] = df
        else:
            sym = st.session_state.primary
            dfs[sym] = load_ticks(st.session_state.db_path, sym, str(st.session_state.trade_date))
        st.session_state.dfs = dfs
        st.session_state.idx = 0
        st.session_state.playing = False
    except Exception as e:
        st.error(f"載入失敗：{e}")

# ------- playback controls
colA, colB, colC = st.columns([1,1,1])
if colA.button("⏮ 重頭"):
    st.session_state.idx = 0
if colB.button("⏸ 暫停"):
    st.session_state.playing = False
if colC.button("▶️ 播放"):
    st.session_state.playing = True

if st.session_state.playing and HAVE_AUTOR and st.session_state.dfs:
    interval_ms = int(1000 / max(st.session_state.fps, 1))
    st_autorefresh(interval=interval_ms, key="autorefresh_key", limit=None)

# helpers
def current_views(dfs: Dict[str, pd.DataFrame], idx: int) -> Dict[str, pd.DataFrame]:
    out = {}
    for sym, df in dfs.items():
        if df is None or df.empty:
            out[sym] = pd.DataFrame()
        else:
            n = min(idx, len(df))
            out[sym] = df.iloc[:max(n,1)]
    return out

def step_once():
    if not st.session_state.dfs:
        return None
    st.session_state.idx = min(
        max(len(df) for df in st.session_state.dfs.values() if df is not None),
        st.session_state.idx + int(st.session_state.advance_per_frame)
    )

def downsample(df: pd.DataFrame, max_points: int) -> pd.DataFrame:
    if df is None or df.empty:
        return df
    if len(df) <= max_points:
        return df
    stride = int(np.ceil(len(df) / max_points))
    return df.iloc[::stride]

# main area
st.title("回放模擬交易 PRO（SQLite + Shioaji 下載）")
dfs = st.session_state.dfs
if not dfs:
    st.info("請先『載入資料』或用左側『資料下載（Shioaji）』先補資料。")
else:
    if st.session_state.playing:
        step_once()

    views = current_views(dfs, st.session_state.idx)
    primary = st.session_state.primary
    acct = st.session_state.acct

    # ---- chart primary
    dfp = views.get(primary, pd.DataFrame())
    if st.session_state.mode == "1m":
        st.subheader(f"{primary} {st.session_state.trade_date} 1 分鐘 K（{len(dfp)} 根）")
        if not dfp.empty:
            df_plot = downsample(dfp, st.session_state.max_points)
            if st.session_state.render_mode == "K線(Plotly)" and HAVE_PLOTLY and {"open","high","low","close"}.issubset(df_plot.columns):
                fig = go.Figure()
                fig.add_trace(go.Candlestick(
                    x=pd.to_datetime(df_plot["ts"]),
                    open=df_plot["open"], high=df_plot["high"], low=df_plot["low"], close=df_plot["close"]
                ))
                fig.update_layout(height=520, xaxis_rangeslider_visible=False)
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.line_chart(df_plot.set_index("ts")["close"])
            cur_price = float(dfp.iloc[-1]["close"])
            cur_ts = pd.to_datetime(dfp.iloc[-1]["ts"])
        else:
            st.warning("主圖無資料")
            cur_price, cur_ts = None, None
    else:
        st.subheader(f"{primary} {st.session_state.trade_date} tick（{len(dfp)} 筆）")
        if not dfp.empty:
            df_plot = downsample(dfp[["ts","price"]], st.session_state.max_points)
            st.line_chart(df_plot.set_index("ts")["price"])
            cur_price = float(dfp.iloc[-1]["price"])
            cur_ts = pd.to_datetime(dfp.iloc[-1]["ts"])
        else:
            st.warning("主圖無資料")
            cur_price, cur_ts = None, None

    # ---- strategy hook (1m only)
    if st.session_state.strategy_on and st.session_state.mode == "1m" and cur_price is not None:
        strat = SmaCrossStrategy(
            fast=int(st.session_state.strat_fast),
            slow=int(st.session_state.strat_slow),
            trade_qty=int(st.session_state.strat_qty),
            bracket_tp_pct=float(st.session_state.strat_tp)/100.0,
            bracket_sl_pct=float(st.session_state.strat_sl)/100.0,
        )
        hist = dfp.copy()
        if not hist.empty and len(hist) >= max(st.session_state.strat_fast, st.session_state.strat_slow):
            bar = hist.iloc[-1][["ts","close"]]
            strat.on_bar(primary, bar, hist, acct)

    # ---- match open orders across all symbols
    last_prices = {}
    for sym, vdf in views.items():
        if vdf is None or vdf.empty:
            continue
        lp = float(vdf.iloc[-1]["close"] if "close" in vdf.columns else vdf.iloc[-1]["price"])
        lt = pd.to_datetime(vdf.iloc[-1]["ts"])
        last_prices[sym] = lp
        acct.match(sym, lp, lt)

    # ---- order pad (primary)
    with st.expander("下單面板", expanded=True):
        c1, c2, c3 = st.columns(3)
        qty = c1.number_input("數量", 1, 1_000_000, 1000, step=100)
        if cur_price is not None:
            c1.caption("現價：" + f"{cur_price:.2f}")
        c2.write("市價單")
        if c2.button("買進 MKT") and cur_price is not None:
            acct.market(primary, "BUY", int(qty), cur_price, cur_ts)
        if c2.button("賣出 MKT") and cur_price is not None:
            acct.market(primary, "SELL", int(qty), cur_price, cur_ts)
        c3.write("限價 / 停損")
        lpx = c3.number_input("限價", min_value=0.0, value=float(cur_price if cur_price else 0.0), step=0.1, format="%.2f")
        spx = c3.number_input("停損價", min_value=0.0, value=float(cur_price if cur_price else 0.0), step=0.1, format="%.2f")
        if c3.button("掛買 LMT"):
            acct.place_limit(primary, "BUY", int(qty), float(lpx))
        if c3.button("掛賣 LMT"):
            acct.place_limit(primary, "SELL", int(qty), float(lpx))
        if c3.button("停損買 STP"):
            acct.place_stop(primary, "BUY", int(qty), float(spx))
        if c3.button("停損賣 STP"):
            acct.place_stop(primary, "SELL", int(qty), float(spx))

    with st.expander("OCO 停利/停損（Bracket for LONG）", expanded=False):
        tp_pct = st.number_input("停利 %", 0.1, 50.0, 2.0, step=0.1)
        sl_pct = st.number_input("停損 %", 0.1, 50.0, 1.0, step=0.1)
        if st.button("為主圖商品掛出 OCO（賣出）") and cur_price is not None:
            tp_px = cur_price * (1 + tp_pct/100.0)
            sl_px = cur_price * (1 - sl_pct/100.0)
            grp, ids = acct.place_bracket_sell(primary, qty=int(qty), take_profit_px=tp_px, stop_loss_px=sl_px)
            st.success(f"已下 OCO 組 {grp}: TP={tp_px:.2f}, SL={sl_px:.2f}")

    # ---- open orders table
    st.subheader("未成交委託")
    if acct.open_orders:
        odf = pd.DataFrame([{
            "id": o.id, "symbol": o.symbol, "side": o.side, "kind": o.kind,
            "price": getattr(o, "limit_price", getattr(o, "stop_price", None)),
            "qty": o.qty, "group": o.group, "status": o.status
        } for o in acct.open_orders])
        st.dataframe(odf, use_container_width=True)
        cc1, cc2 = st.columns(2)
        cancel_id = cc1.number_input("取消委託 ID", min_value=0, value=0, step=1)
        if cc1.button("取消單") and cancel_id > 0:
            acct.cancel_order(int(cancel_id))
        cancel_grp = cc2.text_input("取消 OCO 組", value="")
        if cc2.button("取消整組") and cancel_grp.strip():
            acct.cancel_group(cancel_grp.strip())
    else:
        st.caption("無")

    # ---- metrics
    upl = acct.unrealized(last_prices)
    eq = acct.equity(last_prices)
    pos_str = ", ".join([f"{s}:{q}@{acct.avg_price.get(s,0):.2f}" for s,q in acct.positions.items() if q!=0]) or "無"

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("現金", f"{acct.cash:,.0f}")
    m2.metric("已實現", f"{acct.realized:,.0f}")
    m3.metric("未實現", f"{upl:,.0f}")
    m4.metric("權益", f"{eq:,.0f}")
    m5.metric("持倉", pos_str)

    # ---- trades log
    with st.expander("成交明細 / 匯出 CSV"):
        if acct.trades:
            tdf = pd.DataFrame([t.__dict__ for t in acct.trades])
            st.dataframe(tdf, use_container_width=True)
            csv = tdf.to_csv(index=False).encode("utf-8-sig")
            st.download_button("下載成交.csv", data=csv, file_name="trades.csv", mime="text/csv")
        else:
            st.caption("尚無成交")

st.caption("提示：左側『資料下載（Shioaji）』可用 API 金鑰，把單日 tick、單日/區間 1m K 寫入 DB。建議路徑用絕對路徑，例如 D:/專題/測試1/db/market.db")
