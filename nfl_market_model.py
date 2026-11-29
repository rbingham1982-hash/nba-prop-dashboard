"""
nfl_market_model.py: NFL spread and total model anchored to the betting market.

Five changes from nfl_game_model.py (season-summed EPA, team as one block, built from scratch):

1. Market anchor. The closing line is the baseline. The model predicts how far the result
   lands from the line, so a final prediction is line + w * (raw - line) + conditions,
   with w fitted on past seasons. If w is near zero, the model knows nothing the line
   doesn't, and the backtest will say so.
2. Quarterback. A team's passing efficiency is adjusted by the gap between the expected
   starter's own EPA per dropback and the QBs who produced the team's recent numbers.
3. Efficiency x pace. Ratings are EPA per play and plays per game, from play-by-play,
   instead of EPA summed per game (which mixes quality with volume).
4. Cleaner inputs. Garbage time is dropped, recent games weigh more (exponential decay),
   success rate sits alongside EPA, and every rating is shrunk toward league average.
5. Conditions. Rest (short week, bye), time zones crossed, Denver's altitude, division
   games, wind and cold at outdoor stadiums.

Everything is walk-forward: a game in week W uses only plays from before week W. The
coefficients are fitted on TRAIN seasons and judged on TEST seasons the fit never saw.
"""
from __future__ import annotations

import os
import numpy as np
import pandas as pd

_PBP_URL = "https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_{y}.parquet"
_CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".cache", "pbp")
_COLS = ["game_id", "season", "week", "season_type", "posteam", "defteam", "home_team", "away_team",
         "play_type", "epa", "success", "wp", "qtr", "qb_dropback", "passer_player_id",
         "rusher_player_id", "qb_scramble"]

HALF_LIFE_GAMES = 6.0      # a game 6 games back counts half as much as the latest one
PRIOR_SEASON_W = 0.5       # extra discount on last season's games
SHRINK_PLAYS = 250         # pseudo-plays of league average mixed into each team rating
SHRINK_DROPBACKS = 150     # pseudo-dropbacks mixed into each QB rating
QB_PRIOR_DELTA = -0.08     # a QB with no history starts this far below league EPA/dropback

TRAIN = list(range(2019, 2025))
TEST = [2025, 2026]

_TZ = {"ARI": -7, "LA": -8, "LAR": -8, "LAC": -8, "SD": -8, "SF": -8, "SEA": -8, "LV": -8, "OAK": -8,
       "DEN": -7, "KC": -6, "CHI": -6, "DAL": -6, "GB": -6, "HOU": -6, "MIN": -6, "NO": -6, "TEN": -6}
_tz = lambda t: _TZ.get(t, -5)

_mem: dict = {}


# ── data ───────────────────────────────────────────────────────────────────

def pbp(season: int, refresh: bool = False) -> pd.DataFrame:
    """Scrimmage plays for one season, cached under .cache/pbp (re-downloadable)."""
    os.makedirs(_CACHE, exist_ok=True)
    p = os.path.join(_CACHE, f"pbp_{season}.parquet")
    if refresh or not os.path.exists(p):
        pd.read_parquet(_PBP_URL.format(y=season), columns=_COLS).to_parquet(p)
    return pd.read_parquet(p)


def _plays(seasons) -> pd.DataFrame:
    key = ("plays", tuple(seasons))
    if key in _mem:
        return _mem[key]
    df = pd.concat([pbp(s) for s in seasons], ignore_index=True)
    df = df[(df.season_type == "REG") & df.play_type.isin(["pass", "run"]) & df.epa.notna()
            & df.posteam.notna()].copy()
    # Garbage time: the outcome is settled, so the plays say little about team quality.
    df["clean"] = df.wp.between(0.10, 0.90) | ((df.qtr <= 2) & df.wp.between(0.025, 0.975))
    df["qb"] = df.passer_player_id.where(df.passer_player_id.notna(), df.rusher_player_id)
    df.loc[df.qb_dropback != 1, "qb"] = None
    _mem[key] = df
    return df


def _team_games(seasons) -> pd.DataFrame:
    """One row per team-game: pace, and clean-play efficiency for and against."""
    key = ("tg", tuple(seasons))
    if key in _mem:
        return _mem[key]
    df = _plays(seasons)
    c = df[df.clean]
    pace = df.groupby(["season", "week", "game_id", "posteam"]).size().rename("plays")
    off = c.groupby(["season", "week", "game_id", "posteam"]).agg(
        n=("epa", "size"), epa=("epa", "sum"), sr=("success", "sum"),
        db=("qb_dropback", "sum"), db_epa=("epa", lambda x: x[c.loc[x.index, "qb_dropback"] == 1].sum()))
    tg = off.join(pace).reset_index().rename(columns={"posteam": "team"})
    opp = c.groupby(["game_id", "defteam"]).agg(d_n=("epa", "size"), d_epa=("epa", "sum"), d_sr=("success", "sum"))
    opp_pace = df.groupby(["game_id", "defteam"]).size().rename("d_plays")
    opp = opp.join(opp_pace).reset_index().rename(columns={"defteam": "team"})
    tg = tg.merge(opp, on=["game_id", "team"], how="left")
    _mem[key] = tg
    return tg


def _qb_games(seasons) -> pd.DataFrame:
    key = ("qbg", tuple(seasons))
    if key in _mem:
        return _mem[key]
    df = _plays(seasons)
    q = df[df.clean & df.qb.notna()].groupby(["season", "week", "posteam", "qb"]).agg(
        db=("epa", "size"), epa=("epa", "sum")).reset_index()
    _mem[key] = q
    return q


# ── walk-forward ratings ───────────────────────────────────────────────────

def _decay(rows: pd.DataFrame, season: int, week: int) -> np.ndarray:
    """Weight per row: half-life in games back (by team), extra discount for last season."""
    order = rows.groupby("team").cumcount(ascending=False).to_numpy()
    w = 0.5 ** (order / HALF_LIFE_GAMES)
    return w * np.where(rows.season.to_numpy() < season, PRIOR_SEASON_W, 1.0)


def ratings(season: int, week: int) -> dict:
    """Team ratings from plays before (season, week): this season plus last."""
    key = ("R", season, week)
    if key in _mem:
        return _mem[key]
    tg = _team_games([season - 1, season] if season - 1 >= 2018 else [season])
    rows = tg[(tg.season < season) | (tg.week < week)]
    rows = rows[rows.season >= season - 1].sort_values(["team", "season", "week"])
    if rows.empty:
        return {}
    rows = rows.assign(w=_decay(rows, season, week))
    lg_epa = rows.epa.sum() / rows.n.sum()
    lg_sr = rows.sr.sum() / rows.n.sum()
    lg_db = rows.db_epa.sum() / max(rows.db.sum(), 1)
    lg_pace = rows.plays.mean()
    out = {"_lg": dict(epa=lg_epa, sr=lg_sr, db=lg_db, pace=lg_pace)}
    K = SHRINK_PLAYS
    for t, g in rows.groupby("team"):
        w = g.w.to_numpy()
        n, dn = (w * g.n).sum(), (w * g.d_n).sum()
        out[t] = dict(
            off=((w * g.epa).sum() + K * lg_epa) / (n + K),
            dfn=((w * g.d_epa).sum() + K * lg_epa) / (dn + K),
            osr=((w * g.sr).sum() + K * lg_sr) / (n + K),
            dsr=((w * g.d_sr).sum() + K * lg_sr) / (dn + K),
            pace=((w * g.plays).sum() + 3 * lg_pace) / (w.sum() + 3),
            dpace=((w * g.d_plays).sum() + 3 * lg_pace) / (w.sum() + 3),
            pass_share=(w * g.db).sum() / max(n, 1),
        )
    # QBs: shrunk EPA per dropback, and the dropback-weighted QB mix behind each team's numbers.
    qg = _qb_games([season - 1, season] if season - 1 >= 2018 else [season])
    qg = qg[((qg.season < season) | (qg.week < week)) & (qg.season >= season - 1)]
    qall = _qb_games([s for s in range(max(2018, season - 3), season + 1)])
    qall = qall[(qall.season < season) | (qall.week < week)]
    qall = qall.assign(w=np.where(qall.season < season, PRIOR_SEASON_W, 1.0))
    qa = qall.groupby("qb").apply(lambda g: pd.Series({"db": (g.w * g.db).sum(), "epa": (g.w * g.epa).sum()}),
                                  include_groups=False)
    prior = lg_db + QB_PRIOR_DELTA
    qv = ((qa.epa + SHRINK_DROPBACKS * prior) / (qa.db + SHRINK_DROPBACKS)).to_dict()
    out["_qb"] = qv
    out["_qb_prior"] = prior
    mix = {}
    for t, g in qg.sort_values(["season", "week"]).groupby("posteam"):
        g = g.assign(team=t)
        gw = _decay(g.assign(team=t), season, week) if len(g) else np.array([])
        vals = g.qb.map(lambda q: qv.get(q, prior)).to_numpy()
        wts = gw * g.db.to_numpy()
        mix[t] = float((vals * wts).sum() / wts.sum()) if wts.sum() else prior
    out["_mix"] = mix
    _mem[key] = out
    return out


def _qb_adj(R: dict, team: str, qb_id) -> float:
    """EPA/play change to a team's offence when qb_id starts instead of its recent QB mix."""
    if not qb_id or team not in R or team not in R["_mix"]:
        return 0.0
    v = R["_qb"].get(qb_id, R["_qb_prior"])
    return (v - R["_mix"][team]) * R[team]["pass_share"]


# ── features ───────────────────────────────────────────────────────────────

def _features(g: pd.Series, R: dict, home_qb=None, away_qb=None) -> dict | None:
    h, a = g.home_team, g.away_team
    if h not in R or a not in R:
        return None
    lg = R["_lg"]
    hq = _qb_adj(R, h, home_qb if home_qb is not None else g.get("home_qb_id"))
    aq = _qb_adj(R, a, away_qb if away_qb is not None else g.get("away_qb_id"))
    he = R[h]["off"] + hq + R[a]["dfn"] - lg["epa"]
    ae = R[a]["off"] + aq + R[h]["dfn"] - lg["epa"]
    hs = R[h]["osr"] + R[a]["dsr"] - lg["sr"]
    as_ = R[a]["osr"] + R[h]["dsr"] - lg["sr"]
    hp = (R[h]["pace"] + R[a]["dpace"]) / 2
    ap = (R[a]["pace"] + R[h]["dpace"]) / 2
    outdoor = g.get("roof") not in ("dome", "closed")
    wind = float(g.wind) if outdoor and pd.notna(g.get("wind")) else 0.0
    temp = float(g.temp) if outdoor and pd.notna(g.get("temp")) else 60.0
    hr, ar = float(g.get("home_rest", 7) or 7), float(g.get("away_rest", 7) or 7)
    tzd = _tz(h) - _tz(a)
    return dict(he=he, ae=ae, hs=hs, as_=as_, hp=hp, ap=ap, hq=hq, aq=aq,
                rest=np.clip(hr - ar, -7, 7), h_short=float(hr <= 4), a_short=float(ar <= 4),
                h_bye=float(hr >= 13), a_bye=float(ar >= 13), tz=tzd, east_trip=float(tzd >= 2),
                alt=float(h == "DEN"), div=float(g.get("div_game", 0) or 0),
                wind=wind, cold=max(0.0, 40.0 - temp), dome=float(not outdoor))


def frame(seasons) -> pd.DataFrame:
    """Walk-forward features for every regular-season game in `seasons`."""
    import nfl_game_model as gm
    s = gm.schedule()
    s = s[(s.season.isin(seasons)) & (s.game_type == "REG")]
    rows = []
    for (season, week), wk in s.groupby(["season", "week"]):
        R = ratings(int(season), int(week))
        if not R:
            continue
        for _, g in wk.iterrows():
            f = _features(g, R)
            if f is None:
                continue
            rows.append({**f, "season": int(season), "week": int(week), "game_id": g.game_id,
                         "home_team": g.home_team, "away_team": g.away_team,
                         "spread_line": g.spread_line, "total_line": g.total_line,
                         "hs_pts": g.home_score, "as_pts": g.away_score})
    return pd.DataFrame(rows)


# ── fit ────────────────────────────────────────────────────────────────────

MARGIN_X = ["rest", "h_short", "a_short", "h_bye", "a_bye", "east_trip", "alt", "div"]
TOTAL_X = ["wind", "cold", "dome", "div", "h_short", "a_short"]


def _ols(X, y, ridge=1.0):
    X = np.column_stack([X, np.ones(len(X))])
    I = np.eye(X.shape[1]); I[-1, -1] = 0
    return np.linalg.solve(X.T @ X + ridge * I, X.T @ y)


def fit(train=TRAIN) -> dict:
    """Points model on team-games, then the market-anchored residual models."""
    F = frame(train).dropna(subset=["hs_pts", "as_pts", "spread_line", "total_line"])
    # Points per team-game from expected EPA/play, success rate and plays (and home field).
    pts_X = np.vstack([
        np.column_stack([F.he, F.hs, F.hp, F.he * F.hp, np.ones(len(F))]),
        np.column_stack([F.ae, F.as_, F.ap, F.ae * F.ap, np.zeros(len(F))])])
    pts_y = np.concatenate([F.hs_pts, F.as_pts])
    bp = _ols(pts_X, pts_y, ridge=0.1)
    F = _raw(F, bp)
    # Margin: actual - line on (raw - line) plus conditions.
    Xm = np.column_stack([F.raw_m - F.spread_line] + [F[c] for c in MARGIN_X])
    bm = _ols(Xm, (F.hs_pts - F.as_pts) - F.spread_line, ridge=5.0)
    Xt = np.column_stack([F.raw_t - F.total_line] + [F[c] for c in TOTAL_X])
    bt = _ols(Xt, (F.hs_pts + F.as_pts) - F.total_line, ridge=5.0)
    return {"pts": bp.tolist(), "margin": bm.tolist(), "total": bt.tolist(), "n": len(F), "train": list(train)}


def _raw(F: pd.DataFrame, bp) -> pd.DataFrame:
    b = np.array(bp)
    hp = np.column_stack([F.he, F.hs, F.hp, F.he * F.hp, np.ones(len(F)), np.ones(len(F))]) @ b
    ap = np.column_stack([F.ae, F.as_, F.ap, F.ae * F.ap, np.zeros(len(F)), np.ones(len(F))]) @ b
    return F.assign(raw_h=hp, raw_a=ap, raw_m=hp - ap, raw_t=hp + ap)


def predict(F: pd.DataFrame, params: dict) -> pd.DataFrame:
    F = _raw(F, params["pts"])
    bm, bt = np.array(params["margin"]), np.array(params["total"])
    Xm = np.column_stack([F.raw_m - F.spread_line] + [F[c] for c in MARGIN_X] + [np.ones(len(F))])
    Xt = np.column_stack([F.raw_t - F.total_line] + [F[c] for c in TOTAL_X] + [np.ones(len(F))])
    F = F.assign(pred_m=F.spread_line + Xm @ bm, pred_t=F.total_line + Xt @ bt)
    return F.assign(edge_m=F.pred_m - F.spread_line, edge_t=F.pred_t - F.total_line,
                    pred_h=(F.pred_t + F.pred_m) / 2, pred_a=(F.pred_t - F.pred_m) / 2)


# ── evaluation ─────────────────────────────────────────────────────────────

def _rec(side, res):
    w = int(((side == res) & (res != 0)).sum()); l = int(((side != res) & (res != 0)).sum())
    p = int((res == 0).sum())
    return w, l, p


def evaluate(F: pd.DataFrame, thresholds=(0, 1, 2, 3)) -> dict:
    d = F.dropna(subset=["hs_pts", "as_pts"])
    am, at = d.hs_pts - d.as_pts, d.hs_pts + d.as_pts
    out = {"n": len(d),
           "mae_margin": (round((d.pred_m - am).abs().mean(), 3), round((d.spread_line - am).abs().mean(), 3)),
           "mae_total": (round((d.pred_t - at).abs().mean(), 3), round((d.total_line - at).abs().mean(), 3))}
    for th in thresholds:
        m = d[d.edge_m.abs() >= th]; t = d[d.edge_t.abs() >= th]
        out[f"ats>={th}"] = _rec(np.sign(m.edge_m), np.sign((m.hs_pts - m.as_pts) - m.spread_line))
        out[f"ou>={th}"] = _rec(np.sign(t.edge_t), np.sign((t.hs_pts + t.as_pts) - t.total_line))
    return out


# ── this week ──────────────────────────────────────────────────────────────

def predict_week(season: int, week: int, params: dict, starters: dict | None = None,
                 wind: dict | None = None, from_date: str | None = None) -> pd.DataFrame:
    """
    Predictions for an upcoming week. `starters` maps team -> expected QB gsis id (overrides
    the schedule's listed QB); `wind` maps "AWAY@HOME" -> forecast mph for outdoor games.
    """
    import nfl_game_model as gm
    s = gm.schedule()
    s = s[(s.season == season) & (s.week == week)]
    if from_date:
        s = s[s.gameday.astype(str).str[:10] >= from_date]
    R = ratings(season, week)
    rows = []
    for _, g in s.iterrows():
        g = g.copy()
        k = f"{g.away_team}@{g.home_team}"
        if wind and k in wind and wind[k] is not None:
            g["wind"] = wind[k]
        hq = (starters or {}).get(g.home_team)
        aq = (starters or {}).get(g.away_team)
        f = _features(g, R, hq, aq)
        if f is None:
            continue
        rows.append({**f, "game": k, "home_team": g.home_team, "away_team": g.away_team,
                     "spread_line": g.spread_line, "total_line": g.total_line,
                     "hs_pts": g.home_score, "as_pts": g.away_score})
    return predict(pd.DataFrame(rows), params)
