"""
NBA Player Tracker - Points, Rebounds, Assists, 3-Pointers Made
Last 10, 15 or all games: minimum, average and milestone hit rates.
Data: ESPN public (unofficial) endpoints. No API key needed.
"""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from math import log, prod
from statistics import median
from unicodedata import normalize
from zoneinfo import ZoneInfo

import altair as alt
import pandas as pd
import requests
import streamlit as st

TORONTO_TZ = ZoneInfo("America/Toronto")
SITE = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba"
WEB = "https://site.web.api.espn.com/apis/common/v3/sports/basketball/nba"
STATS = ["PTS", "REB", "AST", "3PM"]
COMBOS = {"PTS+REB": ["PTS", "REB"], "PTS+AST": ["PTS", "AST"],
          "REB+AST": ["REB", "AST"], "PTS+REB+AST": ["PTS", "REB", "AST"]}


def milestones(stat, highest):
    if stat == "3PM":
        return [1, 2, 3]
    if stat in ("REB", "AST"):
        return [3, 5, 7, 10]
    if stat == "REB+AST":
        return [6, 8, 10, 12]
    return list(range(5, max(int(highest), 10) // 5 * 5 + 1, 5))  # points and combos


def with_stat(df, stat):
    df = df.copy()
    if stat in COMBOS:
        df[stat] = df[COMBOS[stat]].sum(axis=1)
    return df

st.set_page_config(page_title="NBA Tracker", page_icon="🏀", layout="wide")
st.title("🏀 NBA Player Tracker")


def get_json(url, params=None):
    r = requests.get(url, params=params, timeout=15)
    r.raise_for_status()
    return r.json()


# ── Data fetchers ─────────────────────────────────────────────────────────────
@st.cache_data(ttl=600)
def get_games(date_str):
    games = []
    for ev in get_json(f"{SITE}/scoreboard", {"dates": date_str}).get("events", []):
        sides = {c["homeAway"]: c["team"] for c in ev["competitions"][0]["competitors"]}
        tip = datetime.fromisoformat(ev["date"].replace("Z", "+00:00")).astimezone(TORONTO_TZ)
        away, home = sides["away"], sides["home"]
        games.append({
            "label": f"{away['abbreviation']} @ {home['abbreviation']} - "
                     f"{tip.strftime('%I:%M %p').lstrip('0')}",
            "teams": [(away["id"], away["abbreviation"]), (home["id"], home["abbreviation"])],
            "home": home.get("displayName", ""), "away": away.get("displayName", ""),
        })
    return games


@st.cache_data(ttl=1800)
def get_roster(team_id):
    players = []
    for a in get_json(f"{SITE}/teams/{team_id}/roster").get("athletes", []):
        injuries = a.get("injuries") or []
        players.append({
            "id": a["id"],
            "name": a["displayName"],
            "status": injuries[0].get("status", "") if injuries else "",
        })
    return players


# Lowest milestone worth a pick: anything easier usually pays very little
PICK_FLOOR = {"PTS": 10, "REB": 3, "AST": 3, "3PM": 1,
              "PTS+REB": 15, "PTS+AST": 15, "REB+AST": 6, "PTS+REB+AST": 20}


def smooth(hits, games):
    """Pull small samples toward 50%, so 10/10 is not treated as a sure thing."""
    return (hits + 1) / (games + 2)


ODDS = "https://api.the-odds-api.com/v4/sports/basketball_nba"
MARKETS = {
    "player_points_alternate": "PTS",
    "player_rebounds_alternate": "REB",
    "player_assists_alternate": "AST",
    "player_threes_alternate": "3PM",
    "player_points_rebounds_alternate": "PTS+REB",
    "player_points_assists_alternate": "PTS+AST",
    "player_rebounds_assists_alternate": "REB+AST",
    "player_points_rebounds_assists_alternate": "PTS+REB+AST",
}


def clean_name(name):
    """Same key for 'Luka Dončić' / 'Luka Doncic' and 'RJ Barrett' / 'R.J. Barrett'."""
    plain = normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    words = "".join(c for c in plain if c.isalnum() or c == " ").split()
    return "".join(w for w in words if w not in ("jr", "sr", "ii", "iii", "iv"))


def odds_call(path, key, **params):
    r = requests.get(f"{ODDS}{path}", params={"apiKey": key, **params}, timeout=20)
    if r.status_code != 200:
        # never show the URL: it contains the API key
        raise RuntimeError(f"Odds API returned {r.status_code} (401 = key problem, 429 = too many requests)")
    return r


def load_odds(games, key, stats):
    """Return {(player, stat, milestone): [prices]} and the credits left."""
    events = odds_call("/events", key).json()
    prices, left, missing = {}, None, []
    for game in games:
        event = next((e for e in events
                      if e["home_team"].split()[-1] == game["home"].split()[-1]
                      and e["away_team"].split()[-1] == game["away"].split()[-1]), None)
        if not event:
            missing.append(game["label"])
            continue
        r = odds_call(f"/events/{event['id']}/odds", key, regions="us",
                      markets=",".join(m for m, st_name in MARKETS.items() if st_name in stats),
                      oddsFormat="decimal")
        left = r.headers.get("x-requests-remaining", left)
        found = False
        for book in r.json().get("bookmakers", []):
            for market in book.get("markets", []):
                stat = MARKETS.get(market["key"])
                for o in market.get("outcomes", []):
                    if stat and o.get("name") == "Over" and o.get("point") is not None:
                        # "10+" is the same bet as Over 9.5
                        if o["point"] % 1 == 0.5:
                            k = (clean_name(o["description"]), stat, int(o["point"] + 0.5))
                            prices.setdefault(k, []).append(o["price"])
                            found = True
        if not found:
            missing.append(game["label"])
    return prices, left, missing


def best_bets(season, prices, min_rate, min_odds, stats):
    """One best-value bet per player, strongest first."""
    bets = []
    for name, (status, df_all) in season.items():
        if status == "Out" or len(df_all) < 10:
            continue
        if (datetime.now(TORONTO_TZ) - df_all["when"].iloc[0]).days > 10:
            continue
        player, best = clean_name(name.rsplit(" (", 1)[0]), None
        for stat, floor in [(k, v) for k, v in PICK_FLOOR.items() if k in stats]:
            values = with_stat(df_all, stat)[stat]
            last = values.head(10)
            for m in milestones(stat, values.max()):
                books = prices.get((player, stat, m))
                if not books or m < floor:
                    continue
                price = median(books)
                if price < min_odds or (last >= m).mean() < min_rate or (values >= m).mean() < min_rate - 0.1:
                    continue
                prob = (smooth((last >= m).sum(), len(last)) + smooth((values >= m).sum(), len(values))) / 2
                edge = prob * price - 1
                if edge > 0 and (best is None or edge > best["Edge %"] / 100):
                    best = {"Player": name, "Pick": f"{stat} {m}+", "Odds": round(price, 2),
                            "Edge %": round(edge * 100, 1),
                            "Last 10": f"{(last >= m).sum()}/{len(last)}",
                            "Season": f"{(values >= m).sum()}/{len(values)}",
                            "Books": len(books), "Status": status,
                            "Warning": "⚠️ check news" if prob - 1 / price > 0.15 else ""}
        if best:
            bets.append(best)
    return sorted(bets, key=lambda b: b["Edge %"], reverse=True)


def safest_bets(season, stats):
    """One pick per player: hit in all of the last 10 and at least 80% of the season."""
    picks = []
    for name, (status, df_all) in season.items():
        if status == "Out" or len(df_all) < 10:
            continue
        if (datetime.now(TORONTO_TZ) - df_all["when"].iloc[0]).days > 10:
            continue
        best = None
        for stat, floor in [(k, v) for k, v in PICK_FLOOR.items() if k in stats]:
            values = with_stat(df_all, stat)[stat]
            last = values.head(10)
            marks = [m for m in milestones(stat, values.max()) if m >= floor and last.min() >= m]
            if not marks:
                continue
            m = max(marks)
            hits = int((values >= m).sum())
            if hits / len(values) < 0.8:
                continue
            # how far the average sits above the milestone, compared with the usual swing
            cushion = (values.mean() - m) / max(values.std(), 1)
            key = (smooth(hits, len(values)), cushion)
            if best is None or key > best[0]:
                best = (key, {"Player": name, "Pick": f"{stat} {m}+",
                              "Season": f"{hits}/{len(values)}", "Lowest last 10": int(last.min()),
                              "Average": round(values.mean(), 1), "Status": status})
        if best:
            picks.append(best)
    return [row for _, row in sorted(picks, key=lambda x: x[0], reverse=True)]


def parlay_legs(season, prices, min_rate, stats, game_of):
    """Every priced bet that passes the hit-rate rules; prices under 1.10 add too little."""
    legs = []
    for name, (status, df_all) in season.items():
        if status == "Out" or len(df_all) < 10:
            continue
        if (datetime.now(TORONTO_TZ) - df_all["when"].iloc[0]).days > 10:
            continue
        player, team = name.rsplit(" (", 1)
        for stat in stats:
            values = with_stat(df_all, stat)[stat]
            last = values.head(10)
            for m in milestones(stat, values.max()):
                books = prices.get((clean_name(player), stat, m))
                if not books:
                    continue
                price = round(median(books), 2)
                if price < 1.10 or (last >= m).mean() < min_rate or (values >= m).mean() < min_rate - 0.1:
                    continue
                prob = (smooth((last >= m).sum(), len(last)) + smooth((values >= m).sum(), len(values))) / 2
                legs.append({"Player": name, "Pick": f"{stat} {m}+", "Odds": price, "p": prob,
                             "Game": game_of[team.rstrip(")")], "Status": status,
                             "Last 10": f"{(last >= m).sum()}/{len(last)}",
                             "Season": f"{(values >= m).sum()}/{len(values)}"})
    return legs


def build_parlay(legs, low, high, max_legs, per_game):
    """Most likely set of 2+ legs (one per player) with total odds from low to high, or None."""
    by_player = {}
    for leg in legs:
        by_player.setdefault(leg["Player"], []).append(leg)
    # states: (number of legs, total odds bucket, legs per game) -> (chance, odds, legs)
    states = {(0, 0, ()): (1.0, 1.0, [])}
    for options in by_player.values():
        new = dict(states)
        for (n, _, games), (chance, total, picked) in states.items():
            if n == max_legs:
                continue
            for leg in options:
                odds = total * leg["Odds"]
                if odds > high or games.count(leg["Game"]) >= per_game:
                    continue
                key = (n + 1, int(log(odds) * 200), tuple(sorted(games + (leg["Game"],))))
                if key not in new or chance * leg["p"] > new[key][0]:
                    new[key] = (chance * leg["p"], odds, picked + [leg])
        # keep the search small on a full day of games
        states = dict(sorted(new.items(), key=lambda x: x[1][0] ** (1 / max(log(x[1][1]), 0.05)),
                             reverse=True)[:2000])
        states[(0, 0, ())] = (1.0, 1.0, [])
    done = [v for v in states.values() if len(v[2]) >= 2 and low <= v[1] <= high]
    return max(done, key=lambda v: v[0])[2] if done else None


def parse_gamelog(data):
    """Turn ESPN's gamelog response into one row per game, newest first."""
    labels = data.get("labels", [])
    events = data.get("events", {})
    if not labels:
        return []
    missing = [s for s in ["PTS", "REB", "AST", "3PT", "MIN"] if s not in labels]
    if missing:
        raise ValueError(f"ESPN format changed, missing columns: {missing}")
    rows = {}
    for season_type in data.get("seasonTypes", []):
        title = season_type.get("displayName", "")
        if "Preseason" in title or "All-Star" in title:
            continue
        for category in season_type.get("categories", []):
            for item in category.get("events", []):
                stats = dict(zip(labels, item.get("stats", [])))
                info = events.get(item.get("eventId"), {})
                try:
                    row = {s: int(float(stats[s])) for s in ["PTS", "REB", "AST", "MIN"]}
                    row["3PM"] = int(stats["3PT"].split("-")[0])  # "made-attempted"
                except (KeyError, ValueError):
                    continue
                if row["MIN"] <= 0 or not info.get("gameDate"):
                    continue
                when = datetime.fromisoformat(info["gameDate"].replace("Z", "+00:00"))
                row["when"] = when
                row["Date"] = when.astimezone(TORONTO_TZ).strftime("%b %d")
                row["Opp"] = f"{info.get('atVs', '')} {info.get('opponent', {}).get('abbreviation', '')}".strip()
                rows[item["eventId"]] = row
    return sorted(rows.values(), key=lambda r: r["when"], reverse=True)


def fetch_log(player_id):
    try:
        return player_id, parse_gamelog(get_json(f"{WEB}/athletes/{player_id}/gamelog")), None
    except Exception as exc:
        return player_id, [], str(exc)


@st.cache_data(ttl=1800, show_spinner="Loading game logs...")
def load_logs(player_ids, stat_names):
    # stat_names is part of the cache key: new stats never reuse old cached rows
    logs, errors = {}, []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for pid, rows, err in pool.map(fetch_log, player_ids):
            logs[pid] = rows
            if err:
                errors.append(err)
    return logs, errors


# ── Sidebar ───────────────────────────────────────────────────────────────────
window = st.sidebar.radio("Games counted", [10, 15, "Season"], horizontal=True)
n_games = None if window == "Season" else window
day = st.sidebar.radio("Games for", ["Today", "Tomorrow"], horizontal=True)
min_minutes = st.sidebar.slider("Min average minutes", 0, 35, 20)
skip_short = st.sidebar.slider(
    "Ignore games under X minutes", 0, 20, 10,
    help="Stops an early injury exit from wrecking a player's minimum.",
)
bet_types = st.sidebar.multiselect(
    "Bet types", list(PICK_FLOOR), default=list(PICK_FLOOR),
    help="Used by Best bets and Top 10. Fewer types means fewer odds credits.",
)
if st.sidebar.button("🔄 Refresh data"):
    st.cache_data.clear()

date = datetime.now(TORONTO_TZ).date() + timedelta(days=1 if day == "Tomorrow" else 0)
st.caption(f"{date.strftime('%A, %B %d, %Y')} (Toronto time)")

try:
    games = get_games(date.strftime("%Y%m%d"))
except Exception as exc:
    st.error(f"Could not load the schedule from ESPN: {exc}")
    st.stop()
if not games:
    st.info("No NBA games on this date.")
    st.stop()

by_label = {g["label"]: g for g in games}
if st.checkbox("All games (slower first load)"):
    chosen = list(by_label)
else:
    chosen = st.multiselect("Games", list(by_label), default=list(by_label)[:1])
if not chosen:
    st.info("Pick at least one game.")
    st.stop()

# ── Build player list ─────────────────────────────────────────────────────────
players = []
for label in chosen:
    for team_id, abbr in by_label[label]["teams"]:
        try:
            players += [{**p, "team": abbr} for p in get_roster(team_id)]
        except Exception as exc:
            st.warning(f"Could not load the {abbr} roster: {exc}")
if not players:
    st.stop()

ids = tuple(p["id"] for p in players)
logs, errors = load_logs(ids, tuple(STATS))
if errors:
    load_logs.clear(ids, tuple(STATS))  # don't keep a partial result cached
    st.warning(f"{len(errors)} of {len(ids)} players failed to load. First error: {errors[0]}")

table, recent, season = [], {}, {}
for p in players:
    all_games = [r for r in logs.get(p["id"], []) if r["MIN"] >= skip_short]
    games_played = all_games[:n_games]
    if not games_played:
        continue
    df = pd.DataFrame(games_played)
    if df["MIN"].mean() < min_minutes:
        continue
    key = f"{p['name']} ({p['team']})"
    recent[key] = df
    season[key] = (p["status"], pd.DataFrame(all_games))
    row = {"Player": p["name"], "Team": p["team"], "Status": p["status"],
           "GP": len(df), "MIN": round(df["MIN"].mean(), 1)}
    for s in STATS:
        row[f"{s} min"] = int(df[s].min())
        row[f"{s} avg"] = round(df[s].mean(), 1)
    table.append(row)

if not table:
    st.info("No players match these filters.")
    st.stop()

# ── Best bets ─────────────────────────────────────────────────────────────────
st.subheader("🎯 Best bets")
try:
    odds_key = st.secrets["ODDS_API_KEY"]
except (FileNotFoundError, KeyError):
    odds_key = st.sidebar.text_input("Odds API key", type="password")

how_many = st.slider("How many players", 1, 10, 3)
min_rate = st.slider("Min hit rate, last 10 (%)", 60, 100, 80, 5) / 100
min_odds = st.number_input("Minimum odds (decimal)", min_value=1.0, value=1.20, step=0.05, format="%.2f")

st.caption(f"Getting odds uses up to {len(bet_types) * len(chosen)} Odds API credits for the games picked.")
if st.button("💰 Get odds", type="primary", disabled=not (odds_key and bet_types)):
    try:
        prices, left, missing = load_odds([by_label[c] for c in chosen], odds_key, bet_types)
        st.session_state["odds"] = {"for": (date, tuple(chosen)), "prices": prices,
                                    "left": left, "missing": missing, "stats": set(bet_types),
                                    "at": datetime.now(TORONTO_TZ).strftime("%I:%M %p")}
    except Exception as exc:
        msg = str(exc) if isinstance(exc, RuntimeError) else type(exc).__name__
        st.error(f"Could not get odds: {msg}")
if not odds_key:
    st.info("Add ODDS_API_KEY in the app's Secrets to get odds.")

loaded = st.session_state.get("odds")
if loaded and loaded["for"] == (date, tuple(chosen)):
    st.caption(f"Odds from {loaded['at']}. Credits left: {loaded['left'] or 'unknown'}.")
    if loaded["missing"]:
        st.warning("No player odds yet for: " + ", ".join(loaded["missing"]))
    new_types = [t for t in bet_types if t not in loaded["stats"]]
    if new_types:
        st.info("Tap Get odds again to include: " + ", ".join(new_types))
    bets = best_bets(season, loaded["prices"], min_rate, min_odds, bet_types)
    if bets:
        st.dataframe(pd.DataFrame(bets[:how_many]), hide_index=True, width="stretch")
        st.caption("Typical (median) US sportsbook price, so check yours. Edge compares past hit rate "
                   "with the price. A large edge often means news the past games don't show.")
    elif loaded["prices"]:
        st.info("No bet today: no price is good enough for these rules.")

    st.subheader("🎰 Parlay")
    c1, c2 = st.columns(2)
    low = c1.number_input("Total odds from", min_value=1.5, value=3.75, step=0.25, format="%.2f")
    high = c2.number_input("Total odds to", min_value=1.5, value=4.25, step=0.25, format="%.2f")
    max_legs = st.slider("Max legs", 2, 10, 6)
    per_game = st.slider("Max legs from one game", 1, 6, 2)
    team_game = {abbr: c.split(" - ")[0] for c in chosen for _, abbr in by_label[c]["teams"]}
    legs = parlay_legs(season, loaded["prices"], min_rate, bet_types, team_game)
    parlay = build_parlay(legs, low, high, max_legs, per_game)
    if parlay:
        total = prod(leg["Odds"] for leg in parlay)
        chance = prod(leg["p"] for leg in parlay)
        st.dataframe(pd.DataFrame(parlay).drop(columns="p"), hide_index=True, width="stretch")
        c1, c2, c3 = st.columns(3)
        c1.metric("Total odds", f"{total:.2f}")
        c2.metric("Chance from past games", f"{chance:.0%}")
        c3.metric("Needed to break even", f"{1 / total:.0%}")
        st.caption("Total multiplies typical prices. Your sportsbook may pay less, especially for "
                   "two legs from one game. The real chance is likely lower than past games suggest.")
    else:
        st.info("No parlay fits these rules. Try more games, more legs, or a lower hit rate.")

# ── Top 10 without odds ───────────────────────────────────────────────────────
st.subheader("🔒 Top 10 safest (no odds)")
safe_picks = safest_bets(season, bet_types)[:10]
if safe_picks:
    st.dataframe(pd.DataFrame(safe_picks), hide_index=True, width="stretch")
    st.caption("Hit in all of the last 10 games and at least 80% of the season. Best season record first, "
               "then the biggest cushion above the milestone. Safe picks usually pay little.")
else:
    st.info("No player passes these rules for the games picked.")

# ── Summary table ─────────────────────────────────────────────────────────────
st.subheader("This season" if n_games is None else f"Last {window} games")
summary = pd.DataFrame(table).sort_values("PTS avg", ascending=False)
st.dataframe(
    summary, hide_index=True, width="stretch",
    column_config={c: st.column_config.NumberColumn(format="%.1f")
                   for c in summary.columns if c.endswith("avg") or c == "MIN"},
)
st.caption("GP = games counted. It can be lower than N early in a season or after an injury.")

# ── Milestone board ───────────────────────────────────────────────────────────
ALL_STATS = STATS + list(COMBOS)
st.subheader("Milestone board")
board_stat = st.radio("Milestone stat", ALL_STATS, horizontal=True)
frames = {k: with_stat(v, board_stat) for k, v in recent.items()}
marks = milestones(board_stat, max(f[board_stat].max() for f in frames.values()))
target = st.selectbox("Milestone", marks, format_func=lambda m: f"{m}+",
                      index=min(1, len(marks) - 1), key=f"sort-{board_stat}")
only_perfect = st.toggle("Only players with 100% at this milestone")
min_games = st.slider("Min games played", 1, 15, 5, help="Hides 100% records built on only a few games.")
board = []
for name, f in frames.items():
    values = f[board_stat]
    safe = [m for m in marks if values.min() >= m]
    row = {"Player": name, "GP": len(f), "Every game": f"{max(safe)}+" if safe else "-"}
    for m in marks:
        row[f"{m}+"] = round(100 * (values >= m).mean())
    board.append(row)
board = pd.DataFrame(board, columns=["Player", "GP", "Every game"] + [f"{m}+" for m in marks])
board = board[board["GP"] >= min_games]
if only_perfect:
    board = board[board[f"{target}+"] == 100]
board = board.sort_values([f"{target}+", "GP"], ascending=False)
st.caption(f"{len(board)} players shown.")
GREEN = "background-color: #1f9d55; color: white"
styled = board.style.map(lambda v: GREEN if v > 85 else "", subset=[f"{m}+" for m in marks])
st.dataframe(
    styled, hide_index=True, width="stretch",
    column_config={f"{m}+": st.column_config.NumberColumn(format="%d%%") for m in marks},
)
st.caption("Percent of counted games where the player reached the milestone. Green = above 85%.")

# ── All 100% milestones ───────────────────────────────────────────────────────
st.subheader("💯 All 100% milestones")
game_of = {abbr: (i, c.split(" - ")[0])
           for i, c in enumerate(sorted(chosen, key=list(by_label).index))
           for _, abbr in by_label[c]["teams"]}
perfect = []
for name, f in recent.items():
    if len(f) < min_games:
        continue
    hits = {}
    for stat_name in ALL_STATS:
        values = with_stat(f, stat_name)[stat_name]
        safe = [m for m in milestones(stat_name, values.max()) if values.min() >= m]
        hits[stat_name] = f"{max(safe)}+" if safe else ""
    if any(hits.values()):
        order, game = game_of[name.rsplit("(", 1)[1].rstrip(")")]
        perfect.append({"order": order, "Game": game, "Player": name, "GP": len(f), **hits})
if perfect:
    perfect = pd.DataFrame(perfect).sort_values(["order", "Player"]).drop(columns="order")
    st.dataframe(perfect, hide_index=True, width="stretch")
    st.caption("Highest milestone reached in every counted game; all lower ones count too. "
               "Uses the Min games played slider above.")
else:
    st.info("No player has a 100% milestone with these filters.")

# ── Player detail ─────────────────────────────────────────────────────────────
st.subheader("Player detail")
who = st.selectbox("Player", sorted(recent))
stat = st.radio("Stat", ALL_STATS, horizontal=True)
df = with_stat(recent[who], stat)
options = milestones(stat, df[stat].max())
likely = [i for i, m in enumerate(options) if (df[stat] >= m).mean() >= 0.7]
pick = st.radio("Milestone", options, index=max(likely, default=0), horizontal=True,
                format_func=lambda m: f"{m}+", key=f"ms-{who}-{stat}-{window}")
line = pick - 0.5  # dashed line sits just under the milestone
odds = st.number_input(
    "Odds (decimal, optional)", min_value=1.01, value=None, step=0.05, format="%.2f",
    placeholder="e.g. 1.25", help="Type the price from your sportsbook.",
)

hits = int((df[stat] >= pick).sum())
c1, c2, c3 = st.columns(3)
c1.metric(f"Hit {pick}+", f"{hits}/{len(df)}", f"{hits / len(df):.0%}", delta_color="off")
c2.metric("Average", f"{df[stat].mean():.1f}")
c3.metric("Minimum", int(df[stat].min()))
if odds is not None:
    st.info(f"Break-even at {odds:.2f} is {1 / odds:.1%}. Hit rate in these games: {hits / len(df):.1%}.")

# Oldest on the left, latest on the right
chart = df.iloc[::-1].reset_index(drop=True)
chart["n"] = range(len(chart))
chart["Result"] = ["Hit" if v >= pick else "Missed" for v in chart[stat]]
base = alt.Chart(chart).encode(
    x=alt.X("n:O", title="oldest → latest", axis=alt.Axis(labels=False, ticks=False)),
    y=alt.Y(f"{stat}:Q", title=None, axis=None),
)
bars = base.mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
    color=alt.Color("Result:N", title=None, legend=alt.Legend(orient="bottom"),
                    scale=alt.Scale(domain=["Hit", "Missed"], range=["#3bcf78", "#ef5350"])),
    tooltip=["Date", "Opp", "MIN", alt.Tooltip(f"{stat}:Q")],
)
values = base.mark_text(dy=-8, fontWeight="bold", color="#888").encode(text=f"{stat}:Q")
rule = alt.Chart(pd.DataFrame({"line": [line]})).mark_rule(
    color="#ef5350", strokeDash=[8, 5], strokeWidth=2).encode(y="line:Q")
st.altair_chart((bars + values + rule).properties(height=320), width="stretch")

cols = ["Date", "Opp", "MIN"] + STATS + ([stat] if stat in COMBOS else [])
st.dataframe(df[cols], hide_index=True, width="stretch")
