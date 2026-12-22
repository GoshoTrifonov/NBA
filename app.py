"""
NBA Player Tracker - Points, Rebounds, Assists, 3-Pointers Made
Last 10, 15 or all games: minimum, average and milestone hit rates.
Data: ESPN public (unofficial) endpoints. No API key needed.
"""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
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


def fair_odds(p):
    """Decimal odds at which a bet with win chance p breaks even."""
    return f"{1 / p:.2f}"


def value_bets(picks, min_odds):
    """Rows with typed odds of at least min_odds that beat the history's break-even, best first."""
    rows = picks.dropna(subset=["Your odds"])
    rows = rows[rows["Your odds"] >= min_odds].copy()
    rows["Edge %"] = ((rows["p"] * rows["Your odds"] - 1) * 100).round(1)
    return rows[rows["Edge %"] > 0].sort_values("Edge %", ascending=False)


def best_pick(df, min_rate, min_odds):
    """Best milestone for one player (df = season games, newest first), or None."""
    best = None
    for stat, floor in PICK_FLOOR.items():
        values = with_stat(df, stat)[stat]
        last = values.head(10)
        for m in reversed(milestones(stat, values.max())):
            if m < floor:
                break
            if (last >= m).mean() >= min_rate and (values >= m).mean() >= min_rate - 0.1:
                p = (smooth((last >= m).sum(), len(last)) + smooth((values >= m).sum(), len(values))) / 2
                if p <= 1 / min_odds and (best is None or p > best["p"]):
                    best = {"p": p, "Pick": f"{stat} {m}+",
                            "Last 10": f"{(last >= m).sum()}/{len(last)}",
                            "Season": f"{(values >= m).sum()}/{len(values)}"}
                break  # highest qualifying milestone for this stat
    return best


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

# ── Top picks ─────────────────────────────────────────────────────────────────
st.subheader("⭐ Top picks")
how_many = st.slider("How many players", 3, 10, 5)
min_rate = st.slider("Min hit rate, last 10 (%)", 60, 100, 80, 5) / 100
min_odds = st.number_input("Minimum odds (decimal)", min_value=1.0, value=1.20, step=0.05, format="%.2f")
picks = []
for name, (status, df_all) in season.items():
    if status == "Out" or len(df_all) < 10:
        continue
    if (datetime.now(TORONTO_TZ) - df_all["when"].iloc[0]).days > 10:
        continue  # has not played lately
    pick = best_pick(df_all, min_rate, min_odds)
    if pick:
        picks.append({"Player": name, **pick, "Status": status})
if picks:
    top = pd.DataFrame(picks).sort_values("p", ascending=False).head(how_many)
    top["Bet only if odds beat"] = top["p"].map(fair_odds)
    top["Your odds"] = float("nan")
    top = top.reset_index(drop=True)
    st.caption("Type your sportsbook's price in the Your odds column.")
    edited = st.data_editor(
        top, hide_index=True, width="stretch",
        column_order=["Player", "Pick", "Your odds", "Bet only if odds beat", "Last 10", "Season", "Status"],
        disabled=[c for c in top.columns if c != "Your odds"],
        column_config={"Your odds": st.column_config.NumberColumn(min_value=1.01, step=0.01, format="%.2f")},
        key="odds-" + "|".join(top["Player"] + top["Pick"]),  # new list, empty odds
    )
    good = value_bets(edited, min_odds)
    if not good.empty:
        st.markdown("**✅ Worth a look, best value first**")
        st.dataframe(good[["Player", "Pick", "Your odds", "Edge %"]], hide_index=True, width="stretch")
    elif edited["Your odds"].notna().any():
        st.info("None of the typed prices is high enough.")
    st.caption("Uses season and last 10 games, one pick per player. Skips players listed Out, "
               "with under 10 games, or no game in 10 days. Check the injury report before betting.")
else:
    st.info("No player passes these rules. Lower the hit rate or minimum odds, or pick more games.")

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
target = st.selectbox("Sort by", marks, format_func=lambda m: f"{m}+",
                      index=min(1, len(marks) - 1), key=f"sort-{board_stat}")
board = []
for name, f in frames.items():
    values = f[board_stat]
    safe = [m for m in marks if values.min() >= m]
    row = {"Player": name, "GP": len(f), "Every game": f"{max(safe)}+" if safe else "-"}
    for m in marks:
        row[f"{m}+"] = round(100 * (values >= m).mean())
    board.append(row)
board = pd.DataFrame(board).sort_values([f"{target}+", "GP"], ascending=False)
GREEN = "background-color: #1f9d55; color: white"
styled = board.style.map(lambda v: GREEN if v > 85 else "", subset=[f"{m}+" for m in marks])
st.dataframe(
    styled, hide_index=True, width="stretch",
    column_config={f"{m}+": st.column_config.NumberColumn(format="%d%%") for m in marks},
)
st.caption("Percent of counted games where the player reached the milestone. Green = above 85%.")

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
