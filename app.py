"""
NBA Player Tracker - Points, Rebounds, Assists
Last 10 or 15 games: minimum and average per player, plus a line checker.
Data: ESPN public (unofficial) endpoints. No API key needed.
"""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
import requests
import streamlit as st

TORONTO_TZ = ZoneInfo("America/Toronto")
SITE = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba"
WEB = "https://site.web.api.espn.com/apis/common/v3/sports/basketball/nba"
STATS = ["PTS", "REB", "AST"]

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


def parse_gamelog(data):
    """Turn ESPN's gamelog response into one row per game, newest first."""
    labels = data.get("labels", [])
    events = data.get("events", {})
    if not labels:
        return []
    missing = [s for s in STATS + ["MIN"] if s not in labels]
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
                    row = {s: int(float(stats[s])) for s in STATS + ["MIN"]}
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
def load_logs(player_ids):
    logs, errors = {}, []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for pid, rows, err in pool.map(fetch_log, player_ids):
            logs[pid] = rows
            if err:
                errors.append(err)
    return logs, errors


# ── Sidebar ───────────────────────────────────────────────────────────────────
window = st.sidebar.radio("Last N games", [10, 15], horizontal=True)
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
logs, errors = load_logs(ids)
if errors:
    load_logs.clear(ids)  # don't keep a partial result cached
    st.warning(f"{len(errors)} of {len(ids)} players failed to load. First error: {errors[0]}")

table, recent = [], {}
for p in players:
    games_played = [r for r in logs.get(p["id"], []) if r["MIN"] >= skip_short][:window]
    if not games_played:
        continue
    df = pd.DataFrame(games_played)
    if df["MIN"].mean() < min_minutes:
        continue
    key = f"{p['name']} ({p['team']})"
    recent[key] = df
    row = {"Player": p["name"], "Team": p["team"], "Status": p["status"],
           "GP": len(df), "MIN": round(df["MIN"].mean(), 1)}
    for s in STATS:
        row[f"{s} min"] = int(df[s].min())
        row[f"{s} avg"] = round(df[s].mean(), 1)
    table.append(row)

if not table:
    st.info("No players match these filters.")
    st.stop()

# ── Summary table ─────────────────────────────────────────────────────────────
st.subheader(f"Last {window} games")
summary = pd.DataFrame(table).sort_values("PTS avg", ascending=False)
st.dataframe(
    summary, hide_index=True, width="stretch",
    column_config={c: st.column_config.NumberColumn(format="%.1f")
                   for c in summary.columns if c.endswith("avg") or c == "MIN"},
)
st.caption("GP = games counted. It can be lower than N early in a season or after an injury.")

# ── Player detail + line checker ──────────────────────────────────────────────
st.subheader("Player detail")
who = st.selectbox("Player", sorted(recent))
stat = st.radio("Stat", STATS, horizontal=True)
df = recent[who]
line = st.number_input(
    "Line", min_value=0.5, step=1.0,
    value=max(0.5, int(df[stat].mean()) + 0.5), key=f"line-{who}-{stat}-{window}",
)
over = int((df[stat] > line).sum())
c1, c2, c3 = st.columns(3)
c1.metric("Minimum", int(df[stat].min()))
c2.metric("Average", f"{df[stat].mean():.1f}")
c3.metric(f"Over {line}", f"{over}/{len(df)}", f"{over / len(df):.0%}", delta_color="off")

chart = df.iloc[::-1]
chart = chart.assign(Game=[f"{i + 1:02d} {d}" for i, d in enumerate(chart["Date"])])
st.bar_chart(chart, x="Game", y=stat)
st.dataframe(df[["Date", "Opp", "MIN"] + STATS], hide_index=True, width="stretch")
