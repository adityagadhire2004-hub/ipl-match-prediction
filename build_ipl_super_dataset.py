# build_ipl_super_dataset.py
import pandas as pd
import numpy as np
import os
import pickle
from collections import defaultdict
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# === CONFIG ===
MATCHES_CSV = "matches.csv"        # put matches.csv in same folder
DELIVERIES_CSV = "deliveries.csv"  # (optional; not used right now but kept for future)
OUT_CSV = "ipl_super_dataset.csv"
MODEL_OUT = "models_rf.pkl"
ENCODERS_OUT = "encoders.pkl"
os.makedirs("models", exist_ok=True)

# === LOAD matches.csv with robust parsing ===
print("Loading", MATCHES_CSV)
matches = pd.read_csv(MATCHES_CSV, low_memory=False)

# Normalize date column
if 'date' in matches.columns:
    matches['date'] = pd.to_datetime(matches['date'], errors='coerce')
else:
    # try common alternatives
    for alt in ['match_date','start_date','Date']:
        if alt in matches.columns:
            matches['date'] = pd.to_datetime(matches[alt], errors='coerce')
            break
# sort by date so historical features are computed chronologically
matches = matches.sort_values('date').reset_index(drop=True)

# === Helper to fetch fields with fallbacks ===
def get_field(series, opts):
    for o in opts:
        if o in series.index:
            return series[o]
    return None

# === History containers ===
team_history = defaultdict(list)   # team -> list of dicts {date, is_win, opponent}
team_season_stats = defaultdict(lambda: defaultdict(lambda: {'played':0,'wins':0}))
h2h = defaultdict(lambda: {'played':0,'wins':0})
team_venue_stats = defaultdict(lambda: defaultdict(lambda: {'played':0,'wins':0}))
team_chase_def_stats = defaultdict(lambda: {'chase_played':0,'chase_wins':0,'def_played':0,'def_wins':0})

rows = []

# Iterate matches in chronological order, compute features using only prior matches
for idx, row in matches.iterrows():
    date = row.get('date', pd.NaT)
    season = date.year if pd.notnull(date) else row.get('season', None)

    team1 = get_field(row, ['team1','team_1','team A','teamA'])
    team2 = get_field(row, ['team2','team_2','team B','teamB'])
    venue = get_field(row, ['venue','stadium','ground'])
    toss_winner = get_field(row, ['toss_winner','tosswinner'])
    toss_decision = get_field(row, ['toss_decision','tossdecision'])
    winner = get_field(row, ['winner','match_winner','result_winner'])

    # win margins (optional — used to infer chasing/defending)
    win_by_runs = get_field(row, ['win_by_runs','win_by_runs_x','win_by_runs_y'])
    win_by_wickets = get_field(row, ['win_by_wickets','win_by_wickets_x','win_by_wickets_y'])

    # infer whether the winner chased (win_by_wickets>0) or defended (win_by_runs>0)
    winner_chased = None
    try:
        if pd.notnull(win_by_wickets) and float(win_by_wickets) > 0:
            winner_chased = True
        elif pd.notnull(win_by_runs) and float(win_by_runs) > 0:
            winner_chased = False
    except Exception:
        winner_chased = None

    if pd.isnull(team1) or pd.isnull(team2):
        # skip malformed rows
        continue

    def last_n_win_rate(team, n=5):
        hist = [h for h in team_history.get(team, []) if h['date'] < date]
        if len(hist) == 0:
            return np.nan
        last = hist[-n:]
        wins = sum(1 for h in last if h['is_win'])
        return wins / len(last) if len(last)>0 else np.nan

    def season_win_rate(team, season_):
        if season_ is None:
            return np.nan
        s = team_season_stats[team][season_]
        return s['wins'] / s['played'] if s['played']>0 else np.nan

    def h2h_rate(a,b):
        key = (a,b)
        played = h2h[key]['played']
        wins = h2h[key]['wins']
        return wins/played if played>0 else np.nan

    def venue_rate(team, venue_):
        s = team_venue_stats[team][venue_]
        return s['wins']/s['played'] if s['played']>0 else np.nan

    def chasing_rate(team):
        s = team_chase_def_stats[team]
        return s['chase_wins']/s['chase_played'] if s['chase_played']>0 else np.nan

    def defending_rate(team):
        s = team_chase_def_stats[team]
        return s['def_wins']/s['def_played'] if s['def_played']>0 else np.nan

    # create engineered row using only prior history
    r = {
        'match_index': idx,
        'date': date,
        'season': season,
        'team1': team1,
        'team2': team2,
        'venue': venue,
        'toss_winner': toss_winner,
        'toss_decision': toss_decision,
        'winner': winner,
        'team1_last5_win_rate': last_n_win_rate(team1, 5),
        'team2_last5_win_rate': last_n_win_rate(team2, 5),
        'team1_season_win_rate': season_win_rate(team1, season),
        'team2_season_win_rate': season_win_rate(team2, season),
        'h2h_win_rate_team1': h2h_rate(team1, team2),
        'h2h_win_rate_team2': h2h_rate(team2, team1),
        'team1_win_rate_at_venue': venue_rate(team1, venue),
        'team2_win_rate_at_venue': venue_rate(team2, venue),
        'team1_chasing_win_rate': chasing_rate(team1),
        'team2_chasing_win_rate': chasing_rate(team2),
        'team1_defending_win_rate': defending_rate(team1),
        'team2_defending_win_rate': defending_rate(team2),
    }
    rows.append(r)

    # After computing features for this match, update histories so future matches use this info
    team_history[team1].append({'date': date, 'is_win': (winner==team1), 'opponent': team2})
    team_history[team2].append({'date': date, 'is_win': (winner==team2), 'opponent': team1})

    # season stats
    if season is not None:
        team_season_stats[team1][season]['played'] += 1
        team_season_stats[team2][season]['played'] += 1
        if winner == team1:
            team_season_stats[team1][season]['wins'] += 1
        if winner == team2:
            team_season_stats[team2][season]['wins'] += 1

    # venue stats
    if venue is not None:
        team_venue_stats[team1][venue]['played'] += 1
        team_venue_stats[team2][venue]['played'] += 1
        if winner == team1:
            team_venue_stats[team1][venue]['wins'] += 1
        if winner == team2:
            team_venue_stats[team2][venue]['wins'] += 1

    # chase/def updates (if inferable)
    if winner_chased is not None:
        # increment played counts for both teams
        if winner_chased:
            team_chase_def_stats[team1]['chase_played'] += 1
            team_chase_def_stats[team2]['chase_played'] += 1
            if winner == team1:
                team_chase_def_stats[team1]['chase_wins'] += 1
            if winner == team2:
                team_chase_def_stats[team2]['chase_wins'] += 1
        else:
            team_chase_def_stats[team1]['def_played'] += 1
            team_chase_def_stats[team2]['def_played'] += 1
            if winner == team1:
                team_chase_def_stats[team1]['def_wins'] += 1
            if winner == team2:
                team_chase_def_stats[team2]['def_wins'] += 1

    # h2h update
    key12 = (team1, team2)
    key21 = (team2, team1)
    h2h[key12]['played'] += 1
    h2h[key21]['played'] += 1
    if winner == team1:
        h2h[key12]['wins'] += 1
    if winner == team2:
        h2h[key21]['wins'] += 1

# Build DataFrame and clean
engineered = pd.DataFrame(rows)
# Drop rows with missing team/winner
engineered_clean = engineered.dropna(subset=['team1','team2','winner']).copy()
# Replace remaining NaNs with -1 so ML models can consume them
engineered_clean.fillna(-1, inplace=True)

# Save dataset
engineered_clean.to_csv(OUT_CSV, index=False)
print("Saved engineered dataset to", OUT_CSV, " | rows:", engineered_clean.shape[0])

# Quick model to verify predictive power
df = engineered_clean.copy()
# encode categoricals
categorical = ['team1','team2','venue','toss_winner','toss_decision','winner']
encoders = {}
for c in categorical:
    le = LabelEncoder()
    df[c] = le.fit_transform(df[c].astype(str))
    encoders[c] = le

features = ['team1','team2','venue','toss_winner','toss_decision',
            'team1_last5_win_rate','team2_last5_win_rate',
            'team1_season_win_rate','team2_season_win_rate',
            'h2h_win_rate_team1','h2h_win_rate_team2',
            'team1_win_rate_at_venue','team2_win_rate_at_venue',
            'team1_chasing_win_rate','team2_chasing_win_rate',
            'team1_defending_win_rate','team2_defending_win_rate','season']

X = df[features].astype(float)
y = df['winner'].astype(int)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
clf = RandomForestClassifier(n_estimators=300, random_state=42, class_weight='balanced')
clf.fit(X_train, y_train)
pred = clf.predict(X_test)
acc = accuracy_score(y_test, pred)
print("Test accuracy (RandomForest): {:.2f}%".format(acc*100))

# save model & encoders
pickle.dump(clf, open(os.path.join("models", MODEL_OUT), "wb"))
pickle.dump(encoders, open(os.path.join("models", ENCODERS_OUT), "wb"))
print("Saved model to", os.path.join("models", MODEL_OUT))
print("Saved encoders to", os.path.join("models", ENCODERS_OUT))
