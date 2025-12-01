"""Example scenario runner for the LMS model.

Scenario:
- Arsenal and Manchester City have already been used.
- We are choosing for relative week 3 (so we start the DP from week=3).
- We have Pinnacle-style decimal odds for weeks 1..7 (relative) for remaining teams;
  odds are converted to win probabilities inside this script.

The script prints Strategy B and Strategy A recommendations using the
current synthetic probabilities.
"""

from __future__ import annotations

from importlib.machinery import SourceFileLoader
from pathlib import Path
from typing import Dict, List, Tuple

MODULE_PATH = Path(__file__).with_name("lms(1)")


# Load the existing module even though the filename is non-standard.
lms_model = SourceFileLoader("lms_model", str(MODULE_PATH)).load_module()


TEAM_NAMES: List[str] = [
    "Arsenal",
    "Manchester City",
    "Liverpool",
    "Chelsea",
    "Tottenham Hotspur",
    "Newcastle United",
    "Brighton & Hove Albion",
]

# Synthetic Pinnacle-style odds by team and week (win, draw, lose).
# We only populate odds for teams that are STILL AVAILABLE; used teams stay empty.
ODDS: Dict[str, Dict[int, Tuple[float, float, float]]] = {
    "Liverpool": {
        1: (1.70, 3.90, 4.70),
        2: (1.85, 3.65, 4.10),
        3: (1.78, 3.80, 4.40),
        4: (1.68, 4.00, 4.90),
        5: (1.72, 3.95, 4.60),
        6: (1.90, 3.70, 4.20),
        7: (1.82, 3.85, 4.50),
    },
    "Chelsea": {
        1: (1.95, 3.60, 3.90),
        2: (2.05, 3.55, 3.70),
        3: (2.00, 3.60, 3.80),
        4: (1.98, 3.65, 3.85),
        5: (2.10, 3.60, 3.60),
        6: (1.92, 3.70, 4.00),
        7: (2.08, 3.62, 3.75),
    },
    "Tottenham Hotspur": {
        1: (2.10, 3.55, 3.60),
        2: (2.18, 3.50, 3.45),
        3: (2.15, 3.52, 3.55),
        4: (2.12, 3.58, 3.60),
        5: (2.20, 3.50, 3.40),
        6: (2.16, 3.54, 3.52),
        7: (2.24, 3.48, 3.38),
    },
    "Newcastle United": {
        1: (1.85, 3.70, 4.20),
        2: (1.92, 3.65, 3.95),
        3: (1.96, 3.60, 3.85),
        4: (1.88, 3.75, 4.10),
        5: (1.90, 3.72, 4.05),
        6: (1.94, 3.68, 3.98),
        7: (1.92, 3.70, 4.02),
    },
    "Brighton & Hove Albion": {
        1: (2.35, 3.45, 3.20),
        2: (2.40, 3.42, 3.15),
        3: (2.32, 3.48, 3.25),
        4: (2.38, 3.44, 3.18),
        5: (2.42, 3.40, 3.12),
        6: (2.36, 3.46, 3.20),
        7: (2.44, 3.38, 3.10),
    },
}

# Week index 0 is unused; rows are sized to W_MAX + 1.
# Used teams (Arsenal, Man City) keep zero probabilities to show they contribute
# no future survival paths after being picked already.
W_MAX = 7
P: List[List[float]] = [[0.0] * (W_MAX + 1) for _ in TEAM_NAMES]
name_to_id = {name: idx for idx, name in enumerate(TEAM_NAMES)}
id_to_name = {idx: name for idx, name in enumerate(TEAM_NAMES)}

for team_name, week_odds in ODDS.items():
    team_id = name_to_id[team_name]
    for week_idx, odds in week_odds.items():
        win_prob = lms_model.odds_to_probabilities(list(odds))[0]
        P[team_id][week_idx] = win_prob

CURRENT_WEEK = 3
USED_TEAMS = [0, 1]  # Arsenal, Man City

config = lms_model.LMSConfig(W_max=W_MAX, team_id_to_name=id_to_name)
model = lms_model.LMSModel(p=P, config=config)

suggestion = model.suggest_picks(current_week=CURRENT_WEEK, used_teams=USED_TEAMS)

print("=== Example Scenario Output ===")
print(f"Current week (relative): {CURRENT_WEEK}")
print(f"Used teams: {[TEAM_NAMES[i] for i in USED_TEAMS]}")
print(f"H*: {suggestion.H_star}")
print(f"Expected additional weeks (B): {suggestion.expected_additional_weeks_B:.3f}\n")

B = suggestion.B_strategy
print("Strategy B (max expected survival):")
print(f"  Recommended team: {B.team_name} (id={B.team_id})")
print(f"  P(survive this week): {B.p_survive_this_week:.3f}\n")

A = suggestion.A_strategy
print("Strategy A (max chance to reach H*):")
print(f"  Recommended team: {A.team_name} (id={A.team_id})")
print(f"  P(survive to H*): {A.p_survive_to_H_star:.3f}")
print(f"  P(survive this week): {A.p_survive_this_week:.3f}")
