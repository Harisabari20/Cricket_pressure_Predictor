"""
Cricket Player Pressure Dataset Generator
Generates realistic synthetic cricket match data with a pressure label.
"""

import numpy as np
import pandas as pd
from pathlib import Path

np.random.seed(42)

# ── Constants ──────────────────────────────────────────────────────────────────
PLAYERS = [
    "Rohit Sharma", "Virat Kohli", "KL Rahul", "Shubman Gill", "Hardik Pandya",
    "Rishabh Pant", "Suryakumar Yadav", "Jasprit Bumrah", "Ravindra Jadeja",
    "Mohammed Shami", "Axar Patel", "Ishan Kishan", "Shreyas Iyer",
    "Babar Azam", "Mohammad Rizwan", "Shaheen Afridi", "Fakhar Zaman",
    "Jos Buttler", "Ben Stokes", "Joe Root", "Jonny Bairstow", "Mark Wood",
    "Steve Smith", "David Warner", "Pat Cummins", "Glenn Maxwell",
    "Kane Williamson", "Trent Boult", "Devon Conway", "Daryl Mitchell",
    "Quinton de Kock", "Kagiso Rabada", "Aiden Markram", "Temba Bavuma",
    "Shakib Al Hasan", "Mustafizur Rahman", "Litton Das",
]

VENUES = {
    "Wankhede Stadium, Mumbai": "home",
    "Eden Gardens, Kolkata": "home",
    "M. Chinnaswamy Stadium, Bengaluru": "home",
    "Narendra Modi Stadium, Ahmedabad": "home",
    "MA Chidambaram Stadium, Chennai": "home",
    "Lord's, London": "away",
    "The Oval, London": "away",
    "MCG, Melbourne": "away",
    "SCG, Sydney": "away",
    "Hagley Oval, Christchurch": "away",
    "National Stadium, Karachi": "neutral",
    "Dubai International Stadium": "neutral",
    "Sharjah Cricket Stadium": "neutral",
}

FORMATS = ["T20", "ODI", "Test"]
SITUATIONS = ["Chasing", "Defending"]
MATCH_STAGES = ["Powerplay", "Middle", "Death"]
OPPOSITION_STRENGTHS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]  # ICC Ranking bucket


# ── Core pressure scoring logic ────────────────────────────────────────────────

def compute_pressure_score(row: dict) -> float:
    """
    Returns a continuous pressure score 0-100.
    Higher = more pressure on the batting team / current player.
    """
    score = 0.0

    fmt = row["format"]
    total_overs = {"T20": 20, "ODI": 50, "Test": 90}.get(fmt, 20)

    overs_rem = row["overs_remaining"]
    overs_done = total_overs - overs_rem
    wickets = row["wickets_fallen"]
    rrr = row["required_run_rate"]
    crr = row["current_run_rate"]
    situation = row["situation"]
    stage = row["match_stage"]
    opp_strength = row["opposition_strength"]  # 1-10, higher = stronger
    crowd_pressure = row["crowd_pressure"]  # 0-10 synthetic
    venue = row["venue_type"]  # home/away/neutral

    # 1. Run rate gap (most important)
    if situation == "Chasing":
        rr_gap = rrr - crr  # positive → behind target
        score += np.clip(rr_gap * 6, -20, 35)
    else:
        # Defending: pressure if crr is very high
        score += np.clip((crr - 8) * 3, 0, 20)

    # 2. Wickets fallen
    score += wickets * 4.0  # each wicket adds ~4 pressure pts

    # 3. Match stage
    stage_bonus = {"Powerplay": 5, "Middle": 10, "Death": 18}.get(stage, 0)
    score += stage_bonus

    # 4. Overs remaining (less time = more pressure)
    time_pressure = np.clip((total_overs - overs_rem) / total_overs * 15, 0, 15)
    score += time_pressure

    # 5. Opposition strength
    score += (opp_strength - 5) * 1.5  # 5 is average, scale around it

    # 6. Venue effect
    if venue == "away":
        score += 8
    elif venue == "neutral":
        score += 3

    # 7. Crowd pressure (synthetic)
    score += crowd_pressure * 0.8

    # 8. Format: Test matches have latent pressure from duration
    if fmt == "Test":
        score += 5

    # 9. Strike rate pressure (very slow or very fast both add pressure)
    sr = row.get("strike_rate", 100)
    if situation == "Chasing" and sr < 80:
        score += 8  # too slow while chasing

    # Clip to 0–100
    return float(np.clip(score, 0, 100))


def pressure_label(score: float) -> str:
    if score < 35:
        return "Low"
    elif score < 65:
        return "Medium"
    else:
        return "High"


# ── Row generator ──────────────────────────────────────────────────────────────

def generate_row(fmt: str) -> dict:
    total_overs = {"T20": 20, "ODI": 50, "Test": 90}[fmt]
    overs_done = round(np.random.uniform(0.1, total_overs - 0.5), 1)
    overs_remaining = round(total_overs - overs_done, 1)

    wickets = int(np.random.choice(range(10), p=[0.18, 0.18, 0.15, 0.13, 0.1, 0.09, 0.07, 0.05, 0.03, 0.02]))
    situation = np.random.choice(SITUATIONS)
    stage = (
        "Powerplay" if overs_done <= (6 if fmt != "Test" else 15)
        else "Death" if overs_remaining < (4 if fmt == "T20" else 10)
        else "Middle"
    )

    # Runs and balls
    balls_faced = int(np.random.randint(1, 80))
    runs_scored = int(np.random.randint(0, balls_faced + 20))
    strike_rate = round((runs_scored / balls_faced * 100) if balls_faced > 0 else 0, 2)

    # Run rates
    if situation == "Chasing":
        target = int(np.random.randint(100, 350 if fmt != "T20" else 230))
        runs_so_far = int(np.random.randint(0, target))
        runs_needed = target - runs_so_far
        crr = round(runs_so_far / overs_done if overs_done > 0 else 0, 2)
        rrr = round(runs_needed / overs_remaining if overs_remaining > 0 else 0, 2)
    else:
        crr = round(np.random.uniform(4, 12), 2)
        rrr = round(np.random.uniform(3, 10), 2)

    venue_name = np.random.choice(list(VENUES.keys()))
    venue_type = VENUES[venue_name]
    opp_strength = int(np.random.randint(1, 11))
    crowd_pressure = round(np.random.uniform(0, 10), 2)

    row = {
        "player_name": np.random.choice(PLAYERS),
        "format": fmt,
        "runs_scored": runs_scored,
        "balls_faced": balls_faced,
        "strike_rate": strike_rate,
        "wickets_fallen": wickets,
        "overs_remaining": overs_remaining,
        "required_run_rate": rrr,
        "current_run_rate": crr,
        "situation": situation,
        "venue": venue_name,
        "venue_type": venue_type,
        "crowd_pressure": crowd_pressure,
        "opposition_strength": opp_strength,
        "match_stage": stage,
    }

    score = compute_pressure_score(row)
    row["pressure_score"] = round(score, 2)
    row["pressure_level"] = pressure_label(score)
    return row


def generate_dataset(n: int = 5000) -> pd.DataFrame:
    rows = []
    for _ in range(n):
        fmt = np.random.choice(FORMATS, p=[0.45, 0.35, 0.20])
        rows.append(generate_row(fmt))
    df = pd.DataFrame(rows)
    return df


if __name__ == "__main__":
    print("Generating cricket pressure dataset …")
    df = generate_dataset(5000)
    out = Path(__file__).parent / "cricket_pressure_dataset.csv"
    df.to_csv(out, index=False)
    print(f"✅ Saved {len(df)} rows → {out}")
    print(df["pressure_level"].value_counts())
    print(df.head(3).to_string())