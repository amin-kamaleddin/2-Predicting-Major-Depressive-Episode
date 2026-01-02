# Tier Lists

TIER_1 = [
    "CATAG3",
    "IRSEX",
    "IRMARIT_ABS",
    "IRPINC3_ABS",
    "SVYRDUDANY",
    "WRKDRGHLP_ABS",
]

TIER_2 = TIER_1 + [
    "IRSUICTHNK",
    "KSSLR6MAX_ABS",
    "RCVYMHPRB",
]

TIER_3 = TIER_2 + [
    "ILLEMFLAG",
    "IRIMPGOUT_ABS",
    "WHODASDASC",
    "MJCMOTHYR",
    "MJSMKYR",
    "ILLEMMON",
    "COCLALCUSE",
    "DIFOBTCRK",
    "MHNTENFCV",
    "MHNTINSCV",
]

TIERS = {
    "Tier_1_Basic": TIER_1,
    "Tier_2_Clinical": TIER_2,
    "Tier_3_Personalized": TIER_3,
}


# Export
import pandas as pd
from pathlib import Path

OUTPUT_DIR = Path("../tiers")
OUTPUT_DIR.mkdir(exist_ok=True)

for tier_name, features in TIERS.items():
    pd.DataFrame({"feature": features}).to_csv(
        OUTPUT_DIR / f"{tier_name.lower()}_features.csv",
        index=False
    )