"""Shared configuration, schema mappings, and dye metadata for EcoDyePredict."""

import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_FILE = ROOT / "data" / "EcoDyePredict_synthetic_dataset.csv"
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"

FEATURES = ["pH", "dosage_g_L", "conc_mg_L", "time_min", "temp_C"]
TARGET = "removal_pct"
EXPORT_COLUMNS = FEATURES + [TARGET, "dye", "adsorbent", "source_dataset"]

SEED = 42
PRIMARY_DYE = "methylene blue"

COLUMN_ALIASES = {
    "Dye_Type": "dye",
    "Initial_Dye_Concentration_mg_L": "conc_mg_L",
    "Adsorbent_Dosage_g_L": "dosage_g_L",
    "pH": "pH",
    "Contact_Time_min": "time_min",
    "Temperature_C": "temp_C",
    "Removal_Efficiency_percent": "removal_pct",
    "Adsorbent": "adsorbent",
}

FEATURE_LABELS = {
    "pH": "pH",
    "dosage_g_L": "PSH Dosage (g/L)",
    "conc_mg_L": "Initial Dye Concentration (mg/L)",
    "time_min": "Contact Time (min)",
    "temp_C": "Temperature (°C)",
}

DYE_INFO = {
    "methylene blue": {
        "class": "Cationic (Thiazine)",
        "optimal_pH": "Neutral to Alkaline pH (7.0 – 10.0)",
        "mechanism": (
            "Deprotonation of pumpkin seed husk (PSH) hydroxyl and carboxyl groups "
            "above the point of zero charge creates a negatively charged surface, "
            "strongly attracting cationic MB+ molecules via electrostatic attraction."
        ),
        "notes": "Peak removal observed around pH 7.5 – 9.0 with higher dosage and longer contact time.",
    },
    "crystal violet": {
        "class": "Cationic (Triarylmethane)",
        "optimal_pH": "Neutral to Mildly Alkaline pH (6.0 – 9.0)",
        "mechanism": (
            "Surface ionization of cellulose, hemicellulose, and lignin functional groups "
            "enhances electrostatic attraction, hydrogen bonding, and pi-pi interactions "
            "with aromatic triarylmethane rings."
        ),
        "notes": "High removal sustained around pH 6.0 – 9.2 at moderate-to-high adsorbent dosages.",
    },
    "congo red": {
        "class": "Anionic (Benzidine Diazo)",
        "optimal_pH": "Acidic pH (2.0 – 6.0)",
        "mechanism": (
            "At acidic pH, protonation of PSH surface hydroxyl and amine-containing protein sites "
            "yields a positively charged surface that binds negatively charged Congo Red sulfonate groups; "
            "excess OH- ions at alkaline pH cause electrostatic repulsion."
        ),
        "notes": "Efficiency drops noticeably above pH 8.0; best performance occurs at pH 3.0 – 5.5.",
    },
}
