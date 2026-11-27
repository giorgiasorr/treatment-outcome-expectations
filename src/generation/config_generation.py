"""
Configuration file for synthetic patient post generation.

This file defines:
- dataset structure
- label space
- prompt strategy allocation
- subreddit sources
- generation constraints
- file paths
"""

import os
from datetime import datetime

# -----------------------------------------------------------------------------
# PATH SETUP 
# -----------------------------------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

PROJECT_ROOT = os.path.abspath(os.path.join(BASE_DIR, "..", ".."))

DATA_DIR = os.path.join(PROJECT_ROOT, "data")

SYNTHETIC_DIR = os.path.join(DATA_DIR, "synthetic")
RAW_DIR = os.path.join(SYNTHETIC_DIR, "raw")
PROCESSED_DIR = os.path.join(SYNTHETIC_DIR, "processed")

os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(PROCESSED_DIR, exist_ok=True)

OUTPUT_RAW_JSONL = os.path.join(RAW_DIR, "synthetic_posts.jsonl")
OUTPUT_FINAL_CSV = os.path.join(PROCESSED_DIR, "synthetic_posts.csv")

# -----------------------------------------------------------------------------
# FOR RUN VERSION
# -----------------------------------------------------------------------------

def get_next_run_version(base_dir):
    import os

    existing = [d for d in os.listdir(base_dir) if d.startswith("run_v")]

    if not existing:
        return 1

    versions = []

    for d in existing:
        try:
            v = int(d.split("_")[0].replace("run_v", ""))
            versions.append(v)
        except:
            pass

    return max(versions, default=0) + 1

# -----------------------------------------------------------------------------
# DATASET SIZE CONFIGURATION
# -----------------------------------------------------------------------------

DATASET_SIZE = 1002

STRATEGY_SPLIT = {
    "controlled": 334,
    "fewshot": 334,
    "zeroshot": 334
}

STRATEGY_SEEDS = {
    "controlled": 1,
    "fewshot": 2,
    "zeroshot": 3
}

RUN_VERSION = get_next_run_version(RAW_DIR)

RUN_ID = f"exp_v{RUN_VERSION}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

# -----------------------------------------------------------------------------
# SUBREDDIT SOURCE CONTROL
# -----------------------------------------------------------------------------

SUBREDDITS = [
    # mental health
    "anxiety",
    "bipolarreddit",
    "depression",
    "mentalhealth",
    "ptsd",
    "healthanxiety",

    # physical / general health
    "askdocs",
    "medical_advice",
    "chronicillness",
    "cancer",
    "diabetes",
    "pcos"
]


# -----------------------------------------------------------------------------
# POST STRUCTURE CONSTRAINTS
# -----------------------------------------------------------------------------

POST_CONSTRAINTS = {
    "min_words": 30,
    "max_words": 300
} 


# -----------------------------------------------------------------------------
# EXPECTATION STRUCTURE DESIGN
# -----------------------------------------------------------------------------

EXPECTATION_DISTRIBUTION = {
    "single_expectation": 0.80,
    "multi_expectation": 0.20
}

MULTI_EXPECTATION_RULE = "contrastive_only"

MULTI_EXPECTATION_PATTERNS = [
    "hope_vs_doubt",
    "improvement_vs_side_effect",
    "short_term_vs_long_term",
    "belief_vs_fear",
    "professional_vs_social_conflict"
]


# -----------------------------------------------------------------------------
# LABEL SPACE (matches annotation guidelines exactly)
# -----------------------------------------------------------------------------

OUTCOME_TYPE_LABELS = ["positive", "negative", "neutral"]
CERTAINTY_LABELS = ["low", "medium", "high"]
TEMPORAL_LABELS = ["prospective", "retrospective"]

SOURCE_OF_BELIEF_LABELS = [
    "professional",
    "personal",
    "self_efficacy",
    "social",
    "media",
    "cultural",
    "not_specified"
]


LABEL_COMBINATIONS = (
    len(OUTCOME_TYPE_LABELS)
    * len(CERTAINTY_LABELS)
    * len(TEMPORAL_LABELS)
    * len(SOURCE_OF_BELIEF_LABELS)
)


# -----------------------------------------------------------------------------
# EXPECTATION GENERATION SETTINGS
# -----------------------------------------------------------------------------

EXPECTED_MEAN_EXPECTATIONS = {
    "controlled": 1.3,
    "fewshot": 1.1,
    "zeroshot": 1.0
}


# -----------------------------------------------------------------------------
# CONTROLLED GENERATION STRUCTURE
# -----------------------------------------------------------------------------

CONTROLLED_CLUSTERS = 10

CONTROLLED_CLUSTER_NAMES = [
    "professional_optimism",
    "uncertainty_hope",
    "fear_side_effects",
    "skepticism",
    "retrospective_disappointment",
    "self_efficacy_recovery",
    "social_influence",
    "media_influence",
    "functional_recovery",
    "ambivalence"
]

CLUSTERS = {
    i: name for i, name in enumerate(CONTROLLED_CLUSTER_NAMES, start=1)
}

# INTERNAL ONLY (DO NOT EXPORT TO FINAL DATASET)
# cluster_id is used ONLY for controlled sampling + prompt conditioning

# -----------------------------------------------------------------------------
# HYBRID CLUSTER SPECIFICATION (HARD + SOFT CONTROL)
# -----------------------------------------------------------------------------

CLUSTER_SPEC = {

    "professional_optimism": {
        "hard": {
            "outcome_type": ["positive"],
            "temporal": ["prospective"],
            "certainty": ["medium", "high"],
            "source": ["professional", "not_specified"]
        },
        "soft": {
            "certainty": {
                "medium": 0.65,
                "high": 0.35
            },
            "source": {
                "professional": 0.55,
                "not_specified": 0.45
            }
        }
    },

    "uncertainty_hope": {
        "hard": {
            "outcome_type": ["positive"],
            "temporal": ["prospective"],
            "certainty": ["low", "medium"],
            "source": ["social", "not_specified", "personal"]
        },
        "soft": {
            "certainty": {
                "low": 0.45,
                "medium": 0.55
            },
            "source": {
                "social": 0.35,
                "not_specified": 0.45,
                "personal": 0.20
            }
        }
    },

    "fear_side_effects": {
        "hard": {
            "outcome_type": ["negative", "neutral"],
            "temporal": ["prospective"],
            "certainty": ["low", "medium"],
            "source": ["social", "media", "not_specified"]
        },
        "soft": {
            "certainty": {
                "low": 0.55,
                "medium": 0.45
            },
            "source": {
                "media": 0.45,
                "social": 0.25,
                "not_specified": 0.30
            }
        }
    },

    "skepticism": {
        "hard": {
            "outcome_type": ["negative", "neutral"],
            "temporal": ["prospective"],
            "certainty": ["low"],
            "source": ["personal", "media", "not_specified"]
        },
        "soft": {
            "certainty": {
                "low": 1.0
            },
            "source": {
                "personal": 0.40,
                "media": 0.35,
                "not_specified": 0.25
            }
        }
    },

    "retrospective_disappointment": {
        "hard": {
            "outcome_type": ["negative"],
            "temporal": ["retrospective"],
            "certainty": ["low", "medium"],
            "source": ["personal"]
        },
        "soft": {
            "certainty": {
                "low": 0.6,
                "medium": 0.4
            },
            "source": {
                "personal": 1.0
            }
        }
    },

    "self_efficacy_recovery": {
        "hard": {
            "outcome_type": ["positive"],
            "temporal": ["prospective"],
            "certainty": ["medium", "high"],
            "source": ["self_efficacy"]
        },
        "soft": {
            "certainty": {
                "medium": 0.55,
                "high": 0.45
            },
            "source": {
                "self_efficacy": 1.0
            }
        }
    },

    "social_influence": {
        "hard": {
            "outcome_type": ["positive", "neutral"],
            "temporal": ["prospective"],
            "certainty": ["medium"],
            "source": ["social"]
        },
        "soft": {
            "certainty": {
                "medium": 1.0
            },
            "source": {
                "social": 1.0
            }
        }
    },

    "media_influence": {
        "hard": {
            "outcome_type": ["positive", "neutral", "negative"],
            "temporal": ["prospective"],
            "certainty": ["low", "medium"],
            "source": ["media"]
        },
        "soft": {
            "certainty": {
                "low": 0.65,
                "medium": 0.35
            },
            "source": {
                "media": 1.0
            }
        }
    },

    "functional_recovery": {
        "hard": {
            "outcome_type": ["positive"],
            "temporal": ["prospective"],
            "certainty": ["medium"],
            "source": ["not_specified", "personal"]
        },
        "soft": {
            "certainty": {
                "medium": 1.0
            },
            "source": {
                "not_specified": 0.7,
                "personal": 0.3
            }
        }
    },

    "ambivalence": {
        "hard": {
            "outcome_type": ["positive", "negative"],
            "temporal": ["prospective"],
            "certainty": ["low", "medium"],
            "source": ["personal", "social", "not_specified"]
        },
        "soft": {
            "certainty": {
                "low": 0.55,
                "medium": 0.45
            },
            "source": {
                "personal": 0.4,
                "social": 0.35,
                "not_specified": 0.25
            }
        },
        "special": "MUST_GENERATE_TWO_EXPECTATIONS_OPPOSING"
    }
}

# -----------------------------------------------------------------------------
# RANDOMNESS CONTROL
# -----------------------------------------------------------------------------

RANDOM_SEED = 42


# -----------------------------------------------------------------------------
# MODEL SETTINGS
# -----------------------------------------------------------------------------

MODEL_NAME = "qwen2.5:7b-instruct"

GENERATION_PARAMS = {
    "temperature": 0.4,
    "top_p": 0.9,
    "repeat_penalty": 1.1,
    "num_ctx": 8192
}


# -----------------------------------------------------------------------------
# OUTPUT DATASET SCHEMA (FINAL)
# -----------------------------------------------------------------------------

"""
FINAL OUTPUT FORMAT:

{
    "post_id": str,
    "subreddit": str,
    "strategy": str,
    "post_text": str,

    "expectations": [
        {
            "expectation_text": str,
            "labels": {
                "outcome_type": "positive | negative | neutral",
                "certainty": "low | medium | high",
                "temporal": "prospective | retrospective",
                "source": "professional | personal | self_efficacy | social | media | cultural | not_specified"
            }
        }
    ]
}
"""


# -----------------------------------------------------------------------------
# VALIDATION RULES
# -----------------------------------------------------------------------------

VALIDATION_RULES = {
    "must_include_treatment_context": True,
    "must_include_expectation": True,
    "max_expectations_per_post": 2,
    "min_expectations_per_post": 1
}

# -----------------------------------------------------------------------------
# LOGGING / DEBUGGING
# -----------------------------------------------------------------------------

DEBUG = True
LOG_LEVEL = "INFO"