"""
Synthetic dataset generator for expectation modeling thesis.

Generates:
- Reddit-style posts
- 1–2 expectation instances per post
- structured labels aligned with annotation schema

Strategies:
- controlled
- fewshot
- zeroshot
"""

import json
import random
import time
import os
import uuid
import re
import unicodedata

from collections import defaultdict
if __package__:
    from .config_generation import *
    from .prompt_builder import build_prompt, OUTPUT_SCHEMA
else:
    from config_generation import *
    from prompt_builder import build_prompt, OUTPUT_SCHEMA

def norm(s):
    return unicodedata.normalize("NFKC", s)

# -----------------------------------------------------------------------------
# MODEL CALL
# -----------------------------------------------------------------------------

def call_model(prompt: str) -> str:
    import ollama

    response = ollama.chat(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": "You are a strict JSON generator for NLP dataset creation. Follow instructions exactly."
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        options=GENERATION_PARAMS
    )

    return response["message"]["content"]


# -----------------------------------------------------------------------------
# CLUSTER QUOTA SYSTEM
# -----------------------------------------------------------------------------

def build_cluster_quota(n_samples: int, n_clusters: int):
    base = n_samples // n_clusters
    remainder = n_samples % n_clusters

    quota = {i: base for i in range(1, n_clusters + 1)}

    for i in range(1, remainder + 1):
        quota[i] += 1

    return quota


def sample_cluster(cluster_quota: dict):
    available = [c for c, n in cluster_quota.items() if n > 0]

    if not available:
        # fallback instead of crashing
        return random.choice(list(cluster_quota.keys()))

    return random.choice(available)


# -----------------------------------------------------------------------------
# SAFE JSON PARSER
# -----------------------------------------------------------------------------

def repair_json_prompt(raw_output: str, original_prompt: str):
    return f"""
The previous output was invalid JSON.

Fix it.

RULES:
- Output ONLY valid JSON
- Do NOT add explanations
- Do NOT change meaning
- Do NOT reformat content except to fix JSON syntax

INVALID OUTPUT:
{raw_output}

REQUIRED FORMAT:
{OUTPUT_SCHEMA}
"""

def safe_json_load(text):
    text = text.replace("\n", " ").replace("\r", " ")
    
    try:
        return json.loads(text)

    except json.JSONDecodeError:
        try:
            text = text.strip().replace("```json", "").replace("```", "")
            return json.loads(text)

        except Exception:
            match = re.search(r"\{.*\}", text, re.DOTALL)
            if match:
                return json.loads(match.group(0))
            raise


# -----------------------------------------------------------------------------
# VALIDATION (STRUCTURAL ONLY — NOT SEMANTIC)
# -----------------------------------------------------------------------------

def is_valid_output(obj):
    try:
        if not isinstance(obj, dict):
            return False

        if "post_text" not in obj:
            return False

        if "expectations" not in obj:
            return False

        if not isinstance(obj["expectations"], list):
            return False

        if len(obj["expectations"]) < 1 or len(obj["expectations"]) > 2:
            return False

        for exp in obj["expectations"]:
            if "expectation_text" not in exp:
                return False
            if "labels" not in exp:
                return False

            labels = exp["labels"]
            required = ["outcome_type", "certainty", "temporal", "source"]

            for r in required:
                if r not in labels:
                    return False

        return True

    except Exception:
        return False

# -----------------------------------------------------------------------------
# LIGHT QUALITY FILTER (NOT OVER-STRICT)
# -----------------------------------------------------------------------------

EXPECTATION_CUES = [
    "hope", "think", "believe", "expect",
    "doubt", "not sure", "unsure", "might",
    "probably", "definitely", "guess", "afraid"
]

TREATMENT_CUES = [
    "medication", "meds", "therapy", "cbt", "treatment",
    "drug", "dose", "antidepressant", "ssri", "pill",
    "taking", "started", "prescribed"
]

BAD_PATTERNS = [
    "we'll see",
    "lets see",
]


def contains_any(text, keywords):
    text = text.lower()
    return any(k in text for k in keywords)


def passes_quality_filters(obj):
    post = obj.get("post_text", "")

    # MUST have SOME treatment signal
    if not contains_any(post.lower(), TREATMENT_CUES):
        return False  # hard reject

    # expectations check (soft)
    for exp in obj.get("expectations", []):
        span = exp.get("expectation_text", "").strip()

        # 1. reject empty
        if not span:
            return False

        # 2. quality filter
        if any(b in span.lower() for b in BAD_PATTERNS):
            return False  # only truly generic junk removed
        
        # 3. strict alignment (robust unicode-safe match)
        if norm(span) not in norm(post):
            return False

    return True  # otherwise allow variation

def log_quality_signals(obj):
    post = obj["post_text"].lower()

    has_explicit_cue = any(c in post for c in ["i think", "i believe", "i hope"])
    has_treatment = any(c in post for c in TREATMENT_CUES)

    return {
        "explicit_likely": has_explicit_cue,
        "treatment_present": has_treatment
    }

# -----------------------------------------------------------------------------
# MAIN GENERATION LOOP
# -----------------------------------------------------------------------------

def generate_dataset(test_mode=False, test_n_per_strategy=334):
    dataset = []
    failed = []

    failed_by_strategy = defaultdict(int)

    # LIVE LABEL TRACKING

    label_stats = {
        "controlled": {},
        "fewshot": {},
        "zeroshot": {}
    }
    
    def update_stats(strategy, parsed):
        for exp in parsed.get("expectations", []):
            labels = exp.get("labels", {})

            key = (
                labels.get("outcome_type"),
                labels.get("certainty"),
                labels.get("temporal"),
                labels.get("source")
            )

            label_stats[strategy][key] = label_stats[strategy].get(key, 0) + 1

    strategy_split = STRATEGY_SPLIT.copy()

    if test_mode:
        strategy_split = {k: test_n_per_strategy for k in strategy_split.keys()}

    experiment_config = {
        "test_mode": test_mode,
        "strategy_split": strategy_split,
        "seed": RANDOM_SEED,
        "model": MODEL_NAME
    }


    print("TEST MODE:", test_mode)
    print("STRATEGY SPLIT:", strategy_split)

    for strategy, count in strategy_split.items():

        # STRATEGY-SPECIFIC SEED
        random.seed(STRATEGY_SEEDS.get(strategy, RANDOM_SEED))

        # CONTROLLED QUOTA ONLY
        cluster_quota: dict[int, int] = {}

        if strategy == "controlled":
            cluster_quota = build_cluster_quota(count, CONTROLLED_CLUSTERS)

        for i in range(count):
            sample_start = time.time()

            # SELECT CLUSTER (INTERNAL ONLY)
            if strategy == "controlled":
                cluster_id = sample_cluster(cluster_quota)
                cluster_quota[cluster_id] -= 1
            else:
                cluster_id = None

            subreddit = random.choice(SUBREDDITS)

            print(f"[{i+1}/{count}] Strategy: {strategy} | Cluster: {cluster_id}")

            prompt = build_prompt(strategy, cluster_id, subreddit)

            # GENERATION WITH RETRY
            success = False
            max_retries = 4
            raw_output = None
            parsed = None

            # MAIN RETRY LOOP
            for attempt in range(max_retries):
                print(f"  Attempt {attempt + 1}")

                try:
                    start_time = time.time()

                    # 1. FIRST GENERATION
                    raw_output = call_model(prompt)

                    end_time = time.time()
                    print(f"  MODEL TIME: {end_time - start_time:.2f}s")

                     # 2. TRY PARSING
                    try:
                        parsed = safe_json_load(raw_output)

                    except Exception:
                        print("  JSON FAILED → REPAIR MODE")

                        repair_prompt = repair_json_prompt(raw_output, prompt)
                        raw_output = call_model(repair_prompt)

                        parsed = safe_json_load(raw_output)


                    # 3. VALIDATION
                    if is_valid_output(parsed) and passes_quality_filters(parsed):

                        cluster_name = None

                        if strategy == "controlled" and cluster_id is not None:
                            cluster_name = CLUSTERS[cluster_id]

                        final_sample = {
                            "post_id": str(uuid.uuid4()),
                            "subreddit": subreddit,
                            "strategy": strategy,
                            "cluster_id": cluster_id,
                            "cluster_name": cluster_name,
                            "post_text": parsed["post_text"],
                            "expectations": parsed["expectations"]
                            }

                        dataset.append(final_sample)
                        success = True

                        update_stats(strategy, parsed)

                        print(f"  Sample completed in {time.time() - sample_start:.2f}s")

                        break

                except Exception as e:
                    print(f"Retry {attempt + 1} failed: {e}")
                    print("RAW OUTPUT WAS:\n", raw_output if raw_output else "None")
                    time.sleep(1)
            
            # FALLBACK
            if not success and strategy == "controlled" and cluster_id is not None:
                print("  fallback retry WITHOUT cluster constraint")

                fallback_prompt = build_prompt(
                    strategy="zeroshot",
                    cluster_id=None,
                    subreddit=subreddit
                )

                try:
                    raw_output = call_model(fallback_prompt)
                    parsed = safe_json_load(raw_output)

                    if is_valid_output(parsed) and passes_quality_filters(parsed):

                        dataset.append({
                            "post_id": str(uuid.uuid4()),
                            "subreddit": subreddit,
                            "strategy": strategy,
                            "cluster_id": cluster_id,
                            "cluster_name": CLUSTERS.get(cluster_id),
                            "post_text": parsed["post_text"],
                            "expectations": parsed["expectations"]
                        })

                        success = True
                        update_stats(strategy, parsed)

                        print(f"  fallback SUCCESS in {time.time() - sample_start:.2f}s")

                except Exception:
                    print("  fallback also failed")


            # FINAL FAILURE
            if not success:
                failed.append({
                    "strategy": strategy,
                    "cluster_id": cluster_id,
                    "cluster_name": CLUSTERS.get(cluster_id) if cluster_id is not None else None,
                    "subreddit": subreddit,
                    "error": "max_retries_exceeded",
                    "raw_output": raw_output
                })
                

                failed_by_strategy[strategy] += 1
                print(f"  FAILED after {max_retries} attempts ({time.time() - sample_start:.2f}s)")

    print("\n--- GENERATION SUMMARY ---")
    print("Total samples:", len(dataset))
    print("Failed samples:", len(failed))
    print("\nFAILED BY STRATEGY:")
    print(dict(failed_by_strategy))

    return dataset, failed, experiment_config


# -----------------------------------------------------------------------------
# SAVE OUTPUT
# -----------------------------------------------------------------------------

def save_data(dataset, failed, experiment_config):
    os.makedirs(RAW_DIR, exist_ok=True)

    run_dir = os.path.join(RAW_DIR, RUN_ID)
    os.makedirs(run_dir, exist_ok=True)

    # SAVE DATASET
    output_path = os.path.join(run_dir, "raw_dataset.jsonl")
    failed_path = os.path.join(run_dir, "failed_samples.jsonl")

    with open(output_path, "w", encoding="utf-8") as f:
        for item in dataset:
            f.write(json.dumps(item) + "\n")

    with open(failed_path, "w", encoding="utf-8") as f:
        for item in failed:
            f.write(json.dumps(item) + "\n")

    # SAVE EXPERIMENT CONFIG
    config_path = os.path.join(run_dir, "experiment_config.json")
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(experiment_config, f, indent=2)

    # SAVE MANIFEST 
    total = len(dataset) + len(failed)

    manifest = {
        "run_id": RUN_ID,
        "n_samples": len(dataset),
        "n_failed": len(failed),
        "success_rate": len(dataset) / total if total > 0 else 0.0,
        "test_mode": experiment_config["test_mode"],
        "random_seed": RANDOM_SEED,
        "strategy_seeds": STRATEGY_SEEDS,
        "python_seeded": True,
        "model_name": MODEL_NAME,
        "generation_params": GENERATION_PARAMS,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
    }

    manifest_path = os.path.join(run_dir, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    

    print(f"\nSaved dataset to: {output_path}")
    print(f"Saved failures to: {failed_path}")


# -----------------------------------------------------------------------------
# ENTRY POINT
# -----------------------------------------------------------------------------

if __name__ == "__main__":
    
    # global fallback seed (keeps everything stable)
    random.seed(RANDOM_SEED)

    # GLOBAL TIMER START
    global_start_time = time.time()
    print("\n=== GENERATION START ===")
    print("Start time:", time.strftime("%Y-%m-%d %H:%M:%S"))
    print("RUN ID:", RUN_ID) 

    # Run generation

    # for test generation:
    # dataset, failed, experiment_config = generate_dataset(
    # test_mode=True,
    # test_n_per_strategy=30)

    #for actual generation: 
    dataset, failed, experiment_config = generate_dataset(test_mode=False)

    save_data(dataset, failed, experiment_config)

    # GLOBAL TIMER END
    global_end_time = time.time()
    total_time = global_end_time - global_start_time

    print("\n=== GENERATION COMPLETE ===")
    print("End time:", time.strftime("%Y-%m-%d %H:%M:%S"))
    
    mins = int(total_time // 60)
    secs = int(total_time % 60)
    print(f"Total duration: {mins} min {secs} sec")
