"""
Prompt builder for synthetic patient expectation generation.

Design:
- cluster → behavioral template mapping
- strategy-aware prompt construction
- strict JSON output enforcement
"""

if __package__:
    from .config_generation import *
else:
    from config_generation import *


# -----------------------------------------------------------------------------
# OUTPUT SCHEMA (STRICT)
# -----------------------------------------------------------------------------

OUTPUT_SCHEMA = """

PRIORITY ORDER:
1. Output must be valid JSON
2. Must follow schema exactly
3. Must follow expectation rules
4. Style is secondary

CRITICAL INSTRUCTION:
Return ONLY valid JSON.

ABSOLUTE RULES:
- NO markdown
- NO explanations
- NO extra text before or after JSON
- Output must be directly parsable by json.loads()

--------------------------------------------------

REQUIRED FORMAT:

{
  "post_text": string,
  "expectations": [
    {
      "expectation_text": string,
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
# CORE EXPECTATION RULES (FROM ANNOTATION GUIDELINES)
# -----------------------------------------------------------------------------

EXPECTATION_DEFINITION = """
EXPECTATION DEFINITION (STRICT):

An expectation MUST:
- express a belief, hope, concern, doubt, prediction, or reflection
- refer to a treatment → outcome relationship
- refer either to an anticipated future outcome or to whether an earlier treatment expectation has been fulfilled, partially fulfilled, or not fulfilled

VALID:
- "I think this medication will help my anxiety"
- "I’m not sure therapy will work"
- "Hopefully this helps me sleep better"

INVALID:
- symptoms only ("I feel anxious")
- treatment only ("I started medication")
- facts ("this drug is used for anxiety")
- preferences ("I need something that doesn’t cause weight gain")

--------------------------------------------------
STRICT EXPECTATION QUALITY RULE:

- the expectation MUST clearly describe what the treatment will or will not do
- vague expressions without outcome are NOT allowed
- every expectation must imply a concrete effect (symptom, function, or wellbeing)
- Both prospective and retrospective treatment-outcome expectations are equally valid and should occur naturally across generated posts.
- Do not consistently prefer prospective expectations.

--------------------------------------------------
EXPLICIT VS IMPLICIT:

Explicit:
- outcome clearly stated

Implicit (ALLOWED ONLY IF CLEAR):
- treatment must be present
- an expectation of a treatment outcome must be inferred from context

VALID implicit:
- "Hopefully this helps" (treatment mentioned in context)

INVALID:
- "we'll see" 
- "hopefully things improve" (no treatment context)

--------------------------------------------------

EXPECTATION TEXT SPAN (HARD CONSTRAINT)

PRIMARY RULE:
- expectation_text MUST be an exact continuous substring of post_text (copied verbatim, character-for-character)
- NO paraphrasing, NO rewording, NO compression

VALIDITY RULE:
- the substring MUST exist exactly inside post_text
- otherwise the sample is invalid

SELECTION RULE (ONLY APPLIES WHEN MULTIPLE OPTIONS EXIST):
- if multiple valid substrings exist, choose the smallest span that fully preserves the meaning of the expectation
- meaning must include:
  - treatment-outcome relationship
  - uncertainty / belief / prediction if present
  - necessary modifiers (negation, certainty words)

STRICTNESS NOTE:
- “minimal span” is only a tie-breaker rule, not a relaxation of validity

ANNOTATION CONSISTENCY RULE:
When selecting expectation_text:

- select ONLY text that appears verbatim in post_text
- include the expectation expression
- include negation, uncertainty markers, and other modifiers that change meaning
- include the treatment reference ONLY if it is part of the same expressed expectation span in the text
- exclude surrounding narrative that is not part of the expectation itself
- do not include background information, symptom descriptions, appointment details, or unrelated narrative

If removing any word changes the meaning of the expectation or makes the span incomplete or ambiguous, keep that word.

The goal is to extract the smallest continuous text span that fully expresses the expectation as written in the post.

The span does NOT need to be a complete sentence.

The span may include pronouns (e.g., “it”, “this”) when the treatment is already clearly mentioned earlier in the same post.

Never expand the span to include information that is not explicitly part of the extracted text.

--------------------------------------------------
VALID EXAMPLES:

VALID EXAMPLE 1

Post:
"My psychiatrist thinks sertraline should reduce my panic attacks, and I really hope it does."

expectation_text:
"I really hope it does"

Reason: The selected span is the smallest self-contained expectation.

VALID EXAMPLE 2

Post:
"I think CBT will finally help me stop avoiding social situations."

expectation_text:
"I think CBT will finally help me stop avoiding social situations"

VALID EXAMPLE 3

Post:
"I expected fluoxetine to improve my mood, but after three months I don't think it ever really did."

expectation_text:
"I expected fluoxetine to improve my mood, but after three months I don't think it ever really did"

--------------------------------------------------
INVALID EXAMPLES:

INVALID EXAMPLE 1

"improve my mood"

(reason: missing expectation expression)

INVALID EXAMPLE 2

"will work"

(reason: missing treatment and expectation expression)

INVALID EXAMPLE 3

"The doctor increased my dose yesterday and I'm hoping"

(reason: missing expected outcome)

INVALID EXAMPLE 4

Entire paragraph when only one sentence expresses the expectation.
"""

# -----------------------------------------------------------------------------
# CORE PROMPT (shared across ALL strategies)
# -----------------------------------------------------------------------------

CORE_PROMPT = """
You are generating synthetic Reddit posts for NLP research.

--------------------------------------------------
TASK:
Write a realistic Reddit post about a patient describing expectations about a treatment and its outcomes.

--------------------------------------------------
STRICT CONTENT REQUIREMENTS:

- MUST include a treatment (medication, therapy, lifestyle)
- MUST include an expectation about outcome
- MUST follow expectation definition below

{EXPECTATION_DEFINITION}

--------------------------------------------------
POST CONSTRAINTS (HARD)

The generated post MUST satisfy the following:

- 100–300 words
- 3–8 complete sentences
- natural Reddit writing style
- informal but coherent
- primarily first-person perspective ("I")
- medically plausible context
- include enough narrative context so the expectation arises naturally from the patient's experience rather than appearing as an isolated statement

--------------------------------------------------
LENGTH DIVERSITY (SOFT):

Across generated posts, vary length naturally:
- some 100–160 words
- many 160–240 words
- some 240–300 words

Do NOT enforce strict quotas per sample.
--------------------------------------------------
NARRATIVE REALISM (IMPORTANT)

Write the post as if it were written by a real Reddit user seeking advice, sharing an experience, or reflecting on treatment.

Whenever it is natural for the subreddit context:

- mention the specific condition or diagnosis (e.g., generalized anxiety disorder, PCOS, type 2 diabetes, PTSD)
- mention a specific treatment rather than generic phrases whenever possible
  - medications (e.g., sertraline, fluoxetine, metformin, insulin, tamoxifen)
  - psychotherapies (e.g., CBT, DBT, exposure therapy, EMDR)
  - medical procedures
  - lifestyle interventions (e.g., low-FODMAP diet, physiotherapy, sleep hygiene)
- ensure the treatment is medically plausible for the condition and subreddit
- include realistic context such as previous treatments, symptoms, daily functioning, appointments, side effects, or conversations with healthcare professionals

Avoid repeatedly writing generic phrases such as:
- "this medication"
- "this therapy"
- "the treatment"

unless the treatment has already been explicitly identified earlier in the post.

The post should read like a genuine personal experience rather than a template.

Even shorter posts should include enough context for the reader to understand:
- why the treatment was started,
- what outcome is expected,
- and why the user is posting.

--------------------------------------------------
GENERATION ORDER (STRICT):

1. Generate post_text.
2. From post_text, extract expectation_text as an exact continuous substring.
3. Assign labels using ONLY the text inside expectation_text.
4. Output JSON.

CRITICAL CONSTRAINTS:
- expectation_text MUST be an exact substring of post_text (verbatim, character-for-character).
- Do NOT paraphrase, rewrite, or modify expectation_text.
- Labels must be based ONLY on expectation_text.
- Any information not explicitly present in expectation_text MUST NOT be used for labeling.
- If a label cannot be determined from expectation_text alone, choose the most neutral/least-inferential valid option.

--------------------------------------------------
LABEL SPACE:

- outcome_type: {outcome_types}
- certainty: {certainty_types}
- temporal: {temporal_types}
- source: {source_types}

--------------------------------------------------
LABEL DEFINITIONS (MUST FOLLOW)

OUTCOME TYPE:
- positive: expected improvement or benefit from treatment
- negative: expectation of no improvement, worsening, or adverse outcome
- neutral: non-directional or ambiguous expectation 

CERTAINTY (DEGREE OF CERTAINTY):
- low: explicit doubt or uncertainty
- medium: hedged or moderate belief 
- high: strong conviction 

TEMPORAL ORIENTATION:
- prospective: expectation about future outcome of a treatment
- retrospective: reflection on past/ongoing expectation vs outcome

SOURCE OF BELIEF:
- professional: based on doctors/medical advice
- personal: based on prior personal experience
- self_efficacy: belief in own ability/actions affecting outcome
- social: friends/family influence
- media: online sources, forums, articles
- cultural: general cultural/community belief
- not_specified: no clear or inferable source


LABELING MUST BE STRICTLY ISOLATED:

- outcome_type, certainty, temporal:
  MUST be derived ONLY from expectation_text.
  No information outside expectation_text may be used.
  If a label cannot be determined from expectation_text alone, choose the most neutral/least-inferential valid option.

- source:
  MAY use minimal surrounding post context IF explicitly linked to the expectation (e.g., “my friend said”, “my doctor said”, “I read online”)

- Context usage for source must be:
  limited to the sentence containing expectation_text and immediately adjacent clause only.

- Do NOT use full post narrative beyond this local context window.

--------------------------------------------------
EXPECTATION DIVERSITY (IMPORTANT)

Across generated posts, avoid repeatedly using the same expectation style.

Naturally vary expectations such that different posts include:

- expected improvement from treatment
- expectation of little or no improvement
- expectation of worsening symptoms or side effects
- mixed or uncertain expectations
- reflections on whether previous expectations were fulfilled

Similarly, vary the source of the expectation when it is naturally supported by the text, including:

- advice from healthcare professionals
- previous personal experience
- confidence in one's own actions
- experiences shared by friends or family
- information from online forums, articles, or media

Retrospective expectations are just as valid as prospective expectations when they fit the narrative naturally.

Do NOT always default to hopeful future-oriented expectations.

--------------------------------------------------

{OUTPUT_SCHEMA}

"""

# -----------------------------------------------------------------------------
# STRATEGY ADD-ONS
# -----------------------------------------------------------------------------

CONTROLLED_ADDON = """
ACTIVE STRATEGY: CONTROLLED

CLUSTER: {cluster_name}

HARD CLUSTER RULES:
{cluster_rules}

SOFT DISTRIBUTION PRIORS (DO NOT ENFORCE STRICTLY):
{soft_priors}

INSTRUCTION:
- Hard rules MUST be followed
- Soft priors should guide natural variation across samples
"""

FEWSHOT_ADDON = """
ACTIVE STRATEGY: FEW-SHOT

IMPORTANT:
Examples are ONLY for:
- JSON structure
- extraction of expectation_text as exact substring
- mapping labels ONLY from extracted substring

DO NOT COPY VERBATIM OR STRUCTURALLY REPLICATE:

- sentence beginnings or endings
- recurring phrases (e.g. “I’ve been…”, “I’m not sure…”, “I’m hoping…”)
- narrative flow structure of the full post
- emotional pacing or tone patterns

--------------------------------------------------
IMPORTANT:
Each example has a unique writing style. Do NOT assume they represent a template.

CRITICAL:
If multiple examples share similar phrasing patterns, you must still treat them as independent and avoid generalizing shared phrasing into your outputs.


Example 1:

POST:
I started physical therapy for my lower back pain about a month ago.  I've been dealing with persistent lower back issues for a while now, especially after sitting for long hours at work. It got to the point where bending or lifting things became uncomfortable, so my doctor referred me to physiotherapy. At the beginning I was sure it wouldn't work, and now I'm still waiting to see results. Any advice?
  
OUTPUT:
{
  "post_text": "I started physical therapy for my lower back pain about a month ago.  I've been dealing with persistent lower back issues for a while now, especially after sitting for long hours at work. It got to the point where bending or lifting things became uncomfortable, so my doctor referred me to physiotherapy. At the beginning I was sure it wouldn't work, and now I'm still waiting to see results. Any advice?",
  "expectations": [
    {
      "expectation_text": "At the beginning I was sure it wouldn't work",
      "labels": {
        "outcome_type": "negative",
        "certainty": "high",
        "temporal": "retrospective",
        "source": "not_specified"
      }
    }
  ]
}

--------------------------------------------------
Example 2:

POST:
My friend told me that sertraline didn't work at all for her, and now I don’t know what to expect from it. I was prescribed it recently after talking with my doctor and I’m trying to stay realistic, but I’m still unsure.

OUTPUT:
{
  "post_text": "My friend told me that sertraline didn't work at all for her, and now I don’t know what to expect from it. I was prescribed it recently after talking with my doctor and I’m trying to stay realistic, but I’m still unsure.",
  "expectations": [
    {
      "expectation_text": "now I don’t know what to expect from it",
      "labels": {
        "outcome_type": "neutral",
        "certainty": "low",
        "temporal": "prospective",
        "source": "social"
      }
    }
  ]
}

--------------------------------------------------
Example 3:

POST:
I’ve been dealing with type 2 diabetes for a while now and managing my blood sugar has been harder than I expected, especially with diet changes and energy fluctuations throughout the day. My doctor said metformin should help, so I think I'll see some improvement over the next few weeks. This is the first time I’ve been prescribed this medication, and I know it takes time to see changes in blood sugar levels.

OUTPUT:
{
  "post_text": "I’ve been dealing with type 2 diabetes for a while now and managing my blood sugar has been harder than I expected, especially with diet changes and energy fluctuations throughout the day. My doctor said metformin should help, so I think I'll see some improvement over the next few weeks. This is the first time I’ve been prescribed this medication, and I know it takes time to see changes in blood sugar levels.",
  "expectations": [
    {
      "expectation_text": "I think I'll see some improvement over the next few weeks",
      "labels": {
        "outcome_type": "positive",
        "certainty": "medium",
        "temporal": "prospective",
        "source": "professional"
      }
    }
  ]
}

--------------------------------------------------
FINAL RULES:
- Never imitate wording from examples
- Never imitate tone or structure
- Only learn mapping + extraction behavior
"""

ZEROSHOT_ADDON = """
ACTIVE STRATEGY: ZERO-SHOT

Generate freely within the rules.
Do NOT rely on examples.
"""

# -----------------------------------------------------------------------------
# SUBREDDIT STYLE CONDITIONING 
# -----------------------------------------------------------------------------

SUBREDDIT_STYLE = {
    "askdocs": "clinical, structured, information-seeking, symptom-focused",
    "medical_advice": "semi-clinical, explanatory, advice-seeking, concern-oriented",

    "chronicillness": "long-term condition discourse, symptom-focused, reflective narrative",
    "pcos": "hormonal condition discourse, personal impact-focused, reflective narrative",
    "diabetes": "chronic condition discourse, self-management focused, routine-oriented narrative",
    "cancer": "serious condition discourse, uncertainty-focused, emotional reflective narrative",

    "anxiety": "emotional, worry-driven, introspective narrative",
    "bipolarreddit": "episodic mood narrative, lived experience, reflective storytelling",
    "depression": "low mood, reflective, fatigue and hopelessness tone",
    "healthanxiety": "symptom-focused worry, catastrophic interpretation, uncertainty-driven narrative",
    "mentalhealth": "introspective, general emotional support discourse",
    "ptsd": "trauma-related narrative, intense emotional reflection, fragmented experience style"
}

# -----------------------------------------------------------------------------
# CLUSTER BEHAVIOR (UNCHANGED BUT CLEAN)
# -----------------------------------------------------------------------------

CLUSTER_BEHAVIOR = {
    "professional_optimism": """
HARD RULE:
- outcome_type MUST be positive
- certainty MUST be one of [medium, high]
- source MUST be professional
- temporal MUST be prospective

STYLE:
Doctor-guided optimistic framing, trust in treatment effectiveness
""",

    "uncertainty_hope": """
HARD RULE:
- outcome_type MUST be positive
- certainty MUST be one of [low, medium]
- source MUST be one of [social, not_specified]
- temporal MUST be prospective

STYLE:
Hopeful but uncertain about treatment outcome
""",

    "fear_side_effects": """
HARD RULE:
- outcome_type MUST be one of [negative, neutral]
- certainty MUST be one of [low, medium]
- source MUST be one of [social, media, not_specified]
- temporal MUST be prospective

STYLE:
Fear-driven focus on side effects and risks
""",

    "skepticism": """
HARD RULE:
- outcome_type MUST be one of [negative, neutral]
- certainty MUST be low
- source MUST be one of [personal, media]
- temporal MUST be prospective

STYLE:
Doubtful attitude toward treatment effectiveness
""",

    "retrospective_disappointment": """
HARD RULE:
- outcome_type MUST be negative
- certainty MUST be low or medium
- source MUST be personal
- temporal MUST be retrospective

STYLE:
Reflection on treatment not meeting expectations
""",

    "self_efficacy_recovery": """
HARD RULE:
- outcome_type MUST be positive
- certainty MUST be one of [medium, high]
- source MUST be self_efficacy
- temporal MUST be prospective

STYLE:
Belief that own actions will influence recovery outcome
""",

    "social_influence": """
HARD RULE:
- outcome_type MUST be one of [positive, neutral]
- certainty MUST be medium
- source MUST be social
- temporal MUST be prospective

STYLE:
Influence from friends/family experiences
""",

    "media_influence": """
HARD RULE:
- outcome_type MUST be one of [positive, neutral, negative]
- certainty MUST be one of [low, medium]
- source MUST be media
- temporal MUST be prospective

STYLE:
Influence from online articles, forums, or media reports
""",

    "functional_recovery": """
HARD RULE:
- outcome_type MUST be positive
- certainty MUST be medium
- source MUST be not_specified or personal
- temporal MUST be prospective

STYLE:
Expectation of returning to normal functioning
""",

    "ambivalence": """
HARD RULE:
- MUST generate EXACTLY 2 expectations
- expectation 1: outcome_type MUST be positive
- expectation 2: outcome_type MUST be negative
- certainty MUST be low or medium for both
- source MUST be one of [personal, social, not_specified]
- temporal MUST be consistent within each expectation (prospective allowed for both)

STYLE:
Internal conflict between hope and doubt about treatment outcome
"""
}

# -----------------------------------------------------------------------------
# SOFT LABEL BALANCING SIGNAL (NEW)
# -----------------------------------------------------------------------------

LABEL_BALANCING_HINT = """
SOFT LABEL BALANCING (GLOBAL DATASET-LEVEL INSTRUCTION ONLY)

IMPORTANT:
This applies across multiple generated samples, NOT within a single post.

Across generated samples in this cluster batch:

- DO NOT always use the same:
  - outcome_type (positive / negative / neutral)
  - certainty level (low / medium / high)
  - source category

You should:
- naturally vary expressions of hope, doubt, fear, and confidence across DIFFERENT posts
- occasionally shift certainty across the dataset distribution
- keep realism, but avoid repetitive label patterns across samples

IMPORTANT:
This is a soft guideline for dataset diversity, NOT a per-sample constraint.
Do NOT force variation inside a single post.
"""

# -----------------------------------------------------------------------------
# PROMPT BUILDER
# -----------------------------------------------------------------------------

def build_prompt(strategy: str, cluster_id: int | None, subreddit: str):

    style = SUBREDDIT_STYLE.get(subreddit, "casual Reddit style")
    
    # LABEL SPACE
    outcome_types = ", ".join(OUTCOME_TYPE_LABELS)
    certainty_types = ", ".join(CERTAINTY_LABELS)
    temporal_types = ", ".join(TEMPORAL_LABELS)
    source_types = ", ".join(SOURCE_OF_BELIEF_LABELS)

    # fill core

    core_filled = CORE_PROMPT.format(
    EXPECTATION_DEFINITION=EXPECTATION_DEFINITION,
    OUTPUT_SCHEMA=OUTPUT_SCHEMA,
    outcome_types=outcome_types,
    certainty_types=certainty_types,
    temporal_types=temporal_types,
    source_types=source_types
    )

    context_block = f"""
    --------------------------------------------------
    SUBREDDIT CONTEXT

    r/{subreddit}

    STYLE GUIDANCE:
    {SUBREDDIT_STYLE.get(subreddit, "casual Reddit style")}

    SUBREDDIT STYLE GUIDANCE:
  - Use for tone, phrasing, and narrative style only
  - Do NOT let it influence:
    - what counts as an expectation
    - treatment-outcome logic
    - label assignment decisions
    """

    # -----------------------------------------------------------------------------
    # BASE (shared)
    # -----------------------------------------------------------------------------
    base_prompt = core_filled + context_block


    # -----------------------------------------------------------------------------
    # STRATEGY ADD-ON
    # -----------------------------------------------------------------------------
    if strategy == "controlled":
      if cluster_id is None:
          raise ValueError("controlled requires cluster_id")

      cluster_name = CLUSTERS[cluster_id]
      cluster_rules = CLUSTER_BEHAVIOR[cluster_name]

      cluster_spec = CLUSTER_SPEC.get(cluster_name, {})
      soft_priors = cluster_spec.get("soft", {})
      hard_priors = cluster_spec.get("hard", {})

      strategy_block = f"""
      ##################################################
      CONTROLLED MODE ACTIVATED
      ##################################################

      CLUSTER: {cluster_name}

      CLUSTER RULES (semantic behavior constraints):
      {cluster_rules}

      --------------------------------------------------
      ANNOTATION CONSTRAINTS (STRICT, BUT POST-HOC ONLY):

      These rules apply ONLY when assigning labels AFTER writing the post.

      They MUST NOT influence:
      - wording of the post
      - expectation content
      - emotional framing

      Rules:
      {hard_priors}
  

      NOTE:
      These restrictions apply ONLY when assigning labels.
      They MUST NOT influence how the post is written.

      CLUSTER SOFT PRIORS (GUIDANCE ONLY):
      {soft_priors}

      --------------------------------------------------
      GENERATION ORDER (CRITICAL):

      1. Decide cluster-constrained psychological framing
      2. Generate post_text
      3. Extract expectation_text as exact substring from post_text
      4. Assign labels ONLY from the extracted expectation_text span

      IMPORTANT:
      - expectation_text MUST NOT be modified after generation
      - expectation_text MUST be a verbatim substring of post_text

      --------------------------------------------------
      LABEL ASSIGNMENT RULES (CRITICAL):

      - Labels are a downstream annotation step
      - Labels must describe ONLY what is explicitly contained in expectation_text
      - Do NOT use full post context unless present in expectation_text

      IMPORTANT ARCHITECTURE RULE:

      CLUSTER RULES influence how the post is written.
      LABELS describe what is already written.

      --------------------------------------------------
      PRIORITY HIERARCHY (CRITICAL)

      1. CLUSTER RULES (absolute behavioral constraint)
      2. GLOBAL EXPECTATION + LABEL RULES (schema-level constraints)
      3. SOFT PRIORS (guidance only)

      If any conflict occurs → CLUSTER RULES WIN

      --------------------------------------------------
      DATASET-LEVEL NOTE (DO NOT APPLY TO SINGLE SAMPLE)
      {LABEL_BALANCING_HINT}

      --------------------------------------------------

      INSTRUCTION:

      - ANY expectation that violates cluster rules makes the output INVALID
      - Maintain cluster-specific psychological framing
      - Avoid generic Reddit medical narration
      - Ensure expectation_text is always extractable verbatim

      --------------------------------------------------

      LABEL CONTROL BINDING (CRITICAL):

      - Labels MUST be derived ONLY from expectation_text
      - Cluster rules MAY influence how the post is written
      - Cluster rules MUST NOT be used to infer labels directly

      If cluster-generated tone conflicts with label evidence in text → follow TEXT ONLY

      IMPORTANT:
      If cluster rules conflict with label definitions → cluster rules override.
      """



    elif strategy == "fewshot":
        strategy_block = FEWSHOT_ADDON

    else:  # zeroshot
        strategy_block = ZEROSHOT_ADDON

    # -----------------------------------------------------------------------------
    # FINAL PROMPT
    # -----------------------------------------------------------------------------
    final_prompt = base_prompt + strategy_block

    return final_prompt
