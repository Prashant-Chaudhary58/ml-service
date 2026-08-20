"""
main.py — FastAPI ML Microservice for Scholarship Recommendations 
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, ConfigDict
from typing import List, Optional
import joblib
import os
import numpy as np
import logging
import httpx
import json
import re
# duckduckgo_search was renamed to ddgs — try new package first, fall back to old name
try:
    from ddgs import DDGS
except ImportError:
    try:
        from duckduckgo_search import DDGS
    except ImportError:
        DDGS = None

# Optional SHAP import with fallback
try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    print("Warning: SHAP is not installed or failed to import. Using built-in feature importance approximation.")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ─── Load model at startup ──────────────────────────────────────────────────
MODEL_PATH = os.path.join(os.path.dirname(__file__), "model.pkl")
DT_MODEL_PATH = os.path.join(os.path.dirname(__file__), "dt_model.pkl")

model = None
explainer = None
if os.path.exists(MODEL_PATH):
    model = joblib.load(MODEL_PATH)
    logger.info("✅ Random Forest model loaded successfully.")
    if SHAP_AVAILABLE:
        try:
            explainer = shap.TreeExplainer(model)
            logger.info("✅ RF SHAP Explainer initialized.")
        except Exception as e:
            logger.error(f"RF SHAP Explainer initialization failed: {e}")
            explainer = None
else:
    logger.warning("⚠️  model.pkl not found. Run 'python train.py' first.")

dt_model = None
dt_explainer = None
if os.path.exists(DT_MODEL_PATH):
    dt_model = joblib.load(DT_MODEL_PATH)
    logger.info("✅ Decision Tree model loaded successfully.")
    if SHAP_AVAILABLE:
        try:
            dt_explainer = shap.TreeExplainer(dt_model)
            logger.info("✅ DT SHAP Explainer initialized.")
        except Exception as e:
            logger.error(f"DT SHAP Explainer initialization failed: {e}")
            dt_explainer = None
else:
    logger.warning("⚠️  dt_model.pkl not found. Run 'python train.py' first.")

XGB_MODEL_PATH = os.path.join(os.path.dirname(__file__), "xgb_model.pkl")
xgb_model = None
xgb_explainer = None
if os.path.exists(XGB_MODEL_PATH):
    xgb_model = joblib.load(XGB_MODEL_PATH)
    logger.info("✅ XGBoost model loaded successfully.")
    if SHAP_AVAILABLE:
        try:
            xgb_explainer = shap.TreeExplainer(xgb_model)
            logger.info("✅ XGB SHAP Explainer initialized.")
        except Exception as e:
            logger.error(f"XGB SHAP Explainer initialization failed: {e}")
            xgb_explainer = None

app = FastAPI(title="Scholarship Recommendation ML API (Graduate)")

# ─── Go8 Universities ───────────────────────────────────────────────────────
GO8_UNIVERSITIES = {
    "university of melbourne", "australian national university",
    "university of sydney", "university of queensland",
    "university of western australia", "university of adelaide",
    "unsw sydney", "monash university"
}

# ─── Australian Universities Dictionary for AI Search Filtering ─────────────
AUSTRALIAN_UNIVERSITIES = {
    "University of Melbourne": ["melbourne"],
    "Australian National University": ["anu", "australian national university"],
    "University of Sydney": ["sydney university", "university of sydney"],
    "University of Queensland": ["uq", "queensland university", "university of queensland"],
    "University of Western Australia": ["uwa", "western australia university", "university of western australia"],
    "University of Adelaide": ["adelaide university", "university of adelaide"],
    "UNSW Sydney": ["unsw", "university of new south wales"],
    "Monash University": ["monash university"],
    "University of Technology Sydney": ["uts", "university of technology sydney"],
    "RMIT University": ["rmit"],
    "Curtin University": ["curtin"],
    "Deakin University": ["deakin"],
    "Griffith University": ["griffith"],
    "Macquarie University": ["macquarie"],
    "Queensland University of Technology": ["qut", "queensland university of technology"],
    "University of Wollongong": ["wollongong", "uow"],
    "University of Newcastle": ["newcastle university", "university of newcastle"],
    "Western Sydney University": ["western sydney"],
    "University of South Australia": ["unisa", "south australia university", "university of south australia"],
    "Flinders University": ["flinders"],
    "James Cook University": ["jcu", "james cook"],
    "Charles Darwin University": ["cdu", "charles darwin"],
    "Murdoch University": ["murdoch"],
    "University of Canberra": ["canberra university", "university of canberra"],
    "Swinburne University of Technology": ["swinburne"],
    "University of Southern Queensland": ["unisq", "southern queensland"],
    "University of New England": ["une", "new england"],
    "Southern Cross University": ["scu", "southern cross"],
    "University of the Sunshine Coast": ["unisc", "sunshine coast"],
    "Victoria University": ["victoria university"],
    "Federation University": ["federation university"],
    "Charles Sturt University": ["csu", "charles sturt"],
    "University of Notre Dame Australia": ["notre dame australia"],
    "Torrens University": ["torrens"],
    "Bond University": ["bond"],
    "Australian Catholic University": ["acu", "australian catholic university"],
    "University of Tasmania": ["utas", "tasmania university", "university of tasmania"],
    "Australia Awards": ["australia awards", "australian awards", "australia award"],
}

def resolve_australian_university(text: str) -> Optional[str]:
    if not text:
        return None
    text_lower = text.lower()
    for canonical_name, aliases in AUSTRALIAN_UNIVERSITIES.items():
        for alias in aliases:
            if len(alias) <= 4:
                if re.search(r'\b' + re.escape(alias) + r'\b', text_lower):
                    return canonical_name
            else:
                if alias in text_lower:
                    return canonical_name
    # Generic checks for "Australia" to capture unregistered entities containing "university" etc.
    if "australia" in text_lower or "australian" in text_lower:
        if any(w in text_lower for w in ["university", "college", "institute", "academy"]):
            return text.strip()
    return None

# ─── Pydantic Schemas ───────────────────────────────────────────────────────
class StudentProfile(BaseModel):
    gpa: float
    ielts: float
    field: str
    workExperience: int = 0
    publications: int = 0

class ScholarshipInput(BaseModel):
    id: str
    universityName: str
    minGPA: Optional[float] = None
    minIELTS: float
    eligibleFields: List[str]
    valueAmount: Optional[float] = None
    is_go8: Optional[bool] = None

class PredictRequest(BaseModel):
    student: StudentProfile
    scholarships: List[ScholarshipInput]

class ScholarshipResult(BaseModel):
    id: str
    match_score: float
    dt_match_score: Optional[float] = None
    xgb_match_score: Optional[float] = None
    reasons: List[str]
    feature_importances: dict
    dt_feature_importances: Optional[dict] = None
    xgb_feature_importances: Optional[dict] = None

class PredictResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    results: List[ScholarshipResult]
    model_used: str

# ─── Helpers ────────────────────────────────────────────────────────────────
def field_matches(student_field: str, eligible_fields: List[str]) -> bool:
    sf = student_field.lower()
    for f in eligible_fields:
        fl = f.lower()
        if "all" in fl or "most" in fl or sf in fl or fl in sf:
            return True
    return False

def rule_based_score(gpa_diff, ielts_diff, fm, work_exp, pubs, value_amount, is_go8):
    if gpa_diff >= 0: gpa_s = min(25, 20 + gpa_diff * 15)
    else: gpa_s = max(0, 20 + gpa_diff * 20)

    ielts_s = min(15, 10 + ielts_diff * 5)
    field_s = 20.0 if fm else 5.0

    if work_exp >= 4: work_s = 20.0
    elif work_exp >= 2: work_s = 15.0
    elif work_exp == 1: work_s = 5.0
    else: work_s = 0.0

    pub_s = min(10.0, pubs * 5.0)

    va = value_amount or 0
    if va > 100: val_s = min(10, (va / 50000) * 10)
    elif va > 0: val_s = min(10, (va / 100) * 10)
    else: val_s = 10.0

    pres_s = 5.0 if is_go8 else 2.0
    total = gpa_s + ielts_s + field_s + work_s + pub_s + val_s + pres_s
    return min(100.0, round(total, 2)), gpa_s, ielts_s, field_s, work_s, pub_s, val_s

def build_reasons(gpa_diff, ielts_diff, fm, work_exp, pubs, gpa_s, ielts_s, field_s, work_s, pub_s, val_s):
    reasons = []
    reasons.append(f"GPA Match (+{round(gpa_s)}%): Your GPA is {'+' if gpa_diff >= 0 else ''}{round(gpa_diff, 2)} from the requirement.")
    reasons.append(f"English Proficiency (+{round(ielts_s)}%): IELTS equivalent is {'+' if ielts_diff >= 0 else ''}{round(ielts_diff, 1)} from the minimum.")
    if fm: reasons.append(f"Field Compatibility (+{round(field_s)}%): Strong match with eligible fields.")
    if work_exp > 0: reasons.append(f"Work Experience (+{round(work_s)}%): {work_exp} years of relevant experience.")
    if pubs > 0: reasons.append(f"Publications (+{round(pub_s)}%): Research outputs enhance your profile.")
    reasons.append(f"Funding Value (+{round(val_s)}%): Highly supportive financial coverage.")
    return reasons

# ─── Routes ─────────────────────────────────────────────────────────────────
@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}

@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    student = request.student
    results = []

    # Prepare features for all scholarships
    feature_matrix = []
    metadata = []

    for sch in request.scholarships:
        required_gpa = sch.minGPA if sch.minGPA is not None else 3.5
        gpa_diff = student.gpa - required_gpa
        ielts_diff = student.ielts - sch.minIELTS
        fm = field_matches(student.field, sch.eligibleFields)
        va = sch.valueAmount or 0
        is_go8 = sch.is_go8 if sch.is_go8 is not None else (sch.universityName.lower() in GO8_UNIVERSITIES)

        # "gpa_diff", "ielts_diff", "field_match", "work_experience", "publications", "value_amount", "is_go8"
        row = [gpa_diff, ielts_diff, int(fm), student.workExperience, student.publications, va, int(is_go8)]
        feature_matrix.append(row)
        metadata.append((sch.id, gpa_diff, ielts_diff, fm, va, is_go8))

    model_used = "rule_based_fallback"
    if model is not None and len(feature_matrix) > 0:
        X_arr = np.array(feature_matrix)
        preds = model.predict(X_arr)
        
        dt_preds = dt_model.predict(X_arr) if dt_model is not None else None
        xgb_preds = xgb_model.predict(X_arr) if xgb_model is not None else None

        # Calculate SHAP values if available
        shap_vals = None
        if explainer is not None:
            try:
                shap_vals = explainer.shap_values(X_arr, check_additivity=False)
            except Exception as e:
                logger.error(f"SHAP calculation exception: {e}")
                shap_vals = None

        model_used = "random_forest_shap" if shap_vals is not None else "random_forest"

        for i, (sch_id, gpa_diff, ielts_diff, fm, va, is_go8) in enumerate(metadata):
            match_score = round(np.clip(float(preds[i]), 0, 100), 2)
            dt_score = round(np.clip(float(dt_preds[i]), 0, 100), 2) if dt_preds is not None else match_score
            xgb_score = round(np.clip(float(xgb_preds[i]), 0, 100), 2) if xgb_preds is not None else match_score

            _, gpa_s, ielts_s, field_s, work_s, pub_s, val_s = rule_based_score(
                gpa_diff, ielts_diff, fm, student.workExperience, student.publications, va, is_go8
            )

            if shap_vals is not None and len(shap_vals) > i:
                sv = shap_vals[i]
                feature_importances = {
                    "gpa": float(sv[0]),
                    "ielts": float(sv[1]),
                    "field": float(sv[2]),
                    "work_exp": float(sv[3]),
                    "publications": float(sv[4]),
                    "funding": float(sv[5]),
                }
            else:
                feature_importances = {
                    "gpa": round(gpa_s, 2),
                    "ielts": round(ielts_s, 2),
                    "field": round(field_s, 2),
                    "work_exp": round(work_s, 2),
                    "publications": round(pub_s, 2),
                    "funding": round(val_s, 2)
                }

            reasons = build_reasons(gpa_diff, ielts_diff, fm, student.workExperience, student.publications, gpa_s, ielts_s, field_s, work_s, pub_s, val_s)
            
            results.append(ScholarshipResult(
                id=sch_id,
                match_score=match_score,
                dt_match_score=dt_score,
                xgb_match_score=xgb_score,
                reasons=reasons,
                feature_importances=feature_importances,
                dt_feature_importances=feature_importances,
                xgb_feature_importances=feature_importances
            ))

    else:
        # Fallback entirely to rule-based
        for i, (sch_id, gpa_diff, ielts_diff, fm, va, is_go8) in enumerate(metadata):
            match_score, gpa_s, ielts_s, field_s, work_s, pub_s, val_s = rule_based_score(
                gpa_diff, ielts_diff, fm, student.workExperience, student.publications, va, is_go8
            )
            reasons = build_reasons(gpa_diff, ielts_diff, fm, student.workExperience, student.publications, gpa_s, ielts_s, field_s, work_s, pub_s, val_s)
            feat_imp = {"gpa": gpa_s, "ielts": ielts_s, "field": field_s, "work_exp": work_s, "publications": pub_s, "funding": val_s}
            results.append(ScholarshipResult(
                id=sch_id, match_score=match_score, dt_match_score=match_score, xgb_match_score=match_score, reasons=reasons,
                feature_importances=feat_imp, dt_feature_importances=feat_imp, xgb_feature_importances=feat_imp
            ))

    results.sort(key=lambda x: x.match_score, reverse=True)
    return PredictResponse(results=results, model_used=model_used if request.scholarships else "none")

# ─── Web Search & AI Extraction Route ────────────────────────────────────────
class SearchRequest(BaseModel):
    query: str
    gemini_api_key: Optional[str] = None

def search_ddg(query: str, max_results: int = 8):
    if DDGS is None:
        logger.error("DuckDuckGo search library not available. Install with: pip install ddgs")
        return []
    try:
        with DDGS() as ddgs_instance:
            results = [r for r in ddgs_instance.text(query, max_results=max_results)]
            logger.info(f"DuckDuckGo returned {len(results)} results for query: {query}")
            return results
    except Exception as e:
        logger.error(f"DuckDuckGo search error: {e}")
        return []

def search_google_grounded(query: str, api_key: str):
    """
    Step 1 of the pipeline: ask Gemini to search live Google (via the built-in
    google_search grounding tool) for real, current scholarship information,
    restricted to Australian institutions only.

    Returns (grounded_text, source_list, success_bool).
    Note: this call intentionally does NOT use responseSchema/JSON mode, because
    the Gemini API does not currently allow combining Google Search grounding
    with structured JSON output in the same call.
    """
    prompt = f"""
Search Google for real, current graduate scholarship information related to: "{query}".

STRICT RULES:
- ONLY report scholarships offered by universities or institutions physically located in Australia.
- Do NOT include or mention scholarships from the UK, US, Canada, New Zealand, Europe, or any other country. If you find one, ignore it and keep searching.
- Prefer official sources: university .edu.au domains, official scholarship/admissions pages, and Australian government education pages, over blog aggregators.
- For each Australian scholarship you find, report in plain text: the university name, the scholarship name, the exact source URL, eligibility details (minimum GPA and/or IELTS if mentioned), the value/amount and type (full tuition, partial, stipend, fixed amount), duration, how to apply, target countries/nationalities if mentioned, and any application deadline or timeline notice.
- List each scholarship as a separate, clearly labeled entry.
"""

    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={api_key}"
    headers = {"Content-Type": "application/json"}
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "tools": [{"google_search": {}}],
    }

    try:
        with httpx.Client(timeout=40.0) as client:
            response = client.post(url, json=payload, headers=headers)
            if response.status_code != 200:
                logger.error(f"Gemini grounded search returned error: {response.status_code} - {response.text}")
                return "", [], False

            data = response.json()
            candidate = data["candidates"][0]
            parts = candidate.get("content", {}).get("parts", [])
            grounded_text = "\n".join(p.get("text", "") for p in parts if p.get("text"))

            sources = []
            grounding_metadata = candidate.get("groundingMetadata", {})
            for chunk in grounding_metadata.get("groundingChunks", []):
                web = chunk.get("web", {})
                if web.get("uri"):
                    sources.append({"title": web.get("title", ""), "uri": web["uri"]})

            if not grounded_text.strip():
                logger.warning("Gemini grounded search returned no text content.")
                return "", sources, False

            return grounded_text, sources, True
    except Exception as e:
        logger.error(f"Gemini grounded search exception: {e}")
        return "", [], False


def parse_with_gemini(snippets_text: str, api_key: str, sources: Optional[List[dict]] = None):
    sources_block = ""
    if sources:
        sources_lines = "\n".join(f"- {s.get('title', '')}: {s.get('uri', '')}" for s in sources if s.get("uri"))
        sources_block = f"""
Real source URLs found during search (use the matching one as officialUrl for each scholarship; do not invent URLs that aren't in this list):
{sources_lines}
"""

    prompt = f"""
Analyze the following text about scholarships and extract structured scholarship details.
Extract a list of scholarships matching the JSON schema below.

STRICT COUNTRY RULE (most important):
- ONLY include scholarships offered by a university or institution physically located in Australia.
- If a scholarship's institution is in the UK, US, Canada, New Zealand, Europe, Asia, or anywhere else that is not Australia, DO NOT include it in the output at all — do not guess it into an Australian entry, just omit it entirely.
- If you are not confident an institution is Australian, omit it rather than guessing.
{sources_block}
If a detail is not found for a scholarship you ARE including, guess a logical fallback value based on typical Australian scholarships (e.g. minIELTS=6.5, minGPA=3.0, targetCountries=["Nepal", "All International"]).
Only extract scholarships that seem real and relevant.

Text to analyze:
{snippets_text}
"""

    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={api_key}"
    headers = {"Content-Type": "application/json"}
    
    schema = {
        "type": "OBJECT",
        "properties": {
            "scholarships": {
                "type": "ARRAY",
                "items": {
                    "type": "OBJECT",
                    "properties": {
                        "universityName": {"type": "STRING"},
                        "scholarshipName": {"type": "STRING"},
                        "minGPA": {"type": "NUMBER", "description": "Minimum GPA required, e.g. 3.0 or 3.2"},
                        "minIELTS": {"type": "NUMBER", "description": "Minimum IELTS required, e.g. 6.5 or 7.0"},
                        "eligibleFields": {
                            "type": "ARRAY",
                            "items": {"type": "STRING"}
                        },
                        "valueType": {"type": "STRING", "enum": ["Full Tuition", "Partial Tuition", "Fixed Amount", "Stipend"]},
                        "valueAmount": {"type": "NUMBER", "description": "Numeric value amount, e.g. 20 for 20%, or 15000 for 15000 AUD. Null if Full Tuition or Stipend."},
                        "duration": {"type": "STRING", "description": "e.g. '2 years' or 'Duration of course'"},
                        "applicationMethod": {"type": "STRING", "description": "e.g. 'Automatic with admission' or 'Separate application'"},
                        "officialUrl": {"type": "STRING", "description": "Official URL link if available, or the source website url"},
                        "targetCountries": {
                            "type": "ARRAY",
                            "items": {"type": "STRING"}
                        },
                        "timelineNotice": {"type": "STRING", "description": "e.g. '2026 closed, apply for 2027'"},
                        "cohortStats": {"type": "STRING", "description": "Cohort or historical statistics about students from Nepal if mentioned"}
                    },
                    "required": ["universityName", "scholarshipName", "minIELTS", "eligibleFields", "valueType", "duration", "applicationMethod", "officialUrl", "targetCountries"]
                }
            }
        }
    }
    
    payload = {
        "contents": [{
            "parts": [{
                "text": prompt
            }]
        }],
        "generationConfig": {
            "responseMimeType": "application/json",
            "responseSchema": schema
        }
    }
    
    try:
        with httpx.Client(timeout=30.0) as client:
            response = client.post(url, json=payload, headers=headers)
            if response.status_code == 200:
                data = response.json()
                text_content = data['candidates'][0]['content']['parts'][0]['text']
                parsed = json.loads(text_content)
                return parsed.get("scholarships", []), True
            else:
                logger.error(f"Gemini API returned error: {response.status_code} - {response.text}")
                return [], False
    except Exception as e:
        logger.error(f"Gemini parsing exception: {e}")
        return [], False

def filter_australian_only(scholarships: list) -> list:
    """
    Safety-net filter applied AFTER any parsing path (Gemini or heuristic).
    Even though prompts instruct Gemini to exclude non-Australian results,
    this guarantees the rule is enforced in code, not just in the prompt.
    """
    filtered = []
    for s in scholarships:
        canonical = resolve_australian_university(s.get("universityName", ""))
        if canonical:
            s["universityName"] = canonical
            filtered.append(s)
        else:
            logger.info(f"Filtered out non-Australian result: {s.get('universityName')} / {s.get('scholarshipName')}")
    return filtered


def parse_with_heuristics(results):
    scholarships = []
    for r in results:
        title = r.get("title", "").strip()
        body = r.get("body", "").strip()
        url = r.get("href", "")

        if not title or len(title) < 5:
            continue

        # --- University detection ---
        # Priority: check title first against university name patterns
        univ = None
        name = title

        # Map of keyword → canonical university name (title-level check first)
        title_univ_map = {
            "australia awards": "Australia Awards",
            "university of melbourne": "University of Melbourne",
            "australian national university": "Australian National University",
            " anu ": "Australian National University",
            "university of sydney": "University of Sydney",
            "university of queensland": "University of Queensland",
            "monash university": "Monash University",
            "university of adelaide": "University of Adelaide",
            "unsw sydney": "UNSW Sydney",
            "university of western australia": "University of Western Australia",
            "flinders university": "Flinders University",
            "deakin university": "Deakin University",
            "rmit university": "RMIT University",
            "griffith university": "Griffith University",
            "charles darwin university": "Charles Darwin University",
            "macquarie university": "Macquarie University",
            "curtin university": "Curtin University",
            "university of technology sydney": "University of Technology Sydney",
            "james cook university": "James Cook University",
            "la trobe university": "La Trobe University",
            "edith cowan": "Edith Cowan University",
            "cquniversity": "CQUniversity",
            "university of tasmania": "University of Tasmania",
        }
        title_lower = title.lower()
        body_lower = body.lower()
        for keyword, canonical in title_univ_map.items():
            if keyword in title_lower or keyword in body_lower:
                univ = canonical
                break

        # If still no university detected, skip this result — don't invent a university
        if not univ:
            logger.info(f"Heuristic: skipping result with unrecognized university: {title[:60]}")
            continue

        # --- Scholarship name extraction from title ---
        # Try to extract a clean scholarship name from the page title
        # Common patterns: "Scholarship Name - University" / "University | Scholarship"
        sch_name = title
        for sep in [" - ", " | ", " – "]:
            if sep in title:
                parts = [p.strip() for p in title.split(sep)]
                # The shortest part containing "scholarship", "award", "grant", or "fellowship"
                scholarship_kws = ["scholarship", "award", "grant", "fellowship", "bursary", "prize"]
                for p in parts:
                    if any(kw in p.lower() for kw in scholarship_kws):
                        sch_name = p
                        break
                else:
                    # Fallback: use the first part if it's a reasonable length
                    if len(parts[0]) < 80:
                        sch_name = parts[0]
                break

        # If we couldn't find a keyword-based name, use the full title if it's not too long
        if sch_name == title and len(title) > 100:
            sch_name = title[:80] + "..."

        # Skip if it looks like a body text sentence (too many spaces for a proper title)
        if len(sch_name.split()) > 12:
            sch_name = " ".join(sch_name.split()[:10]) + "..."

        # --- IELTS / GPA extraction ---
        ielts_match = re.search(r'ielts\s*(?:of|score)?\s*(?:at\s*least|minimum|min)?\s*(\d\.\d|\d)', body, re.IGNORECASE)
        min_ielts = float(ielts_match.group(1)) if ielts_match else 6.5
        if min_ielts < 5.0 or min_ielts > 9.0:
            min_ielts = 6.5

        gpa_match = re.search(r'gpa\s*(?:of|score)?\s*(?:at\s*least|minimum|min)?\s*(\d\.\d|\d)', body, re.IGNORECASE)
        min_gpa = float(gpa_match.group(1)) if gpa_match else None
        if min_gpa and (min_gpa < 1.0 or min_gpa > 4.0):
            min_gpa = None

        # --- Value type / amount ---
        val_type = "Partial Tuition"
        val_amt = None
        if any(kw in body_lower for kw in ["full tuition", "fully funded", "100% tuition", "covers all"]):
            val_type = "Full Tuition"
        elif any(kw in body_lower for kw in ["stipend", "living allowance", "living expenses"]):
            val_type = "Stipend"
        else:
            pct_match = re.search(r'(\d+)%\s*tuition', body, re.IGNORECASE)
            aud_match = re.search(r'(?:aud|\$)\s*(\d{1,3},?\d{3})', body, re.IGNORECASE)
            if pct_match:
                val_amt = float(pct_match.group(1))
            elif aud_match:
                val_amt = float(aud_match.group(1).replace(",", ""))
                val_type = "Fixed Amount"

        # --- Fields ---
        fields = ["Computer Science", "Engineering", "Business", "Science", "Information Technology",
                  "AI", "Data Science", "Medicine", "Nursing", "Agriculture", "Law", "Education"]
        matched_fields = [f for f in fields if f.lower() in body_lower or f.lower() in title_lower]
        if not matched_fields:
            matched_fields = ["All Fields"]

        # --- Target countries ---
        countries = ["Nepal", "India", "Bangladesh", "Sri Lanka", "Pakistan"]
        matched_countries = [c for c in countries if c.lower() in body_lower]
        if not matched_countries:
            matched_countries = ["All International"]

        scholarships.append({
            "universityName": univ,
            "scholarshipName": sch_name,
            "minGPA": min_gpa,
            "minIELTS": min_ielts,
            "eligibleFields": matched_fields,
            "valueType": val_type,
            "valueAmount": val_amt,
            "duration": "2 years" if any(kw in body_lower for kw in ["master", "graduate"]) else "3 years",
            "applicationMethod": "Separate application" if "apply" in body_lower else "Automatic with admission",
            "officialUrl": url,
            "targetCountries": matched_countries,
            "timelineNotice": "Search details extracted from web — verify on the official website.",
            "cohortStats": "Extracted via smart heuristic parsing."
        })
    return scholarships, False

@app.post("/web-search")
def web_search(request: SearchRequest):
    if not request.query:
        raise HTTPException(status_code=400, detail="Query string is required")

    logger.info(f"Received search request for query: {request.query}")

    scholarships = []
    is_ai_parsed = False
    search_mode = "none"

    # ── Path 1: Gemini + live Google Search grounding  ──────────
    if request.gemini_api_key:
        logger.info("Attempting Gemini + Google Search grounding...")
        grounded_text, sources, grounded_ok = search_google_grounded(request.query, request.gemini_api_key)

        if grounded_ok and grounded_text:
            scholarships, is_ai_parsed = parse_with_gemini(grounded_text, request.gemini_api_key, sources)
            if scholarships:
                search_mode = "gemini_google_grounded"

    # ── Path 2: DuckDuckGo + Gemini/heuristic parsing (fallback) ────────────
    if not scholarships:
        logger.info("Falling back to DuckDuckGo search...")
        # Always bias the raw query toward Australia, regardless of what the user typed
        ddg_query = request.query if "australia" in request.query.lower() else f"{request.query} Australia"
        results = search_ddg(ddg_query)

        if not results:
            return {"scholarships": [], "is_ai_parsed": False, "message": "No search results found", "search_mode": "none"}

        snippets = []
        for idx, r in enumerate(results):
            snippets.append(f"Result #{idx+1}:\nTitle: {r.get('title')}\nURL: {r.get('href')}\nSnippet: {r.get('body')}\n")
        snippets_text = "\n".join(snippets)

        if request.gemini_api_key:
            scholarships, is_ai_parsed = parse_with_gemini(snippets_text, request.gemini_api_key)
            if scholarships:
                search_mode = "gemini_ddg"

        if not is_ai_parsed or not scholarships:
            logger.info("Falling back to local heuristic parsing...")
            scholarships, is_ai_parsed = parse_with_heuristics(results)
            search_mode = "heuristic_ddg"

    # ── Final safety net: enforce Australia-only regardless of which path ran ──
    pre_filter_count = len(scholarships)
    scholarships = filter_australian_only(scholarships)
    if pre_filter_count and not scholarships:
        logger.info(f"All {pre_filter_count} result(s) were filtered out as non-Australian.")

    return {
        "scholarships": scholarships,
        "is_ai_parsed": is_ai_parsed,
        "search_mode": search_mode,
        "message": "AI parsing completed" if is_ai_parsed else "Heuristic parsing completed"
    }