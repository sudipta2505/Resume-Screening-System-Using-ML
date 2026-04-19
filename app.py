from __future__ import annotations

import html
import io
import re
import zipfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

from flask import Flask, render_template, request
from PyPDF2 import PdfReader


BASE_DIR = Path(__file__).resolve().parent
ALLOWED_EXTENSIONS = {".pdf", ".txt", ".docx"}
STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "has",
    "he",
    "in",
    "is",
    "it",
    "its",
    "of",
    "on",
    "that",
    "the",
    "to",
    "was",
    "were",
    "will",
    "with",
    "you",
    "your",
    "we",
    "our",
    "or",
    "this",
    "their",
    "they",
    "them",
    "into",
    "about",
    "using",
    "use",
    "used",
    "over",
    "under",
    "than",
    "also",
    "such",
    "not",
    "can",
    "may",
    "should",
    "must",
}

DOMAIN_KEYWORDS: Dict[str, List[str]] = {
    "Data Science": [
        "python",
        "machine learning",
        "statistics",
        "data analysis",
        "pandas",
        "numpy",
        "sql",
        "visualization",
        "predictive modeling",
        "deep learning",
    ],
    "Software Engineering": [
        "python",
        "java",
        "javascript",
        "react",
        "node",
        "api",
        "git",
        "testing",
        "html",
        "css",
    ],
    "Data Analytics": [
        "excel",
        "sql",
        "tableau",
        "power bi",
        "dashboard",
        "reporting",
        "analytics",
        "visualization",
        "business intelligence",
        "data cleaning",
    ],
    "Web Development": [
        "html",
        "css",
        "javascript",
        "react",
        "bootstrap",
        "responsive",
        "ui",
        "frontend",
        "backend",
        "flask",
    ],
    "Marketing": [
        "seo",
        "content",
        "social media",
        "campaign",
        "branding",
        "analytics",
        "copywriting",
        "lead generation",
        "email marketing",
        "crm",
    ],
}

ACTION_VERBS = {
    "achieved",
    "built",
    "created",
    "delivered",
    "designed",
    "developed",
    "drove",
    "improved",
    "implemented",
    "increased",
    "launched",
    "led",
    "managed",
    "optimized",
    "reduced",
}


@dataclass
class ResumeAnalysis:
    ats_score: int
    keyword_score: int
    format_score: int
    impact_score: int
    readability_score: int
    matched_keywords: List[str]
    missing_keywords: List[str]
    top_keywords: List[Tuple[str, int]]
    domain_scores: List[Tuple[str, int]]
    checks: List[Tuple[str, bool]]
    recommendation: str
    resume_word_count: int


app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024
app.config["SECRET_KEY"] = "resume-screening-secret-key"


def allowed_file(filename: str) -> bool:
    return Path(filename).suffix.lower() in ALLOWED_EXTENSIONS


def normalize_text(text: str) -> str:
    lowered = text.lower()
    lowered = lowered.replace("\x00", " ")
    lowered = re.sub(r"[^a-z0-9+#.\s]", " ", lowered)
    lowered = re.sub(r"\s+", " ", lowered)
    return lowered.strip()


def extract_pdf_text(file_bytes: bytes) -> str:
    reader = PdfReader(io.BytesIO(file_bytes))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(pages).strip()


def extract_docx_text(file_bytes: bytes) -> str:
    with zipfile.ZipFile(io.BytesIO(file_bytes)) as document:
        xml_content = document.read("word/document.xml").decode("utf-8", errors="ignore")
    xml_content = re.sub(r"</w:p>", "\n", xml_content)
    xml_content = re.sub(r"<[^>]+>", " ", xml_content)
    return html.unescape(re.sub(r"\s+", " ", xml_content)).strip()


def extract_resume_text(filename: str, file_bytes: bytes) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix == ".pdf":
        return extract_pdf_text(file_bytes)
    if suffix == ".txt":
        return file_bytes.decode("utf-8", errors="ignore")
    if suffix == ".docx":
        return extract_docx_text(file_bytes)
    raise ValueError("Unsupported file format.")


def extract_keywords(text: str) -> List[str]:
    normalized = normalize_text(text)
    candidates = re.findall(r"[a-z][a-z0-9+#.]{1,}", normalized)
    return [word for word in candidates if word not in STOPWORDS and len(word) > 2]


def extract_key_phrases(text: str) -> List[str]:
    normalized = normalize_text(text)
    phrases = set()
    for phrase in re.findall(r"\b[a-z][a-z0-9+#. ]{2,40}\b", normalized):
        cleaned = phrase.strip()
        if 2 <= len(cleaned.split()) <= 3 and cleaned not in STOPWORDS:
            if not all(part in STOPWORDS for part in cleaned.split()):
                phrases.add(cleaned)
    return sorted(phrases)


def score_domain_matches(resume_text: str) -> List[Tuple[str, int]]:
    normalized_resume = normalize_text(resume_text)
    scores = []
    for domain, keywords in DOMAIN_KEYWORDS.items():
        matches = sum(1 for keyword in keywords if keyword in normalized_resume)
        percent = round((matches / len(keywords)) * 100) if keywords else 0
        scores.append((domain, percent))
    scores.sort(key=lambda item: item[1], reverse=True)
    return scores


def compute_keyword_match(resume_text: str, job_description: str) -> Tuple[int, List[str], List[str], List[Tuple[str, int]]]:
    normalized_resume = normalize_text(resume_text)
    job_tokens = extract_keywords(job_description)
    phrase_candidates = extract_key_phrases(job_description)

    keyword_pool = list(dict.fromkeys(job_tokens + phrase_candidates))
    frequency = Counter(job_tokens)

    meaningful_keywords: List[str] = []
    for keyword in keyword_pool:
        if len(keyword) < 3:
            continue
        if keyword in STOPWORDS:
            continue
        meaningful_keywords.append(keyword)

    ranked_keywords = sorted(
        ((keyword, frequency.get(keyword, 1)) for keyword in meaningful_keywords),
        key=lambda item: (-item[1], item[0]),
    )

    selected_keywords = [keyword for keyword, _ in ranked_keywords[:25]]
    if not selected_keywords:
        return 0, [], [], []

    matched = [keyword for keyword in selected_keywords if keyword in normalized_resume]
    missing = [keyword for keyword in selected_keywords if keyword not in normalized_resume]
    keyword_score = round((len(matched) / len(selected_keywords)) * 100)
    top_keywords = ranked_keywords[:10]
    return keyword_score, matched, missing, top_keywords


def evaluate_resume_checks(resume_text: str) -> List[Tuple[str, bool]]:
    normalized_resume = normalize_text(resume_text)
    checks = [
        ("Email address present", bool(re.search(r"[\w.+-]+@[\w-]+\.[\w.-]+", resume_text))),
        ("Phone number present", bool(re.search(r"(\+\d{1,3}\s?)?[\d\s\-()]{10,}", resume_text))),
        ("Education section", "education" in normalized_resume or "university" in normalized_resume),
        ("Experience section", "experience" in normalized_resume or "employment" in normalized_resume),
        ("Skills section", "skills" in normalized_resume or "technical skills" in normalized_resume),
        ("LinkedIn or portfolio", "linkedin" in normalized_resume or "github" in normalized_resume or "portfolio" in normalized_resume),
    ]
    return checks


def compute_impact_score(resume_text: str) -> int:
    tokens = set(extract_keywords(resume_text))
    hits = len(tokens.intersection(ACTION_VERBS))
    return min(100, hits * 20)


def compute_readability_score(resume_text: str) -> int:
    words = extract_keywords(resume_text)
    if not words:
        return 0
    unique_ratio = len(set(words)) / len(words)
    score = 60 + int(unique_ratio * 40)
    return max(0, min(100, score))


def build_recommendation(ats_score: int, missing_keywords: List[str], checks: List[Tuple[str, bool]]) -> str:
    missing_checks = [label for label, passed in checks if not passed]
    if ats_score >= 80:
        return "Strong match. The resume is ATS-friendly and aligns well with the job description."
    if ats_score >= 60:
        if missing_keywords:
            return f"Good base, but add more job-specific keywords such as {', '.join(missing_keywords[:5])}."
        return "Good match overall. Tightening the summary and skills sections can improve results."
    if missing_checks:
        return f"Needs improvement. Add missing sections or details like {', '.join(missing_checks[:3])}."
    return "Needs improvement. Tailor the resume more closely to the job description and add measurable achievements."


def analyze_resume(resume_text: str, job_description: str) -> ResumeAnalysis:
    keyword_score, matched_keywords, missing_keywords, top_keywords = compute_keyword_match(resume_text, job_description)
    checks = evaluate_resume_checks(resume_text)
    format_score = round((sum(1 for _, passed in checks if passed) / len(checks)) * 100)
    impact_score = compute_impact_score(resume_text)
    readability_score = compute_readability_score(resume_text)

    ats_score = round(
        (keyword_score * 0.65)
        + (format_score * 0.20)
        + (impact_score * 0.10)
        + (readability_score * 0.05)
    )
    domain_scores = score_domain_matches(resume_text)
    recommendation = build_recommendation(ats_score, missing_keywords, checks)
    resume_word_count = len(extract_keywords(resume_text))

    return ResumeAnalysis(
        ats_score=ats_score,
        keyword_score=keyword_score,
        format_score=format_score,
        impact_score=impact_score,
        readability_score=readability_score,
        matched_keywords=matched_keywords[:15],
        missing_keywords=missing_keywords[:15],
        top_keywords=top_keywords,
        domain_scores=domain_scores[:5],
        checks=checks,
        recommendation=recommendation,
        resume_word_count=resume_word_count,
    )


@app.route("/", methods=["GET", "POST"])
def index():
    error = None
    result = None
    job_description = ""

    if request.method == "POST":
        uploaded_file = request.files.get("resume")
        job_description = request.form.get("job_description", "").strip()

        if not uploaded_file or not uploaded_file.filename:
            error = "Please upload a resume file."
        elif not allowed_file(uploaded_file.filename):
            error = "Unsupported file type. Upload a PDF, TXT, or DOCX resume."
        elif not job_description:
            error = "Please paste the job description to calculate the ATS score."
        else:
            try:
                file_bytes = uploaded_file.read()
                resume_text = extract_resume_text(uploaded_file.filename, file_bytes)
                if not resume_text.strip():
                    error = "The uploaded resume appears empty or could not be read."
                else:
                    result = analyze_resume(resume_text, job_description)
            except Exception as exc:
                error = f"Could not process the uploaded file: {exc}"

    return render_template("index.html", error=error, result=result, job_description=job_description)


if __name__ == "__main__":
    app.run(debug=False)
