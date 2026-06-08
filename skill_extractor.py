"""
skill_extractor.py — Skill Detection, Gap Analysis, Recommendations
"""
from __future__ import annotations
import re
from utils import clean_text

SKILL_TAXONOMY: dict[str, list[str]] = {
    "Programming Languages": [
        "python", "java", "javascript", "typescript", "c++", "c#", "c",
        "golang", "go", "rust", "swift", "kotlin", "ruby", "php", "scala",
        "r", "matlab", "perl", "shell", "bash", "powershell", "dart", "lua",
    ],
    "Web & Frontend": [
        "html", "css", "react", "angular", "vue", "nextjs", "nuxtjs",
        "svelte", "tailwind", "bootstrap", "sass", "webpack", "vite",
        "redux", "graphql", "rest api", "jquery", "typescript",
    ],
    "Backend & APIs": [
        "node", "nodejs", "express", "django", "flask", "fastapi", "spring",
        "laravel", "rails", "asp.net", "soap", "grpc", "microservices",
        "serverless", "rest", "api",
    ],
    "Data & Analytics": [
        "pandas", "numpy", "matplotlib", "seaborn", "plotly", "tableau",
        "power bi", "excel", "data analysis", "data visualization",
        "statistics", "hypothesis testing", "etl", "spark", "hadoop",
    ],
    "Machine Learning & AI": [
        "machine learning", "deep learning", "natural language processing",
        "nlp", "computer vision", "reinforcement learning", "scikit-learn",
        "tensorflow", "keras", "pytorch", "xgboost", "lightgbm", "catboost",
        "bert", "transformers", "hugging face", "llm", "generative ai",
        "feature engineering", "model deployment", "mlops", "opencv",
    ],
    "Databases": [
        "sql", "mysql", "postgresql", "sqlite", "oracle", "mongodb",
        "cassandra", "redis", "elasticsearch", "dynamodb", "firebase",
        "neo4j", "nosql", "pinecone", "supabase",
    ],
    "Cloud & DevOps": [
        "aws", "azure", "gcp", "google cloud", "docker", "kubernetes",
        "terraform", "ansible", "jenkins", "github actions", "ci/cd",
        "linux", "nginx", "apache", "cloudformation", "helm", "devops",
    ],
    "Version Control & Tools": [
        "git", "github", "gitlab", "bitbucket", "jira", "confluence",
        "agile", "scrum", "kanban", "postman", "swagger", "figma",
    ],
    "Soft Skills": [
        "communication", "teamwork", "leadership", "problem solving",
        "critical thinking", "time management", "adaptability", "creativity",
        "collaboration", "presentation", "mentoring", "project management",
    ],
    "Security": [
        "cybersecurity", "penetration testing", "owasp", "oauth",
        "jwt", "encryption", "ssl", "tls", "siem",
    ],
    "Mobile Development": [
        "android", "ios", "react native", "flutter", "xamarin", "ionic",
    ],
}

ALL_SKILLS: list[str] = [s for lst in SKILL_TAXONOMY.values() for s in lst]


def extract_skills(text: str) -> list[str]:
    if not text:
        return []
    text_lower = clean_text(text)
    found: set[str] = set()
    for skill in ALL_SKILLS:
        pattern = r"(?<![a-z0-9+#])" + re.escape(skill) + r"(?![a-z0-9+#])"
        if re.search(pattern, text_lower):
            found.add(skill)
    return sorted(found)


def analyse_skills(resume_skills: list[str], jd_skills: list[str]) -> dict[str, list[str]]:
    rs, js = set(resume_skills), set(jd_skills)
    return {
        "matching": sorted(rs & js),
        "missing":  sorted(js - rs),
        "extra":    sorted(rs - js),
    }


_RESOURCES: dict[str, str] = {
    "python":            "https://docs.python.org/3/tutorial/",
    "machine learning":  "https://www.coursera.org/learn/machine-learning",
    "deep learning":     "https://www.deeplearning.ai/",
    "sql":               "https://sqlzoo.net/",
    "docker":            "https://docs.docker.com/get-started/",
    "kubernetes":        "https://kubernetes.io/docs/tutorials/",
    "react":             "https://react.dev/learn",
    "aws":               "https://aws.amazon.com/training/",
    "git":               "https://learngitbranching.js.org/",
    "typescript":        "https://www.typescriptlang.org/docs/",
    "javascript":        "https://javascript.info/",
    "java":              "https://dev.java/learn/",
    "tensorflow":        "https://www.tensorflow.org/tutorials",
    "pytorch":           "https://pytorch.org/tutorials/",
    "mongodb":           "https://learn.mongodb.com/",
    "postgresql":        "https://www.postgresqltutorial.com/",
}


def generate_recommendations(missing_skills: list[str], match_score: float) -> list[str]:
    recs: list[str] = []
    pct = match_score * 100

    if pct < 40:
        recs += [
            "📝 Rewrite your resume to mirror the exact keywords and phrases from the job description.",
            "📄 Add a strong Professional Summary (3–4 lines) targeting this specific role.",
            "📊 Quantify your achievements — add numbers, percentages, and impact metrics.",
        ]
    elif pct < 60:
        recs += [
            "🔍 Highlight quantifiable achievements (e.g. 'reduced load time by 40%').",
            "📌 Reorganise your resume — put the most relevant experience at the top.",
            "🏷️ Add a dedicated Skills section listing every technology mentioned in the JD.",
        ]
    elif pct < 80:
        recs += [
            "✨ You're close! Add more JD-specific keywords to your Skills and Summary sections.",
            "💡 Use strong action verbs that mirror the JD (e.g. 'architected', 'deployed', 'optimised').",
        ]
    else:
        recs.append("🌟 Excellent profile — make sure your resume formatting is clean and ATS-friendly.")

    for skill in missing_skills[:6]:
        resource = _RESOURCES.get(skill)
        if resource:
            recs.append(f"📚 Learn <b>{skill.title()}</b>: <a href='{resource}' target='_blank'>{resource}</a>")
        else:
            recs.append(f"🛠️ Build a project or take a short course to develop <b>{skill.title()}</b> skills.")

    ms = set(missing_skills)
    if ms & {"aws", "azure", "gcp", "docker", "kubernetes", "devops"}:
        recs.append("☁️ Cloud/DevOps skills are very in-demand — consider an AWS or GCP Associate certification.")
    if ms & {"machine learning", "deep learning", "nlp", "pytorch", "tensorflow"}:
        recs.append("🤖 Boost your AI/ML profile: try <a href='https://www.fast.ai/' target='_blank'>fast.ai</a> or <a href='https://huggingface.co/learn' target='_blank'>HuggingFace courses</a>.")
    if ms & {"sql", "mongodb", "postgresql", "mysql"}:
        recs.append("🗄️ Practice databases on <a href='https://sqlzoo.net/' target='_blank'>SQLZoo</a> or MongoDB University.")

    if not recs:
        recs.append("🌟 Great profile! Keep your resume updated with latest technologies and certifications.")

    return recs


def get_skill_category(skill: str) -> str:
    for cat, skills in SKILL_TAXONOMY.items():
        if skill in skills:
            return cat
    return "Other"
