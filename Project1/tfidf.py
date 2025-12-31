import os, re, time, pandas as pd, requests
from flask import Flask, render_template, request
from PyPDF2 import PdfReader
from bs4 import BeautifulSoup
from playwright.sync_api import sync_playwright
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ===============================================================
#  FLASK APP SETUP
# ===============================================================
app = Flask(__name__)
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

BASE_URL = "https://www.linkedin.com"
SEARCH_URL = (
    "https://www.linkedin.com/jobs/search/?keywords=Data%20Scientist&location=India&f_TP=1"
)

# ===============================================================
#  HELPER FUNCTIONS
# ===============================================================

def clean_text(text):
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^\w\s.,;!?-]", "", text)
    return text.lower().strip()

def extract_text_from_pdf(path):
    reader = PdfReader(path)
    text = ""
    for p in reader.pages:
        text += p.extract_text() or ""
    return clean_text(text)

def parse_relative_time(txt):
    txt = txt.lower()
    if "today" in txt or "just now" in txt:
        return 0
    m = re.search(r"(\d+)\s+hour", txt)
    if m:
        return int(m.group(1))
    m = re.search(r"(\d+)\s+day", txt)
    if m:
        return int(m.group(1)) * 24
    return 9999

def fetch_job_description(url):
    try:
        headers = {"User-Agent": "Mozilla/5.0"}
        r = requests.get(url, headers=headers, timeout=10)
        if r.status_code != 200:
            return ""
        soup = BeautifulSoup(r.text, "html.parser")
        div = soup.find("div", class_=re.compile("show-more-less-html__markup"))
        if not div:
            div = soup.find("div", class_=re.compile("description"))
        return clean_text(div.get_text(" ")) if div else ""
    except Exception:
        return ""

# ---------- TF-IDF SIMILARITY ----------
def compute_similarity(resume_text, jd_text, top_n=5):
    """Return similarity score and top overlapping keywords."""
    vect = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    try:
        X = vect.fit_transform([resume_text, jd_text])
        score = float(cosine_similarity(X[0:1], X[1:2])[0, 0])

        # find top overlapping tokens
        features = vect.get_feature_names_out()
        r_vec, j_vec = X.toarray()
        overlap = (r_vec > 0) & (j_vec > 0)
        shared_terms = [features[i] for i, flag in enumerate(overlap) if flag]
        shared_terms = sorted(
            shared_terms,
            key=lambda t: (r_vec[vect.vocabulary_[t]] + j_vec[vect.vocabulary_[t]]),
            reverse=True,
        )
        top_terms = ", ".join(shared_terms[:top_n]) if shared_terms else "-"
        return score, top_terms
    except Exception:
        return 0.0, "-"

# ===============================================================
#  LINKEDIN SCRAPER
# ===============================================================
def scrape_jobs():
    print("▶ Starting LinkedIn scraping...")
    results = []
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()
        page.goto(SEARCH_URL, wait_until="domcontentloaded", timeout=60000)
        try:
            page.click("button:has-text('Accept')", timeout=4000)
        except Exception:
            pass

        for _ in range(8):  # scroll to load more
            page.mouse.wheel(0, 3000)
            time.sleep(1.2)
            try:
                page.click("button:has-text('See more jobs')", timeout=2000)
            except Exception:
                pass

        cards = page.query_selector_all("ul.jobs-search__results-list li")
        for c in cards:
            try:
                title_el = c.query_selector("h3,.base-search-card__title")
                title = title_el.inner_text().strip() if title_el else "N/A"

                company_el = c.query_selector(".base-search-card__subtitle")
                company = company_el.inner_text().strip() if company_el else "N/A"

                link_el = c.query_selector("a.base-card__full-link")
                link = link_el.get_attribute("href").strip() if link_el else ""
                if link.startswith("/"):
                    link = BASE_URL + link

                time_el = c.query_selector("time,.job-search-card__listdate")
                time_txt = time_el.inner_text().strip() if time_el else ""
                hrs = parse_relative_time(time_txt)
                if hrs <= 24:
                    results.append({
                        "title": title,
                        "company": company,
                        "time_posted": time_txt,
                        "link": link,
                    })
            except Exception:
                continue

        browser.close()

    df = pd.DataFrame(results).drop_duplicates(subset=["link"])
    print(f"✅ Scraped {len(df)} jobs.")
    return df

# ===============================================================
#  FLASK ROUTES
# ===============================================================
@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        f = request.files.get("resume")
        if not f or f.filename == "":
            return render_template("index.html", error="Please upload a PDF resume.")

        path = os.path.join(UPLOAD_FOLDER, f.filename)
        f.save(path)
        resume_text = extract_text_from_pdf(path)

        # ---- Step 2: scrape new jobs ----
        jobs = scrape_jobs()
        if jobs.empty:
            return render_template("index.html", error="No jobs found or LinkedIn blocked requests.")

        # ---- Step 3: fetch JD + compute similarity ----
        matched = []
        for _, row in jobs.iterrows():
            jd = fetch_job_description(row["link"])
            score, keywords = compute_similarity(resume_text, jd)
            matched.append({
                "title": row["title"],
                "company": row["company"],
                "time_posted": row["time_posted"],
                "score": round(score, 3),
                "keywords": keywords,
                "link": row["link"]
            })

        df = pd.DataFrame(matched).sort_values("score", ascending=False)
        return render_template("index.html", jobs=df.to_dict(orient="records"))

    return render_template("index.html")


# ===============================================================
#  MAIN
# ===============================================================
if __name__ == "__main__":
    app.run(debug=True, port=5000)
