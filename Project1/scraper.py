import os, re, time, pandas as pd, requests
from flask import Flask, render_template, request
from PyPDF2 import PdfReader
from bs4 import BeautifulSoup
from playwright.sync_api import sync_playwright
from sentence_transformers import SentenceTransformer, util
from tqdm import tqdm

app = Flask(__name__)
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

model = SentenceTransformer("all-MiniLM-L6-v2")
BASE_URL = "https://www.linkedin.com"
SEARCH_URL = (
    "https://www.linkedin.com/jobs/search/?keywords=Data%20Scientist&location=India&f_TP=1"
)

# ---------- helpers ----------
def clean_text(t):
    t = re.sub(r"\s+", " ", t)
    return re.sub(r"[^\w\s.,;!?-]", "", t).lower().strip()

def pdf_text(path):
    text = ""
    reader = PdfReader(path)
    for p in reader.pages:
        text += p.extract_text() or ""
    return clean_text(text)

def parse_relative_time(txt):
    txt = txt.lower()
    if "today" in txt or "just now" in txt:
        return 0
    m = re.search(r"(\d+)\s+hour", txt)
    if m: return int(m.group(1))
    m = re.search(r"(\d+)\s+day", txt)
    if m: return int(m.group(1)) * 24
    return 9999

def fetch_description(url):
    try:
        r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=10)
        soup = BeautifulSoup(r.text, "html.parser")
        div = soup.find("div", class_=re.compile("show-more-less-html__markup"))
        if not div:
            div = soup.find("div", class_=re.compile("description"))
        return clean_text(div.get_text(" ")) if div else ""
    except Exception:
        return ""

def similarity(a, b):
    if not b: return 0.0
    e1 = model.encode(a, convert_to_tensor=True)
    e2 = model.encode(b, convert_to_tensor=True)
    return float(util.cos_sim(e1, e2).item())

# ---------- scraper ----------
def scrape_jobs():
    results = []
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()
        page.goto(SEARCH_URL, wait_until="domcontentloaded", timeout=60000)
        try: page.click("button:has-text('Accept')", timeout=4000)
        except: pass

        for _ in range(8):
            page.mouse.wheel(0, 3000)
            time.sleep(1.3)
            try: page.click("button:has-text('See more jobs')", timeout=2000)
            except: pass

        cards = page.query_selector_all("ul.jobs-search__results-list li")
        for c in cards:
            try:
                # -- Link first --
                link_el = c.query_selector("a.base-card__full-link")
                link = link_el.get_attribute("href").strip() if link_el else ""
                if link.startswith("/"): link = BASE_URL + link

                # -- Title --
                title_el = c.query_selector("h3.base-search-card__title")
                if not title_el: title_el = c.query_selector(".base-search-card__title")
                title = title_el.inner_text().strip() if title_el else "N/A"
                
                if "*" in title and link_el:
                    aria = link_el.get_attribute("aria-label") or ""
                    if aria and "*" not in aria:
                        title = aria.split(" at ")[0] if " at " in aria else aria

                # -- Company --
                company_el = c.query_selector(".base-search-card__subtitle")
                company = company_el.inner_text().strip() if company_el else "N/A"
                
                if "*" in company:
                    img_el = c.query_selector("img.artdeco-entity-image") or c.query_selector("img.job-search-card__logo-image")
                    if img_el:
                        alt = img_el.get_attribute("alt")
                        if alt and "*" not in alt: company = alt
                    
                    if "*" in company:
                        sub_link = c.query_selector(".base-search-card__subtitle a")
                        if sub_link:
                             sub_text = sub_link.inner_text().strip()
                             if sub_text and "*" not in sub_text: company = sub_text
                time_el = c.query_selector("time,.job-search-card__listdate")
                time_txt = time_el.inner_text().strip() if time_el else ""
                hrs = parse_relative_time(time_txt)
                if hrs <= 24:
                    results.append({
                        "title": title, "company": company,
                        "time_posted": time_txt, "link": link
                    })
            except Exception:
                continue
        browser.close()
    return pd.DataFrame(results).drop_duplicates(subset=["link"])

# ---------- main route ----------
@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        f = request.files["resume"]
        if not f or f.filename == "":
            return render_template("index.html", error="Please upload a PDF résumé.")
        path = os.path.join(UPLOAD_FOLDER, f.filename)
        f.save(path)
        resume_txt = pdf_text(path)

        print("▶ Scraping new jobs...")
        jobs = scrape_jobs()
        print(f"Scraped {len(jobs)} jobs.")

        matched = []
        for _, row in tqdm(jobs.iterrows(), total=len(jobs)):
            jd = fetch_description(row["link"])
            score = similarity(resume_txt, jd)
            matched.append({
                "title": row["title"],
                "company": row["company"],
                "time_posted": row["time_posted"],
                "score": round(score, 3),
                "link": row["link"]
            })
        df = pd.DataFrame(matched).sort_values("score", ascending=False)
        return render_template("index.html", jobs=df.to_dict(orient="records"))

    return render_template("index.html")

if __name__ == "__main__":
    app.run(debug=True, port=5000)
