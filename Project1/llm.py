import os, re, time, pandas as pd, requests, json, sys
from flask import Flask, render_template, request, Response, stream_with_context
from PyPDF2 import PdfReader
from bs4 import BeautifulSoup
from playwright.sync_api import sync_playwright
import google.generativeai as genai
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# ===============================================================
#  FLASK APP SETUP
# ===============================================================
app = Flask(__name__)
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Configure Gemini
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    print("⚠️  CRITICAL ERROR: GEMINI_API_KEY not found in .env file")
else:
    print(f"✅ Found API Key: {GEMINI_API_KEY[:5]}...{GEMINI_API_KEY[-5:]}")
    genai.configure(api_key=GEMINI_API_KEY)
    
    # Gemini Configured

sys.stdout.flush()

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

# ===============================================================
#  LLM ANALYSIS (GEMINI)
# ===============================================================
def get_job_search_keywords(resume_text):
    """
    Analyzes the resume to find 4-5 relevant job search keywords.
    Returns: A list of keywords like ["Data Scientist", "Machine Learning", "Python", "Analytics", "AI"]
    """
    prompt = f"""
    Analyze this resume and suggest 4-5 relevant job titles or keywords to search for on LinkedIn.
    Return ONLY the keywords separated by commas. Do not add quotes, bullet points, or extra words.
    
    RESUME START:
    {resume_text[:3000]}
    RESUME END
    
    Example format: Data Scientist, Machine Learning Engineer, Python Developer, Analytics, AI
    """
    try:
        model = genai.GenerativeModel('gemini-2.5-flash-lite')
        response = model.generate_content(prompt)
        keywords_str = response.text.strip()
        keywords = [k.strip() for k in keywords_str.split(",") if k.strip()]
        print(f"   -> Suggested Keywords: {keywords}")
        return keywords if keywords else ["Software Engineer", "Developer", "Data Analyst"]
    except Exception as e:
        print(f"   -> ❌ Error getting keywords: {e}")
        import traceback
        traceback.print_exc()
        return ["Software Engineer", "Developer", "Data Analyst"]  # Fallback

def analyze_with_gemini(resume_text, jd_text):
    """
    Uses Google Gemini to analyze the fit between a resume and a job description.
    Returns: score (0-100), summary, missing_skills
    """
    if not jd_text or len(jd_text) < 50:
        return 0, "Job description unavailable", "-"

    print("\n   [AI] Analyzing Match...")
    prompt = f"""
    Act as a strict technical recruiter. Compare the following Resume and Job Description.
    
    RESUME:
    {resume_text[:4000]}

    JOB DESCRIPTION:
    {jd_text[:4000]}

    Output a JSON object with exactly these keys:
    - "score": A number between 0 and 100 representing the match percentage.
    - "synopsis": A short 1-2 sentence summary of what the job is about.
    - "why_match": A list of 3-4 bullet points explaining why this is a good match.
    - "missing_skills": A comma-separated list of critical skills missing from the resume (if any).

    JSON Output:
    """

    try:
        model = genai.GenerativeModel('gemini-2.5-flash-lite')
        response = model.generate_content(prompt)
        
        # Clean up response to ensure it's valid JSON
        text = response.text.strip()
        if text.startswith("```json"):
            text = text[7:-3]
        if text.endswith("```"):
            text = text[:-3]
        
        data = json.loads(text)
        score = data.get("score", 0)
        synopsis = data.get("synopsis", "No synopsis available")
        why_match = data.get("why_match", [])
        missing = data.get("missing_skills", "-")

        print(f"   -> Score: {score}/100")
        return score, synopsis, why_match, missing

    except Exception as e:
        print(f"   -> LLM Error: {e}")
        return 0, "Error analyzing", [], "-"

def tailor_resume_with_gemini(resume_text, jd_text):
    print("\n   [AI] Tailoring Resume...")
    prompt = f"""
    Act as a professional resume editor. 
    your goal is to take the existing resume and the target job description, and output a NEW version of the resume.
    
    RULES:
    1. KEEP the candidate's existing experience, companies, dates, and structure exactly as is. DO NOT hallunicate experience.
    2. ONLY modify the "Skills", "Summary", or "Profile" sections to include relevant keywords from the JD that are missing.
    3. Make it flow naturally.
    4. Output the FULL tailored resume in clean Markdown format.

    RESUME:
    {resume_text[:4000]}

    JOB DESCRIPTION:
    {jd_text[:4000]}
    
    Tailored Resume (Markdown):
    """
    try:
        model = genai.GenerativeModel('gemini-2.5-flash-lite')
        response = model.generate_content(prompt)
        return response.text.strip()
    except Exception as e:
        return f"Error tailoring resume: {e}"

# ===============================================================
#  LINKEDIN SCRAPER
# ===============================================================
def scrape_jobs(search_query):
    print(f"▶ Starting LinkedIn scraping for: {search_query}")
    
    # Dynamic URL construction
    encoded_query = requests.utils.quote(search_query)
    search_url = f"https://www.linkedin.com/jobs/search/?keywords={encoded_query}&location=India&f_TP=1"
    
    results = []
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()
        page.goto(search_url, wait_until="domcontentloaded", timeout=60000)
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
                # -- 1. Link (needed for title fallback) --
                link_el = c.query_selector("a.base-card__full-link")
                link = link_el.get_attribute("href").strip() if link_el else ""
                if link.startswith("/"):
                    link = BASE_URL + link

                # -- 2. Title --
                title_el = c.query_selector("h3.base-search-card__title")
                if not title_el:
                     title_el = c.query_selector(".base-search-card__title")
                title = title_el.inner_text().strip() if title_el else "N/A"

                # Fix: If title is masked (*******), try aria-label
                if "*" in title and link_el:
                    aria = link_el.get_attribute("aria-label") or ""
                    # Aria label usually: "Job Title at Company"
                    if aria and "*" not in aria:
                        if " at " in aria:
                            title = aria.split(" at ")[0]
                        else:
                            title = aria

                # -- 3. Company --
                company_el = c.query_selector(".base-search-card__subtitle")
                company = company_el.inner_text().strip() if company_el else "N/A"

                # Fix: If company is masked, try image alt or nested link
                if "*" in company:
                    # Try image alt text (company logo)
                    img_el = c.query_selector("img.artdeco-entity-image") or c.query_selector("img.job-search-card__logo-image")
                    if img_el:
                        alt = img_el.get_attribute("alt")
                        if alt and "*" not in alt:
                            company = alt
                    
                    # Try nested link in subtitle
                    if "*" in company:
                        sub_link = c.query_selector(".base-search-card__subtitle a")
                        if sub_link:
                            sub_text = sub_link.inner_text().strip()
                            if sub_text and "*" not in sub_text:
                                company = sub_text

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
# ===============================================================
def process_search(resume_text, resume_filename):
    """
    Generator function that yields log messages and final data.
    """
    # Yield the resume filename first so frontend knows it
    yield f"data: META: {json.dumps({'resume_file': resume_filename})}\n\n"
    yield f"data: LOG: Analyzing resume for keywords...\n\n"
    keywords = get_job_search_keywords(resume_text)
    yield f"data: LOG: Suggested keywords: {', '.join(keywords)}\n\n"

    all_jobs = pd.DataFrame()
    for keyword in keywords:
        yield f"data: LOG: Scraping jobs for '{keyword}'...\n\n"
        jobs = scrape_jobs(keyword)
        if not jobs.empty:
            all_jobs = pd.concat([all_jobs, jobs], ignore_index=True)
            yield f"data: LOG: Found {len(jobs)} jobs for '{keyword}'.\n\n"
        else:
            yield f"data: LOG: No jobs found for '{keyword}'.\n\n"
        time.sleep(2) 

    all_jobs = all_jobs.drop_duplicates(subset=["link"])
    
    if all_jobs.empty:
        yield f"data: LOG: No jobs found in total.\n\n"
        yield f"data: RESULT: []\n\n"
        return

    yield f"data: LOG: Found {len(all_jobs)} unique jobs. Starting AI analysis...\n\n"

    matched = []
    total = len(all_jobs)
    for idx, (_, row) in enumerate(all_jobs.iterrows()):
        yield f"data: LOG: [{idx+1}/{total}] Analyzing {row['title']} at {row['company']}...\n\n"
        jd = fetch_job_description(row["link"])
        score, synopsis, why_match, missing = analyze_with_gemini(resume_text, jd)
        
        matched.append({
            "title": row["title"],
            "company": row["company"],
            "time_posted": row["time_posted"],
            "score": score,
            "synopsis": synopsis,
            "why_match": why_match,
            "missing_skills": missing,
            "link": row["link"]
        })
        time.sleep(1)

    df = pd.DataFrame(matched).sort_values("score", ascending=False)
    final_json = json.dumps(df.to_dict(orient="records"))
    yield f"data: RESULT: {final_json}\n\n"

@app.route("/tailor", methods=["POST"])
def tailor_resume():
    try:
        data = request.json
        resume_filename = data.get("resume_filename")
        job_link = data.get("job_link")
        
        if not resume_filename or not job_link:
            return {"error": "Missing inputs"}, 400

        path = os.path.join(UPLOAD_FOLDER, resume_filename)
        if not os.path.exists(path):
            return {"error": "Resume file not found"}, 404
            
        resume_text = extract_text_from_pdf(path)
        jd_text = fetch_job_description(job_link)
        
        tailored_content = tailor_resume_with_gemini(resume_text, jd_text)
        return {"tailored_resume": tailored_content}
        
    except Exception as e:
        return {"error": str(e)}, 500

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        f = request.files.get("resume")
        if not f or f.filename == "":
            return render_template("index.html", error="Please upload a PDF resume.")

        path = os.path.join(UPLOAD_FOLDER, f.filename)
        f.save(path)
        resume_text = extract_text_from_pdf(path)

        return Response(stream_with_context(process_search(resume_text, f.filename)), mimetype='text/event-stream')

    return render_template("index.html")


# ===============================================================
#  MAIN
# ===============================================================
if __name__ == "__main__":
    app.run(debug=True, port=5000)