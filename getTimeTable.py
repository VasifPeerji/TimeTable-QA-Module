import os
import tabula
import pandas as pd
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from datetime import datetime, timedelta
from dateutil.parser import parse
from sklearn.preprocessing import normalize
import re

# Load transformer model
model = SentenceTransformer('all-MiniLM-L6-v2')

# Set Java options for Tabula
os.environ["JAVA_TOOL_OPTIONS"] = "--enable-native-access=ALL-UNNAMED"

# Define lecture abbreviations and variations
lecture_variations = {
    'ML': ['machine learning', 'mach learn', 'machin learn', 'ml'],
    'CV': ['computer vision', 'comp vis', 'comput vis', 'cv'],
    'AP': ['advanced python', 'adv python', 'adv py', 'ap'],
    'NO': ['numerical optimization', 'num optim', 'num opt', 'no'],
    'SF': ['statistical foundation', 'stat found', 'stat fdn', 'sf', 'stats'],
    'PR': ['project', 'proj', 'pr'],
    'BR': ['break', 'br']
}

# Define day abbreviations
day_variations = {
    'monday': ['mon', 'mond', 'monday'],
    'tuesday': ['tue', 'tues', 'tuesday'],
    'wednesday': ['wed', 'wednes', 'wednesday'],
    'thursday': ['thu', 'thur', 'thurs', 'thursday'],
    'friday': ['fri', 'frid', 'friday'],
    'saturday': ['sat', 'satur', 'saturday'],
    'sunday': ['sun', 'sund', 'sunday']
}

# Helper: parse hour safely
def parse_hour(text):
    try:
        return parse(text.strip(), fuzzy=True).hour
    except:
        return None

# Extract timetable from PDF
def extract_timetable(pdf_path):
    dfs = tabula.read_pdf(pdf_path, pages='all', multiple_tables=True)
    df = pd.concat(dfs, ignore_index=True)
    df.columns = [str(col).strip().capitalize() for col in df.columns]
    return df

df = extract_timetable("V:/timetableSem2.pdf")

# === Preprocess and build QA pairs ===
timing = df.iloc[:, 0].tolist()
days = df.columns.tolist()[1:]
days_lectures = {day: df[day].tolist() for day in days}
qa_pairs = []
answers = []
lecture_lookup = {}  # (day.lower(), hour) -> lecture
day_lecture_lookup = {}  # (day.lower(), lecture.lower()) -> time

for i, time_slot in enumerate(timing):
    raw = str(timing[i])  # Convert to string to handle float values
    if not raw or raw.lower() == 'nan':
        continue
    
    raw = raw.replace("–", "-").replace("to", "-")
    raw = re.sub(r'\s+', '', raw)

    parts = raw.lower().split('-')
    start_hour = parse_hour(parts[0]) if len(parts) >= 1 else None
    end_hour = parse_hour(parts[1]) if len(parts) == 2 else start_hour

    if start_hour is None or end_hour is None:
        continue
    if end_hour < start_hour:
        end_hour += 12

    for day in days:
        lecture = str(days_lectures[day][i]).strip()
        if lecture and lecture.lower() != 'nan':
            # Add all variations of the lecture to the lookup
            lecture_vars = [lecture.lower()]
            if lecture in lecture_variations:
                lecture_vars.extend(lecture_variations[lecture])
            
            for lecture_var in lecture_vars:
                for hour in range(start_hour, end_hour):
                    lecture_lookup[(day.lower(), hour)] = lecture
                    for variant in [f"{hour}", f"{hour}:00", f"{hour} o'clock", f"{hour}am", f"{hour}pm"]:
                        qa_pairs.append(f"What lecture is there at {variant} on {day}?")
                        answers.append(lecture)

                qa_pairs.append(f"What lecture is there at {time_slot} on {day}?")
                answers.append(lecture)

                # Reverse and Yes/No
                qa_pairs.append(f"When is {lecture_var} lecture on {day}?")
                answers.append(time_slot)

                qa_pairs.append(f"Is there a {lecture_var} lecture on {day}?")
                answers.append(f"Yes, at {time_slot}")

                # Populate day-lecture lookup with all variations
                day_lecture_lookup[(day.lower(), lecture_var)] = time_slot

# === FAISS Embedding Setup ===
if not qa_pairs:
    raise ValueError("No QA pairs were generated. Check your PDF structure.")

question_embeddings = model.encode(qa_pairs)
dimension = question_embeddings[0].shape[0]
normalized_embeddings = normalize(question_embeddings, axis=1)
index = faiss.IndexFlatIP(dimension)
index.add(normalized_embeddings.astype(np.float32))

# === Utility to get weekday from query ===
def resolve_day_from_query(query):
    today = datetime.now()
    query = query.lower()

    # First check for direct date patterns (dd/mm, dd-mm, dd mm, dd/mm/yy, etc.)
    date_patterns = [
        r'(\d{1,2})[/-](\d{1,2})(?:[/-](\d{2,4}))?',  # 15/05, 15-5, 15/05/24
        r'(\d{1,2})\s+(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*',  # 15 may, 15 may 2024
        r'(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+(\d{1,2})'   # may 15, may 15 2024
    ]
    
    for pattern in date_patterns:
        date_match = re.search(pattern, query)
        if date_match:
            try:
                date_str = ' '.join([g for g in date_match.groups() if g])
                parsed_date = parse(date_str, fuzzy=True)
                return parsed_date.strftime("%A").lower()
            except:
                continue

    # Then check for day variations (keep existing code)
    for full_day, variations in day_variations.items():
        for variation in variations:
            if re.search(rf'\b{variation}\b', query):
                return full_day

    # Check for "tomorrow" (keep existing code)
    if "tomorrow" in query:
        return (today + timedelta(days=1)).strftime("%A").lower()

    # Check for "after N days" (keep existing code)
    match = re.search(r'after (\d{1,2}) days?', query)
    if match:
        delta = int(match.group(1))
        return (today + timedelta(days=delta)).strftime("%A").lower()

    # Default to today (keep existing code)
    return today.strftime("%A").lower()

# === Enhanced Smart QA Function ===
def ask_question(query):
    original_query = query
    query_lower = query.lower()

    # First try to extract explicit time if present (e.g., "at 11 on 13/5/25")
    time_match = re.search(r'at (\d{1,2})(?::\d{2})?(?:\s*(am|pm))?\s+(?:on|for)\s+', query_lower)
    explicit_hour = None
    if time_match:
        explicit_hour = int(time_match.group(1))
        if time_match.group(2):  # handle am/pm
            if time_match.group(2) == 'pm' and explicit_hour < 12:
                explicit_hour += 12
            elif time_match.group(2) == 'am' and explicit_hour == 12:
                explicit_hour = 0

    found_day = resolve_day_from_query(query_lower)
    found_lecture = find_lecture_in_query(query_lower)

    # === Handle explicit time queries first ===
    if explicit_hour is not None:
        if (found_day, explicit_hour) in lecture_lookup:
            return f"{lecture_lookup[(found_day, explicit_hour)]} lecture is scheduled at {explicit_hour}:00 on {found_day.capitalize()}."
        else:
            return f"There is no lecture scheduled at {explicit_hour}:00 on {found_day.capitalize()}."

# === Find matching lecture in query ===
def find_lecture_in_query(query):
    query = query.lower()
    # First check for exact matches in variations
    for lecture, variations in lecture_variations.items():
        for variation in variations:
            if re.search(rf'\b{variation}\b', query):
                return lecture
    # Then check for partial matches
    for lecture in lecture_variations.keys():
        if re.search(rf'\b{lecture}\b', query):
            return lecture
    return None

# === Smart QA Function ===
def ask_question(query):
    original_query = query
    query = query.lower()

    found_day = resolve_day_from_query(query)
    found_lecture = find_lecture_in_query(query)

    # === Handle full-day lecture queries ===
    full_day_keywords = [
        "schedule", "timetable", "all lectures", "lectures on", "day lectures", "lectures for", "what lectures are",
        "what's the schedule", "classes on", "today's lectures", "lectures today"
    ]
    is_full_day_query = any(kw in query for kw in full_day_keywords) and not re.search(r'\b(at|when|is there)\b', query)

    if is_full_day_query:
        lectures_today = []
        for i, time_slot in enumerate(timing):
            lecture = str(days_lectures[found_day.capitalize()][i]).strip()
            if lecture and lecture.lower() != 'nan':
                lectures_today.append(f"{time_slot} – {lecture}")
        if lectures_today:
            return f"Lectures on {found_day.capitalize()}:\n" + "\n".join(lectures_today)
        else:
            return f"There are no lectures scheduled on {found_day.capitalize()}."

    # === Check if it's a lecture-on-day question ===
    if found_day and found_lecture:
        # Try all variations of the lecture
        lecture_vars = [found_lecture.lower()]
        if found_lecture in lecture_variations:
            lecture_vars.extend(lecture_variations[found_lecture])
        
        for lecture_var in lecture_vars:
            key = (found_day, lecture_var)
            if key in day_lecture_lookup:
                return f"There is a {found_lecture} lecture on {found_day.capitalize()} at {day_lecture_lookup[key]}."
        
        return f"There is no {found_lecture} lecture on {found_day.capitalize()}."

    # === Check if it's a time-on-day question ===
    hour_match = re.search(r'\b(\d{1,2})\b', query)
    if found_day and hour_match:
        hour = int(hour_match.group(1))
        if (found_day, hour) in lecture_lookup:
            return f"{lecture_lookup[(found_day, hour)]} lecture is scheduled at {hour}:00 on {found_day.capitalize()}."
        else:
            return "There is no lecture scheduled at that time."

    # === Fallback to semantic search ===
    query_vec = model.encode([query])
    query_vec = normalize(query_vec, axis=1).astype(np.float32)
    D, I = index.search(query_vec, 1)
    similarity_score = D[0][0]
    answer_index = I[0][0]
    answer = answers[answer_index].strip()

    threshold = 0.7
    if similarity_score < threshold:
        return "There is no lecture scheduled at that time."

    return answer

# === Console App ===
print("Timetable Assistant ready. Ask me about your schedule!")
print("Examples:")
print("- What lectures do I have on Monday?")
print("- When is the ML lecture on Wednesday?")
print("- Is there a lecture at 10am today?")
print("- What's my schedule for tomorrow?")
print("- Do I have Computer Vision on Thu?")

while True:
    user_question = input("\nAsk your question (or type 'exit'): ")
    if user_question.lower() == 'exit':
        break
    print("Answer:", ask_question(user_question))