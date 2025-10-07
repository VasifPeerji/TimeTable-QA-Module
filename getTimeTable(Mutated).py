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
import copy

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

# === Improved Mutation Layer System ===
class TimetableMutator:
    def __init__(self, original_lecture_lookup, original_day_lecture_lookup):
        # Create deep copies of the original data
        self.original_lecture_lookup = copy.deepcopy(original_lecture_lookup)
        self.original_day_lecture_lookup = copy.deepcopy(original_day_lecture_lookup)
        
        # Create mutable copies
        self.current_lecture_lookup = copy.deepcopy(original_lecture_lookup)
        self.current_day_lecture_lookup = copy.deepcopy(original_day_lecture_lookup)
        
        # Store modification rules with exact date specificity
        self.modification_rules = {
            'lecture_cancellations': {},  # Format: {(date_str, lecture): True}
            'time_changes': {},           # Format: {(date_str, lecture): (old_time, new_time)}
            'lecture_replacements': {},   # Format: {(date_str, time): (old_lecture, new_lecture)}
            'additional_lectures': []     # Format: [(date_str, time, lecture)]
        }
        
        # Cache for resolved dates
        self.date_cache = {}
        self.current_query_date = None
    
    def resolve_date(self, day_reference):
        """Convert day references (today, tomorrow, weekday names) to actual dates"""
        today = datetime.now().date()
        
        if day_reference in self.date_cache:
            return self.date_cache[day_reference]
        
        # Handle numeric dates (15/05, May 15, etc.)
        date_patterns = [
            r'(\d{1,2})[/-](\d{1,2})(?:[/-](\d{2,4}))?',  # 15/05, 15-5, 15/05/24
            r'(\d{1,2})\s+(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*',  # 15 may, 15 may 2024
            r'(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+(\d{1,2})'   # may 15, may 15 2024
        ]
        
        for pattern in date_patterns:
            match = re.search(pattern, day_reference.lower())
            if match:
                try:
                    date_str = ' '.join([g for g in match.groups() if g])
                    parsed_date = parse(date_str, fuzzy=True).date()
                    self.date_cache[day_reference] = parsed_date
                    return parsed_date
                except:
                    continue
        
        # Handle relative dates
        if "tomorrow" in day_reference.lower():
            resolved_date = today + timedelta(days=1)
        elif "yesterday" in day_reference.lower():
            resolved_date = today - timedelta(days=1)
        elif "today" in day_reference.lower():
            resolved_date = today
        else:
            # Handle "after X days"
            match = re.search(r'after (\d{1,2}) days?', day_reference.lower())
            if match:
                delta = int(match.group(1))
                resolved_date = today + timedelta(days=delta)
            else:
                # Handle weekday names
                for full_day, variations in day_variations.items():
                    for variation in variations:
                        if re.search(rf'\b{variation}\b', day_reference.lower()):
                            # Find next occurrence of this weekday
                            weekday_num = list(day_variations.keys()).index(full_day)
                            days_ahead = (weekday_num - today.weekday()) % 7
                            if days_ahead == 0:  # If today is the weekday, assume next week
                                days_ahead = 7
                            resolved_date = today + timedelta(days=days_ahead)
                            self.date_cache[day_reference] = resolved_date
                            return resolved_date
        
        self.date_cache[day_reference] = resolved_date
        return resolved_date
    
    def set_current_date(self, date):
        """Set the current date being queried"""
        self.current_query_date = date
    
    def apply_modifications(self):
        """Apply all active modifications to the current lookup tables"""
        # Reset to original state
        self.current_lecture_lookup = copy.deepcopy(self.original_lecture_lookup)
        self.current_day_lecture_lookup = copy.deepcopy(self.original_day_lecture_lookup)
        
        if self.current_query_date is None:
            return  # No date set, use original timetable
        
        # Apply cancellations
        for (date_str, lecture), _ in self.modification_rules['lecture_cancellations'].items():
            mod_date = self.resolve_date(date_str)
            if mod_date == self.current_query_date:
                day_name = mod_date.strftime("%A").lower()
                original_time = self.original_day_lecture_lookup.get((day_name, lecture.lower()))
                if original_time:
                    original_hour = parse_hour(original_time)
                    if original_hour is not None and (day_name, original_hour) in self.current_lecture_lookup:
                        if self.current_lecture_lookup[(day_name, original_hour)].lower() == lecture.lower():
                            del self.current_lecture_lookup[(day_name, original_hour)]
                    if (day_name, lecture.lower()) in self.current_day_lecture_lookup:
                        del self.current_day_lecture_lookup[(day_name, lecture.lower())]
        
        # Apply time changes
        for (date_str, lecture), (old_time, new_time) in self.modification_rules['time_changes'].items():
            mod_date = self.resolve_date(date_str)
            if mod_date == self.current_query_date:
                day_name = mod_date.strftime("%A").lower()
                if (day_name, lecture.lower()) in self.current_day_lecture_lookup:
                    self.current_day_lecture_lookup[(day_name, lecture.lower())] = new_time
                    old_hour = parse_hour(old_time)
                    new_hour = parse_hour(new_time)
                    if old_hour is not None and new_hour is not None:
                        if (day_name, old_hour) in self.current_lecture_lookup and self.current_lecture_lookup[(day_name, old_hour)].lower() == lecture.lower():
                            self.current_lecture_lookup[(day_name, new_hour)] = lecture
                            del self.current_lecture_lookup[(day_name, old_hour)]
        
        # Apply lecture replacements
        for (date_str, time), (old_lecture, new_lecture) in self.modification_rules['lecture_replacements'].items():
            mod_date = self.resolve_date(date_str)
            if mod_date == self.current_query_date:
                day_name = mod_date.strftime("%A").lower()
                hour = parse_hour(time)
                if hour is not None and (day_name, hour) in self.current_lecture_lookup and self.current_lecture_lookup[(day_name, hour)].lower() == old_lecture.lower():
                    self.current_lecture_lookup[(day_name, hour)] = new_lecture
                if (day_name, old_lecture.lower()) in self.current_day_lecture_lookup:
                    self.current_day_lecture_lookup[(day_name, new_lecture.lower())] = self.current_day_lecture_lookup[(day_name, old_lecture.lower())]
                    del self.current_day_lecture_lookup[(day_name, old_lecture.lower())]
        
        # Apply additional lectures
        for date_str, time, lecture in self.modification_rules['additional_lectures']:
            mod_date = self.resolve_date(date_str)
            if mod_date == self.current_query_date:
                day_name = mod_date.strftime("%A").lower()
                hour = parse_hour(time)
                if hour is not None:
                    self.current_lecture_lookup[(day_name, hour)] = lecture
                self.current_day_lecture_lookup[(day_name, lecture.lower())] = time
    
    def add_modification(self, modification_text):
        """Parse and add a modification from natural language"""
        modification_text = modification_text.lower()
        day_match = resolve_day_from_query(modification_text)
        
        if not day_match:
            print("Could not determine day for modification. Please specify a day.")
            return
        
        # Cancellation: "The AP lecture will not be scheduled tomorrow"
        if "not be scheduled" in modification_text or "is cancelled" in modification_text:
            lecture_match = find_lecture_in_query(modification_text)
            if lecture_match:
                self.modification_rules['lecture_cancellations'][(day_match, lecture_match)] = True
        
        # Time change: "The ML lecture will be late by an hour on Wednesday"
        elif "late by" in modification_text or "early by" in modification_text:
            lecture_match = find_lecture_in_query(modification_text)
            if lecture_match:
                mod_date = self.resolve_date(day_match)
                day_name = mod_date.strftime("%A").lower()
                original_time = self.original_day_lecture_lookup.get((day_name, lecture_match.lower()))
                if original_time:
                    hours_change = 1  # default
                    change_match = re.search(r'(late|early) by (\d+) hours?', modification_text)
                    if change_match:
                        hours_change = int(change_match.group(2))
                        if change_match.group(1) == 'early':
                            hours_change = -hours_change
                    
                    try:
                        original_dt = parse(original_time, fuzzy=True)
                        new_dt = original_dt + timedelta(hours=hours_change)
                        new_time = new_dt.strftime("%H:%M")
                        self.modification_rules['time_changes'][(day_match, lecture_match)] = (original_time, new_time)
                    except:
                        pass
        
        # Replacement: "There will be CV lecture instead of SF lecture on 15/05"
        elif "instead of" in modification_text or "replaced by" in modification_text:
            parts = re.split(r'instead of|replaced by', modification_text)
            if len(parts) >= 2:
                new_lecture = find_lecture_in_query(parts[0])
                old_lecture = find_lecture_in_query(parts[1])
                if new_lecture and old_lecture:
                    mod_date = self.resolve_date(day_match)
                    day_name = mod_date.strftime("%A").lower()
                    original_time = self.original_day_lecture_lookup.get((day_name, old_lecture.lower()))
                    if original_time:
                        self.modification_rules['lecture_replacements'][(day_match, original_time)] = (old_lecture, new_lecture)
        
        # Additional lecture: "There will be 2 AP lectures at 2 on Friday"
        elif "additional" in modification_text or "extra" in modification_text:
            lecture_match = find_lecture_in_query(modification_text)
            time_match = re.search(r'at (\d{1,2})(?::\d{2})?(?:\s*(am|pm))?', modification_text)
            if lecture_match and time_match:
                hour = int(time_match.group(1))
                if time_match.group(2):  # handle am/pm
                    if time_match.group(2) == 'pm' and hour < 12:
                        hour += 12
                    elif time_match.group(2) == 'am' and hour == 12:
                        hour = 0
                self.modification_rules['additional_lectures'].append((day_match, f"{hour}:00", lecture_match))
        
        self.apply_modifications()


mutator = TimetableMutator(lecture_lookup, day_lecture_lookup)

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

    # Then check for day variations
    for full_day, variations in day_variations.items():
        for variation in variations:
            if re.search(rf'\b{variation}\b', query):
                return full_day

    # Check for "tomorrow"
    if "tomorrow" in query:
        return (today + timedelta(days=1)).strftime("%A").lower()

    # Check for "after N days"
    match = re.search(r'after (\d{1,2}) days?', query)
    if match:
        delta = int(match.group(1))
        return (today + timedelta(days=delta)).strftime("%A").lower()

    # Default to today
    return today.strftime("%A").lower()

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

    # Resolve the actual date for this query
    found_day_reference = resolve_day_from_query(query_lower)
    found_date = mutator.resolve_date(found_day_reference)
    found_day_name = found_date.strftime("%A").lower()
    
    # Tell the mutator to prepare modifications for this specific date
    mutator.set_current_date(found_date)
    mutator.apply_modifications()
    
    found_lecture = find_lecture_in_query(query_lower)

    # === Handle explicit time queries first ===
    if explicit_hour is not None:
        if (found_day_name, explicit_hour) in mutator.current_lecture_lookup:
            return f"{mutator.current_lecture_lookup[(found_day_name, explicit_hour)]} lecture is scheduled at {explicit_hour}:00 on {found_day_name.capitalize()} ({found_date.strftime('%d/%m/%Y')})."
        else:
            return f"There is no lecture scheduled at {explicit_hour}:00 on {found_day_name.capitalize()} ({found_date.strftime('%d/%m/%Y')})."

    # === Handle full-day lecture queries ===
    full_day_keywords = [
        "schedule", "timetable", "all lectures", "lectures on", "day lectures", "lectures for", "what lectures are",
        "what's the schedule", "classes on", "today's lectures", "lectures today"
    ]
    is_full_day_query = any(kw in query_lower for kw in full_day_keywords) and not re.search(r'\b(at|when|is there)\b', query_lower)

    if is_full_day_query:
        # Get all lectures for the day from the current (modified) lookup
        lectures_today = []
        for hour in range(24):
            if (found_day_name, hour) in mutator.current_lecture_lookup:
                lecture = mutator.current_lecture_lookup[(found_day_name, hour)]
                # Find the time slot for this lecture
                time_slot = mutator.current_day_lecture_lookup.get((found_day_name, lecture.lower()))
                if time_slot:
                    lectures_today.append(f"{time_slot} – {lecture}")
        if lectures_today:
            return f"Lectures on {found_day_name.capitalize()} ({found_date.strftime('%d/%m/%Y')}):\n" + "\n".join(lectures_today)
        else:
            return f"There are no lectures scheduled on {found_day_name.capitalize()} ({found_date.strftime('%d/%m/%Y')})."

    # === Check if it's a lecture-on-day question ===
    if found_day_name and found_lecture:
        key = (found_day_name, found_lecture.lower())
        if key in mutator.current_day_lecture_lookup:
            return f"There is a {found_lecture} lecture on {found_day_name.capitalize()} ({found_date.strftime('%d/%m/%Y')}) at {mutator.current_day_lecture_lookup[key]}."
        else:
            return f"There is no {found_lecture} lecture on {found_day_name.capitalize()} ({found_date.strftime('%d/%m/%Y')})."

    # === Check if it's a time-on-day question ===
    hour_match = re.search(r'\b(\d{1,2})\b', query_lower)
    if found_day_name and hour_match:
        hour = int(hour_match.group(1))
        if (found_day_name, hour) in mutator.current_lecture_lookup:
            return f"{mutator.current_lecture_lookup[(found_day_name, hour)]} lecture is scheduled at {hour}:00 on {found_day_name.capitalize()} ({found_date.strftime('%d/%m/%Y')})."
        else:
            return f"There is no lecture scheduled at {hour}:00 on {found_day_name.capitalize()} ({found_date.strftime('%d/%m/%Y')})."

    # === Fallback to semantic search ===
    query_vec = model.encode([original_query])
    query_vec = normalize(query_vec, axis=1).astype(np.float32)
    D, I = index.search(query_vec, 1)
    similarity_score = D[0][0]
    answer_index = I[0][0]
    answer = answers[answer_index].strip()

    threshold = 0.7
    if similarity_score < threshold:
        return "There is no lecture scheduled at that time."

    return answer

# === Admin Console ===
def admin_interface():
    print("\nAdmin Mode - Enter modifications (or 'exit' to return to user mode):")
    print("Examples:")
    print("- The AP lecture will not be scheduled today")
    print("- The ML lecture will be late by an hour")
    print("- There will be CV lecture instead of SF lecture")
    print("- The NO lecture will be 2 hours early")
    print("- There will be 2 AP lectures at 2")
    
    while True:
        modification = input("\nEnter modification: ")
        if modification.lower() == 'exit':
            break
        mutator.add_modification(modification)
        print("Modification applied successfully!")

# === Enhanced Console App ===
print("Timetable Assistant ready. Ask me about your schedule!")
print("Type 'admin' to enter modification mode")

while True:
    user_input = input("\nAsk your question (or type 'exit'): ")
    if user_input.lower() == 'exit':
        break
    elif user_input.lower() == 'admin':
        admin_interface()
    else:
        print("Answer:", ask_question(user_input))