"""
============================================================
AL-2002 PROJECT 2026 - MODULE 3: Unsupervised Learning
Automated Exam Management System using K-Means Clustering
============================================================
Description:
    This module implements an automated exam management system for
    National University FAST. It uses K-Means clustering to group
    students by domain and batch, generates optimized seating plans
    for 30 rooms, allocates faculty based on domain expertise, and
    presents results through a user-friendly GUI.

Features:
    - Synthetic data generation for 2400–2500 students
    - K-Means clustering via scikit-learn
    - Elbow method to determine optimal cluster count
    - Room seating plan generation respecting capacity limits
    - Faculty allocation per domain expertise
    - Tkinter GUI with tabbed interface
    - Report export to CSV

"""

# ─────────────────────────────────────────────
# Standard & Third-Party Imports
# ─────────────────────────────────────────────
import random
import time
import tkinter as tk
from tkinter import ttk, messagebox, filedialog

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from sklearn.cluster import KMeans
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import silhouette_score


# ═══════════════════════════════════════════════════════════
#  SECTION 1 – DATA GENERATION
# ═══════════════════════════════════════════════════════════

def generate_student_data(seed: int = 42) -> pd.DataFrame:
    """
    Generate a synthetic student dataset with ~2400-2500 students
    across batches 19-23 and five domains.
    """
    random.seed(seed)
    np.random.seed(seed)

    DOMAINS = [
        "Computer Science",
        "Artificial Intelligence",
        "Business Analytics",
        "Software Engineering",
        "Electrical Engineering",
    ]

    BATCHES = [19, 20, 21, 22, 23]

    # Students per (batch, domain) — total ≈ 2450, within the 2400-2500 range
    count_map = {
        (19, "Computer Science"): 140,
        (19, "Artificial Intelligence"): 80,
        (19, "Business Analytics"): 65,
        (19, "Software Engineering"): 100,
        (19, "Electrical Engineering"): 90,
        (20, "Computer Science"): 145,
        (20, "Artificial Intelligence"): 85,
        (20, "Business Analytics"): 70,
        (20, "Software Engineering"): 105,
        (20, "Electrical Engineering"): 95,
        (21, "Computer Science"): 150,
        (21, "Artificial Intelligence"): 90,
        (21, "Business Analytics"): 75,
        (21, "Software Engineering"): 110,
        (21, "Electrical Engineering"): 100,
        (22, "Computer Science"): 140,
        (22, "Artificial Intelligence"): 85,
        (22, "Business Analytics"): 65,
        (22, "Software Engineering"): 95,
        (22, "Electrical Engineering"): 85,
        (23, "Computer Science"): 130,
        (23, "Artificial Intelligence"): 75,
        (23, "Business Analytics"): 60,
        (23, "Software Engineering"): 90,
        (23, "Electrical Engineering"): 80,
    }

    # Synthetic name pools for realistic student names
    first_names = ["Ali", "Sara", "Usman", "Ayesha", "Bilal", "Hina",
                   "Kamran", "Nadia", "Tariq", "Zara", "Asif", "Maria",
                   "Imran", "Rabia", "Shahid", "Fatima", "Junaid", "Sana",
                   "Adnan", "Lubna", "Hassan", "Amna", "Faisal", "Kiran"]
    last_names  = ["Khan", "Ahmed", "Malik", "Raza", "Shah", "Hussain",
                   "Mirza", "Qureshi", "Butt", "Farooq", "Siddiqui",
                   "Yousaf", "Iqbal", "Zahra", "Akram", "Baig", "Aziz",
                   "Nawaz", "Perveen", "Chaudhry", "Ansari", "Sheikh"]

    records = []
    student_id = 1000

    for (batch, domain), count in count_map.items():
        for i in range(count):
            roll       = f"{batch}F{str(student_id).zfill(4)}"
            first_name = random.choice(first_names)
            last_name  = random.choice(last_names)
            records.append({
                "student_id":  student_id,
                "roll_number": roll,
                "name":        f"{first_name} {last_name}",
                "batch":       batch,
                "domain":      domain,
            })
            student_id += 1

    df = pd.DataFrame(records)
    return df.sample(frac=1, random_state=seed).reset_index(drop=True)


def generate_room_data() -> pd.DataFrame:
    """
    Generate room information for 30 exam halls.
    """
    rooms = []
    for i in range(1, 31):
        if i <= 5:          # first 5 rooms – smaller
            capacity = 25
        elif i <= 25:       # middle 20 rooms – standard
            capacity = random.choice([30, 32, 35])
        else:               # last 5 rooms – larger
            capacity = 35
        rooms.append({
            "room_id": i,
            "room_name": f"Room-{i:02d}",
            "capacity": capacity,
        })
    return pd.DataFrame(rooms)


def generate_faculty_data() -> pd.DataFrame:
    """
    Generate faculty data with domain expertise.
    8 faculty members per domain = 40 total, which guarantees that
    every room in a single session can have a unique faculty supervisor
    (30 rooms per session, 40 available faculty).

    Returns:
        pd.DataFrame: DataFrame with columns
            [faculty_id, name, domain, availability]
    """
    DOMAINS = [
        "Computer Science",
        "Artificial Intelligence",
        "Business Analytics",
        "Software Engineering",
        "Electrical Engineering",
    ]

    # 8 unique names per domain (40 total faculty)
    domain_faculty_names = {
        "Computer Science": [
            "Dr. Ali Hassan",       "Dr. Sara Ahmed",
            "Prof. Usman Khan",     "Dr. Ayesha Malik",
            "Prof. Zubair Alam",    "Dr. Noman Bashir",
            "Prof. Kashif Raza",    "Dr. Hira Tariq",
        ],
        "Artificial Intelligence": [
            "Prof. Bilal Raza",     "Dr. Hina Shah",
            "Prof. Kamran Mirza",   "Dr. Nadia Qureshi",
            "Prof. Waqas Mehmood",  "Dr. Anum Farhan",
            "Prof. Saad Mahmood",   "Dr. Zainab Akhtar",
        ],
        "Business Analytics": [
            "Prof. Tariq Butt",     "Dr. Zara Hussain",
            "Prof. Asif Nawaz",     "Dr. Maria Farooq",
            "Prof. Sadia Waheed",   "Dr. Rehan Arif",
            "Prof. Lubna Saeed",    "Dr. Javeria Khan",
        ],
        "Software Engineering": [
            "Prof. Imran Siddiqui", "Dr. Rabia Yousaf",
            "Prof. Shahid Iqbal",   "Dr. Fatima Zahra",
            "Prof. Hamza Qadri",    "Dr. Iqra Manzoor",
            "Prof. Talha Sohail",   "Dr. Maryam Noor",
        ],
        "Electrical Engineering": [
            "Prof. Junaid Akram",   "Dr. Sana Baig",
            "Prof. Adnan Aziz",     "Dr. Lubna Perveen",
            "Prof. Rizwan Haider",  "Dr. Faiza Siddiq",
            "Prof. Omar Farooq",    "Dr. Naila Rashid",
        ],
    }

    records = []
    fid = 1
    for domain, names in domain_faculty_names.items():
        for name in names:
            records.append({
                "faculty_id":   fid,
                "name":         name,
                "domain":       domain,
                "availability": True,
            })
            fid += 1

    return pd.DataFrame(records)


# ═══════════════════════════════════════════════════════════
#  SECTION 2 – DATA PREPROCESSING
# ═══════════════════════════════════════════════════════════

def preprocess_data(student_df: pd.DataFrame):
    """
    Encode categorical columns and scale numerical features
    to prepare data for K-Means clustering.
    """
    domain_encoder = LabelEncoder()
    batch_encoder  = LabelEncoder()

    domain_encoded = domain_encoder.fit_transform(student_df["domain"])
    batch_encoded  = batch_encoder.fit_transform(student_df["batch"])

    # Feature matrix: [domain_code, batch_code]
    features = np.column_stack([domain_encoded, batch_encoded])

    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)

    return features_scaled, domain_encoder, batch_encoder, domain_encoded, batch_encoded


# ═══════════════════════════════════════════════════════════
#  SECTION 3 – OPTIMAL CLUSTER SELECTION (ELBOW METHOD)
# ═══════════════════════════════════════════════════════════

def find_optimal_clusters(features_scaled: np.ndarray,
                          max_k: int = 30) -> tuple:
    """
    Use the Elbow Method and Silhouette Score to determine
    the optimal number of K-Means clusters.
    """
    inertias    = []
    sil_scores  = []
    unique_points = len(np.unique(features_scaled, axis=0))
    max_k = min(max_k, unique_points)
    k_range = range(2, max_k + 1)

    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(features_scaled)
        inertias.append(km.inertia_)
        if k <= len(features_scaled) - 1:
            sil_scores.append(silhouette_score(
                features_scaled, labels, sample_size=2000, random_state=42))
        else:
            sil_scores.append(0)

    # Elbow: largest drop in inertia
    diffs = np.diff(inertias)
    optimal_k = int(k_range[np.argmax(np.abs(np.diff(diffs))) + 1])
    # Safety clamp to [5, 30]
    optimal_k = max(5, min(optimal_k, 30))

    return optimal_k, list(inertias), list(sil_scores)


# ═══════════════════════════════════════════════════════════
#  SECTION 4 – K-MEANS CLUSTERING
# ═══════════════════════════════════════════════════════════

def run_kmeans(student_df: pd.DataFrame,
               features_scaled: np.ndarray,
               n_clusters: int) -> pd.DataFrame:
    """
    Apply K-Means clustering and attach cluster labels to
    the student DataFrame.
    """
    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    student_df = student_df.copy()
    student_df["cluster"] = km.fit_predict(features_scaled)
    return student_df


# ═══════════════════════════════════════════════════════════
#  SECTION 5 – SEATING PLAN GENERATION
# ═══════════════════════════════════════════════════════════

def generate_seating_plan(student_df: pd.DataFrame,
                           room_df: pd.DataFrame) -> pd.DataFrame:
    """
    Assign students to exam rooms, strictly respecting each room's
    capacity (25–35 seats). Uses a session-based model: once all
    30 rooms are filled in a session, a new session begins.
    Each (session, room) pair never exceeds its room capacity.
    Students from the same cluster sit together where possible.
returns:
        pd.DataFrame: Student DataFrame with
            'room', 'seat_number', 'session' columns added.
            student_count per (session, room) will never exceed capacity.
    """
    result_df = student_df.copy()
    result_df["room"]        = None
    result_df["seat_number"] = None
    result_df["session"]     = None

    # Build ordered room list with their capacities
    room_list     = room_df["room_name"].tolist()
    room_capacity = dict(zip(room_df["room_name"], room_df["capacity"]))

    # Track seats used per (session, room) — key = (session_no, room_name)
    # This guarantees capacity is NEVER exceeded for any single session-room slot
    slot_used: dict = {}   # (session, room) -> seats filled so far
    current_session = 1
    room_pointer    = 0    # which room we're currently filling

    def next_slot():
        """
        Return (session, room, seat_number) for the next student.
        Advances room_pointer when a room is full in the current session;
        advances session when all 30 rooms are full.
        """
        nonlocal current_session, room_pointer

        while True:
            room_name = room_list[room_pointer]
            key       = (current_session, room_name)
            cap       = room_capacity[room_name]
            used      = slot_used.get(key, 0)

            if used < cap:
                # This slot has space — assign here
                slot_used[key] = used + 1
                return current_session, room_name, used + 1
            else:
                # Room is full in this session → move to next room
                room_pointer += 1
                if room_pointer >= len(room_list):
                    # All rooms full → start a new session
                    current_session += 1
                    room_pointer = 0

    # Assign seats cluster by cluster so same-domain/batch students
    # are seated together as much as possible
    for cluster_id in sorted(result_df["cluster"].unique()):
        cluster_idx = result_df[result_df["cluster"] == cluster_id].index.tolist()
        for idx in cluster_idx:
            sess, room, seat = next_slot()
            result_df.at[idx, "session"]     = sess
            result_df.at[idx, "room"]        = room
            result_df.at[idx, "seat_number"] = seat

    return result_df


# ═══════════════════════════════════════════════════════════
#  SECTION 6 – FACULTY ALLOCATION
# ═══════════════════════════════════════════════════════════

def allocate_faculty(seating_df: pd.DataFrame,
                     faculty_df: pd.DataFrame,
                     room_df: pd.DataFrame) -> pd.DataFrame:
    """
    Allocate ONE unique faculty member per (session, room) slot.
    A faculty member is NEVER assigned to more than one room in the
    same session — just like real exam duty rosters.
    """

    # Build a flat list of all faculty names (used for duty rotation)
    all_faculty   = faculty_df["name"].tolist()
    faculty_domain = dict(zip(faculty_df["name"], faculty_df["domain"]))

    # Build domain → faculty list mapping
    domain_faculty: dict = {}
    for domain in faculty_df["domain"].unique():
        domain_faculty[domain] = faculty_df[
            faculty_df["domain"] == domain]["name"].tolist()

    # Get all unique (session, room) slots that actually have students
    occupied = (
        seating_df
        .dropna(subset=["session", "room"])
        .groupby(["session", "room"])
        .agg(
            student_count  = ("student_id", "count"),
            dominant_domain= ("domain",     lambda x: x.value_counts().idxmax()),
            domains_present= ("domain",     lambda x: ", ".join(sorted(x.unique()))),
        )
        .reset_index()
        .sort_values(["session", "room"])
    )

    allocation_records = []

    # Per-session set of already-assigned faculty (prevents same person
    # being in two rooms at the same time)
    session_assigned: dict = {}   # session_no -> set of faculty names already on duty

    # Global load counter so faculty duty is spread evenly overall
    load_counter = {name: 0 for name in all_faculty}

    for _, row in occupied.iterrows():
        session      = int(row["session"])
        room_name    = row["room"]
        dom          = row["dominant_domain"]
        student_cnt  = int(row["student_count"])
        domains_str  = row["domains_present"]

        if session not in session_assigned:
            session_assigned[session] = set()

        busy_this_session = session_assigned[session]

        # Try to pick an available faculty from the dominant domain
        # who is NOT already assigned in this session
        chosen = None
        candidates = domain_faculty.get(dom, [])
        available  = [f for f in candidates if f not in busy_this_session]

        if available:
            # Pick the least loaded available faculty
            chosen = min(available, key=lambda f: load_counter[f])
        else:
            # Fall back: any faculty not busy in this session
            available_any = [f for f in all_faculty if f not in busy_this_session]
            if available_any:
                chosen = min(available_any, key=lambda f: load_counter[f])
            else:
                # Every faculty member is already assigned this session
                # (more rooms than faculty in one session) — pick least loaded
                chosen = min(all_faculty, key=lambda f: load_counter[f])

        # Mark this faculty as busy for this session
        session_assigned[session].add(chosen)
        load_counter[chosen] += 1

        allocation_records.append({
            "session":          session,
            "room":             room_name,
            "student_count":    student_cnt,
            "domains_present":  domains_str,
            "dominant_domain":  dom,
            "assigned_faculty": chosen,
            "faculty_domain":   faculty_domain.get(chosen, "N/A"),
        })

    return pd.DataFrame(allocation_records).sort_values(["session", "room"])


# ═══════════════════════════════════════════════════════════
#  SECTION 7 – REPORT GENERATION
# ═══════════════════════════════════════════════════════════

def generate_report(seating_df: pd.DataFrame,
                    allocation_df: pd.DataFrame,
                    filepath: str) -> None:
    """
    Export the seating plan and faculty allocation to a CSV report.

    Args:
        seating_df    (pd.DataFrame): Final seating data
        allocation_df (pd.DataFrame): Faculty allocation data
        filepath      (str): Output CSV file path
    """
    with open(filepath, "w", newline="", encoding="utf-8") as f:
        f.write("=== SEATING PLAN ===\n")
        seating_df.to_csv(f, index=False)
        f.write("\n=== FACULTY ALLOCATION ===\n")
        allocation_df.to_csv(f, index=False)


# ═══════════════════════════════════════════════════════════
#  SECTION 8 – TKINTER GUI
# ═══════════════════════════════════════════════════════════

class ExamManagementApp(tk.Tk):
    """
    Main Tkinter application window for the Exam Management System.
    Provides tabs for:
        1. Dashboard  – run clustering and view summary
        2. Seating    – browse the seating plan table
        3. Faculty    – view faculty allocation per room
        4. Analytics  – elbow / silhouette charts
    """

    # ── colour palette ──
    BG      = "#0f172a"
    PANEL   = "#1e293b"
    ACCENT  = "#38bdf8"
    TEXT    = "#e2e8f0"
    SUBTEXT = "#94a3b8"
    SUCCESS = "#4ade80"
    WARN    = "#fbbf24"

    def __init__(self):
        super().__init__()
        self.title("AL-2002 · Exam Management System  –  Module 3")
        self.geometry("1100x720")
        self.configure(bg=self.BG)
        self.resizable(True, True)

        # State
        self.student_df    = None
        self.room_df       = None
        self.faculty_df    = None
        self.seating_df    = None
        self.allocation_df = None
        self.optimal_k     = tk.IntVar(value=15)
        self.inertias      = []
        self.sil_scores    = []

        self._build_header()
        self._build_notebook()
        self._build_status_bar()

        # Auto-load data on start
        self.after(200, self._load_data)

    # ── Header ───────────────────────────────────────────────
    def _build_header(self):
        hdr = tk.Frame(self, bg=self.ACCENT, height=56)
        hdr.pack(fill="x")
        tk.Label(
            hdr,
            text="  🎓  Automated Exam Management System  –  K-Means Clustering",
            bg=self.ACCENT, fg=self.BG,
            font=("Segoe UI", 14, "bold"),
        ).pack(side="left", padx=16, pady=12)
        tk.Label(
            hdr, text="FAST-NU Faisalabad",
            bg=self.ACCENT, fg=self.BG,
            font=("Segoe UI", 10),
        ).pack(side="right", padx=16)

    # ── Notebook tabs ─────────────────────────────────────────
    def _build_notebook(self):
        style = ttk.Style(self)
        style.theme_use("default")
        style.configure("TNotebook",       background=self.BG, borderwidth=0)
        style.configure("TNotebook.Tab",   background=self.PANEL, foreground=self.SUBTEXT,
                        padding=[18, 10], font=("Segoe UI", 13, "bold"))
        style.map("TNotebook.Tab",
                  background=[("selected", self.ACCENT)],
                  foreground=[("selected", self.BG)])

        nb = ttk.Notebook(self)
        nb.pack(fill="both", expand=True, padx=8, pady=8)

        self.tab_dash    = tk.Frame(nb, bg=self.BG)
        self.tab_seating = tk.Frame(nb, bg=self.BG)
        self.tab_faculty = tk.Frame(nb, bg=self.BG)
        self.tab_charts  = tk.Frame(nb, bg=self.BG)

        nb.add(self.tab_dash,    text="  Dashboard  ")
        nb.add(self.tab_seating, text="  Seating Plan  ")
        nb.add(self.tab_faculty, text="  Faculty Allocation  ")
        nb.add(self.tab_charts,  text="  Analytics  ")

        self._build_dashboard()
        self._build_seating_tab()
        self._build_faculty_tab()
        self._build_charts_tab()

    # ── Status bar ───────────────────────────────────────────
    def _build_status_bar(self):
        self.status_var = tk.StringVar(value="Ready – click Run Clustering to begin.")
        bar = tk.Label(self, textvariable=self.status_var,
                       bg=self.PANEL, fg=self.SUBTEXT,
                       anchor="w", font=("Segoe UI", 14, "bold"), padx=10)
        bar.pack(fill="x", side="bottom")

    # ════════════════════════════════════════════════════════
    #  TAB 1 – DASHBOARD
    # ════════════════════════════════════════════════════════
    def _build_dashboard(self):
        root = self.tab_dash

        # ── Left control panel ────────────────────────────
        ctrl = tk.Frame(root, bg=self.PANEL, width=260)
        ctrl.pack(side="left", fill="y", padx=(8, 4), pady=8)
        ctrl.pack_propagate(False)

        def lbl(parent, text, size=10, bold=False, color=None):
            tk.Label(
                parent, text=text,
                bg=self.PANEL,
                fg=color or self.TEXT,
                font=("Segoe UI", size, "bold" if bold else "normal"),
                anchor="w",
            ).pack(fill="x", padx=12, pady=(6, 0))

        lbl(ctrl, "CONTROLS", 9, color=self.SUBTEXT)
        ttk.Separator(ctrl, orient="horizontal").pack(fill="x", padx=12, pady=4)

        lbl(ctrl, "Number of Clusters (k):", 11)
        k_spin = tk.Spinbox(
            ctrl, from_=5, to=25, textvariable=self.optimal_k,
            bg=self.BG, fg=self.ACCENT,
            font=("Consolas", 12), width=6, justify="center",
            insertbackground=self.ACCENT,
        )
        k_spin.pack(padx=24, pady=4, anchor="w")

        def btn(parent, text, cmd, color=None):
            tk.Button(
                parent, text=text, command=cmd,
                bg=color or self.ACCENT, fg=self.BG,
                font=("Segoe UI", 10, "bold"),
                relief="flat", cursor="hand2",
                activebackground=self.TEXT, activeforeground=self.BG,
                padx=10, pady=6,
            ).pack(fill="x", padx=12, pady=4)

        btn(ctrl, "▶  Run Clustering",    self._run_pipeline)
        btn(ctrl, "💾  Export CSV Report", self._export_report, color=self.SUCCESS)
        btn(ctrl, "🔄  Reload Data",       self._load_data, color=self.WARN)

        ttk.Separator(ctrl, orient="horizontal").pack(fill="x", padx=12, pady=8)
        lbl(ctrl, "DATASET SUMMARY", 9, color=self.SUBTEXT)

        self.summary_text = tk.Text(
            ctrl, bg=self.BG, fg=self.TEXT,
            font=("Consolas", 11,"bold"), relief="flat",
            width=28, height=18,
            insertbackground=self.ACCENT,
        )
        self.summary_text.pack(padx=10, pady=4, fill="both", expand=True)

        # ── Right stats cards ─────────────────────────────
        cards_frame = tk.Frame(root, bg=self.BG)
        cards_frame.pack(side="right", fill="both", expand=True,
                         padx=(4, 8), pady=8)

        self.card_vars = {}
        card_defs = [
            ("total_students",  "Total Students",   "#38bdf8"),
            ("total_rooms",     "Exam Rooms",        "#4ade80"),
            ("total_faculty",   "Faculty Members",   "#fbbf24"),
            ("clusters",        "Clusters (k)",      "#a78bfa"),
            ("sessions",        "Exam Sessions",     "#f87171"),
            ("exec_time",       "Exec Time (s)",     "#fb923c"),
        ]

        for i, (key, label, color) in enumerate(card_defs):
            var = tk.StringVar(value="—")
            self.card_vars[key] = var
            card = tk.Frame(cards_frame, bg=self.PANEL,
                            highlightbackground=color,
                            highlightthickness=2)
            card.grid(row=i // 3, column=i % 3,
                      padx=8, pady=8, sticky="nsew")
            tk.Label(card, text=label, bg=self.PANEL, fg=color,
                     font=("Segoe UI", 18, "bold")).pack(pady=(14, 4))
            tk.Label(card, textvariable=var, bg=self.PANEL, fg=self.TEXT,
                     font=("Segoe UI", 28, "bold")).pack(pady=(2, 10))

        for c in range(3):
            cards_frame.columnconfigure(c, weight=1)
        for r in range(2):
            cards_frame.rowconfigure(r, weight=1)

        # Domain distribution bar chart (small)
        self.dist_fig, self.dist_ax = plt.subplots(figsize=(5, 2.6))
        self.dist_fig.patch.set_facecolor(self.BG)
        self.dist_ax.set_facecolor(self.PANEL)
        self.dist_canvas = FigureCanvasTkAgg(self.dist_fig, master=cards_frame)
        self.dist_canvas.get_tk_widget().grid(
            row=2, column=0, columnspan=3,
            padx=8, pady=8, sticky="nsew")
        cards_frame.rowconfigure(2, weight=2)

    # ════════════════════════════════════════════════════════
    #  TAB 2 – SEATING PLAN
    # ════════════════════════════════════════════════════════
    def _build_seating_tab(self):
        root = self.tab_seating

        # Search bar
        search_frame = tk.Frame(root, bg=self.BG)
        search_frame.pack(fill="x", padx=8, pady=(8, 0))
        tk.Label(search_frame, text="🔍 Search roll / domain / room:",
                 bg=self.BG, fg=self.SUBTEXT,
                 font=("Segoe UI", 12)).pack(side="left")
        self.search_var = tk.StringVar()
        self.search_var.trace_add("write", lambda *_: self._filter_seating())
        tk.Entry(search_frame, textvariable=self.search_var,
                 bg=self.PANEL, fg=self.ACCENT,
                 insertbackground=self.ACCENT,
                 font=("Consolas", 13), relief="flat",
                 width=30).pack(side="left", padx=8)

        # Treeview
        cols = ("roll_number", "name", "batch", "domain", "cluster", "session", "room", "seat_number")
        self.seat_tree = self._make_tree(root, cols)

    # ════════════════════════════════════════════════════════
    #  TAB 3 – FACULTY ALLOCATION
    # ════════════════════════════════════════════════════════
    def _build_faculty_tab(self):
        cols = ("session", "room", "student_count", "domains_present",
                "dominant_domain", "assigned_faculty", "faculty_domain")
        self.fac_tree = self._make_tree(self.tab_faculty, cols)

    # ════════════════════════════════════════════════════════
    #  TAB 4 – ANALYTICS CHARTS
    # ════════════════════════════════════════════════════════
    def _build_charts_tab(self):
        root = self.tab_charts
        self.chart_fig, self.chart_axes = plt.subplots(1, 3, figsize=(14, 4))
        self.chart_fig.patch.set_facecolor(self.BG)
        for ax in self.chart_axes:
            ax.set_facecolor(self.PANEL)
        self.chart_canvas = FigureCanvasTkAgg(self.chart_fig, master=root)
        self.chart_canvas.get_tk_widget().pack(fill="both", expand=True,
                                               padx=8, pady=8)

    # ════════════════════════════════════════════════════════
    #  HELPER – Generic styled Treeview with scrollbars
    # ════════════════════════════════════════════════════════
    def _make_tree(self, parent, columns):
        style = ttk.Style()
        style.configure("Custom.Treeview",
                        background=self.PANEL,
                        foreground=self.TEXT,
                        fieldbackground=self.PANEL,
                        rowheight=24,
                        font=("Consolas", 12))
        style.configure("Custom.Treeview.Heading",
                        background=self.ACCENT,
                        foreground=self.BG,
                        font=("Segoe UI", 12, "bold"))
        style.map("Custom.Treeview",
                  background=[("selected", self.ACCENT)],
                  foreground=[("selected", self.BG)])

        frame = tk.Frame(parent, bg=self.BG)
        frame.pack(fill="both", expand=True, padx=8, pady=8)

        tree = ttk.Treeview(frame, columns=columns, show="headings",
                            style="Custom.Treeview")
        for col in columns:
            tree.heading(col, text=col.replace("_", " ").title())
            tree.column(col, width=140, anchor="center")

        vsb = ttk.Scrollbar(frame, orient="vertical",   command=tree.yview)
        hsb = ttk.Scrollbar(frame, orient="horizontal", command=tree.xview)
        tree.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)

        vsb.grid(row=0, column=1, sticky="ns")
        hsb.grid(row=1, column=0, sticky="ew")
        tree.grid(row=0, column=0, sticky="nsew")
        frame.rowconfigure(0, weight=1)
        frame.columnconfigure(0, weight=1)

        return tree

    # ════════════════════════════════════════════════════════
    #  PIPELINE ACTIONS
    # ════════════════════════════════════════════════════════

    def _load_data(self):
        """Load / regenerate all synthetic datasets."""
        self.status_var.set("Loading data…")
        self.update_idletasks()
        self.student_df = generate_student_data()
        self.room_df    = generate_room_data()
        self.faculty_df = generate_faculty_data()

        # Update summary text
        domain_counts = self.student_df["domain"].value_counts()
        batch_counts  = self.student_df["batch"].value_counts().sort_index()
        summary = (
            f"Students : {len(self.student_df)}\n"
            f"Rooms    : {len(self.room_df)}\n"
            f"Faculty  : {len(self.faculty_df)}\n\n"
            "── By Domain ──\n"
        )
        for d, c in domain_counts.items():
            summary += f"  {d[:20]:<22} {c}\n"
        summary += "\n── By Batch ──\n"
        for b, c in batch_counts.items():
            summary += f"  Batch {b}   {c}\n"

        self.summary_text.config(state="normal")
        self.summary_text.delete("1.0", "end")
        self.summary_text.insert("end", summary)
        self.summary_text.config(state="disabled")

        # Dashboard cards
        self.card_vars["total_students"].set(str(len(self.student_df)))
        self.card_vars["total_rooms"].set(str(len(self.room_df)))
        self.card_vars["total_faculty"].set(str(len(self.faculty_df)))

        self._plot_domain_dist()
        self.status_var.set(f"Data loaded – {len(self.student_df)} students, "
                            f"{len(self.room_df)} rooms, {len(self.faculty_df)} faculty.")

    def _run_pipeline(self):
        """Execute the full clustering + seating + faculty pipeline."""
        if self.student_df is None:
            messagebox.showwarning("No Data", "Please load data first.")
            return

        self.status_var.set("Preprocessing data…")
        self.update_idletasks()

        t0 = time.perf_counter()

        # Preprocess
        features_scaled, domain_enc, batch_enc, _, _ = preprocess_data(
            self.student_df)

        # Find optimal k if user left default
        self.status_var.set("Finding optimal clusters (elbow method)…")
        self.update_idletasks()
        optimal_k, self.inertias, self.sil_scores = find_optimal_clusters(
            features_scaled, max_k=30)

        # Allow user override
        k = self.optimal_k.get()
        if k != optimal_k:
            self.status_var.set(f"Using user-specified k={k} (auto={optimal_k})")
        else:
            self.optimal_k.set(optimal_k)
            self.status_var.set(f"Optimal k={optimal_k} detected. Clustering…")
        self.update_idletasks()

        # Cluster
        self.student_df = run_kmeans(self.student_df, features_scaled, k)

        # Seating
        self.status_var.set("Generating seating plan…")
        self.update_idletasks()
        self.seating_df = generate_seating_plan(self.student_df, self.room_df)

        # Faculty
        self.status_var.set("Allocating faculty…")
        self.update_idletasks()
        self.allocation_df = allocate_faculty(
            self.seating_df, self.faculty_df, self.room_df)

        elapsed = time.perf_counter() - t0

        # Update cards
        sessions = int(self.seating_df["session"].max())
        self.card_vars["clusters"].set(str(k))
        self.card_vars["sessions"].set(str(sessions))
        self.card_vars["exec_time"].set(f"{elapsed:.3f}")

        # Populate tables
        self._populate_seating_tree(self.seating_df)
        self._populate_faculty_tree(self.allocation_df)

        # Charts
        self._plot_analytics()

        self.status_var.set(
            f"✅ Done in {elapsed:.3f}s  |  k={k}  |  "
            f"sessions={sessions}  |  rooms used="
            f"{self.seating_df['room'].nunique()}"
        )

    # ════════════════════════════════════════════════════════
    #  TABLE POPULATION
    # ════════════════════════════════════════════════════════

    def _populate_seating_tree(self, df: pd.DataFrame):
        """Fill the seating plan Treeview with data."""
        for row in self.seat_tree.get_children():
            self.seat_tree.delete(row)
        for _, r in df.iterrows():
            self.seat_tree.insert("", "end", values=(
                r["roll_number"], r["name"], r["batch"], r["domain"],
                r["cluster"], r["session"], r["room"], r["seat_number"],
            ))

    def _populate_faculty_tree(self, df: pd.DataFrame):
        """Fill the faculty allocation Treeview."""
        for row in self.fac_tree.get_children():
            self.fac_tree.delete(row)
        for _, r in df.iterrows():
            self.fac_tree.insert("", "end", values=(
                r["session"], r["room"], r["student_count"],
                r["domains_present"], r["dominant_domain"],
                r["assigned_faculty"], r["faculty_domain"],
            ))

    def _filter_seating(self):
        """Live-filter the seating Treeview by search string."""
        if self.seating_df is None:
            return
        query = self.search_var.get().lower()
        for row in self.seat_tree.get_children():
            self.seat_tree.delete(row)
        for _, r in self.seating_df.iterrows():
            row_str = " ".join(str(v).lower() for v in r.values)
            if query in row_str:
                self.seat_tree.insert("", "end", values=(
                    r["roll_number"], r["name"], r["batch"], r["domain"],
                    r["cluster"], r["session"], r["room"], r["seat_number"],
                ))

    # ════════════════════════════════════════════════════════
    #  MATPLOTLIB PLOTS
    # ════════════════════════════════════════════════════════

    def _plot_domain_dist(self):
        """Bar chart of student count per domain (dashboard)."""
        ax = self.dist_ax
        ax.clear()
        ax.set_facecolor(self.PANEL)

        counts = self.student_df["domain"].value_counts()
        colors = ["#38bdf8", "#4ade80", "#fbbf24", "#a78bfa", "#f87171"]
        bars = ax.barh(counts.index, counts.values, color=colors[:len(counts)])
        ax.set_title("Students per Domain", color=self.TEXT, fontsize=9, pad=4)
        ax.tick_params(axis="y", colors=self.SUBTEXT, labelsize=13)
        ax.tick_params(axis="x", colors=self.SUBTEXT, labelsize=10)
        ax.spines[:].set_color(self.SUBTEXT)
        for bar, val in zip(bars, counts.values):
            ax.text(val + 10, bar.get_y() + bar.get_height() / 2,
                    str(val), va="center", color=self.TEXT, fontsize=11)
        self.dist_fig.tight_layout(pad=0.5)
        self.dist_canvas.draw()

    def _plot_analytics(self):
        """Elbow curve, silhouette scores, cluster sizes (analytics tab)."""
        axes = self.chart_axes
        for ax in axes:
            ax.clear()
            ax.set_facecolor(self.PANEL)

        k_range = list(range(2, 2 + len(self.inertias)))

        # Elbow curve
        axes[0].plot(k_range, self.inertias, color=self.ACCENT,
                     marker="o", markersize=4, linewidth=1.5)
        axes[0].axvline(self.optimal_k.get(), color=self.WARN,
                        linestyle="--", label=f"k={self.optimal_k.get()}")
        axes[0].set_title("Elbow Method (Inertia)", color=self.TEXT, fontsize=18)
        axes[0].set_xlabel("k", color=self.SUBTEXT, fontsize=14)
        axes[0].tick_params(colors=self.SUBTEXT, labelsize=12)
        axes[0].legend(fontsize=12)
        axes[0].spines[:].set_color(self.SUBTEXT)

        # Silhouette scores
        axes[1].plot(k_range, self.sil_scores, color="#4ade80",
                     marker="s", markersize=4, linewidth=1.5)
        axes[1].set_title("Silhouette Score", color=self.TEXT, fontsize=18, fontweight="bold")
        axes[1].set_xlabel("k", color=self.SUBTEXT, fontsize=14, fontweight="bold")
        axes[1].tick_params(colors=self.SUBTEXT, labelsize=12)
        axes[1].spines[:].set_color(self.SUBTEXT)

        # Cluster size distribution
        cluster_sizes = self.seating_df["cluster"].value_counts().sort_index()
        axes[2].bar(cluster_sizes.index, cluster_sizes.values,
                    color=self.ACCENT, alpha=0.8)
        axes[2].set_title("Students per Cluster", color=self.TEXT, fontsize=18, fontweight="bold")
        axes[2].set_xlabel("Cluster ID", color=self.SUBTEXT, fontsize=14, fontweight="bold")
        axes[2].tick_params(colors=self.SUBTEXT, labelsize=12)
        axes[2].spines[:].set_color(self.SUBTEXT)

        for ax in axes:
            ax.set_facecolor(self.PANEL)
            ax.figure.patch.set_facecolor(self.BG)

        self.chart_fig.tight_layout(pad=1.0)
        self.chart_canvas.draw()

    # ════════════════════════════════════════════════════════
    #  EXPORT
    # ════════════════════════════════════════════════════════

    def _export_report(self):
        """Save seating + faculty report to a user-selected CSV file."""
        if self.seating_df is None or self.allocation_df is None:
            messagebox.showwarning("No Results",
                                   "Run clustering first before exporting.")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
            title="Save Exam Report",
        )
        if path:
            generate_report(self.seating_df, self.allocation_df, path)
            messagebox.showinfo("Exported",
                                f"Report saved to:\n{path}")
            self.status_var.set(f"Report exported → {path}")


# ═══════════════════════════════════════════════════════════
#  ENTRY POINT
# ═══════════════════════════════════════════════════════════

if __name__ == "__main__":
    app = ExamManagementApp()
    app.mainloop()