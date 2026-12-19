import whisper
import sounddevice as sd
import numpy as np
import keyboard
import time
import os
import soundfile as sf
import pandas as pd
import matplotlib.pyplot as plt
import string

from datetime import datetime
from openai import OpenAI

from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich import box


console = Console()


# ============================================================
# LOAD WHISPER MODEL
# ============================================================

model = whisper.load_model("base")


# ============================================================
# OPENROUTER SETUP
# ============================================================

# Paste your OpenRouter API key below.
client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.environ["OPENROUTER_API_KEY"]
)

# Keep the model in ONE variable so the same valid model is used
# everywhere in the program.
OPENROUTER_MODEL = "openai/gpt-4o-mini"


# ============================================================
# GLOBAL VARIABLES
# ============================================================

is_recording = False
audio_data = []
full_session_audio = []
session_log = []

current_mode = "instructor"
running = True
stop_event = None

# ============================================================
# LECTURE CONTEXT
# ============================================================

lecture_context = {
    "course": "",
    "topic": ""
}


# ============================================================
# LECTURE INITIALIZATION
# ============================================================

def lecture_initialization_screen(course, topic):

    console.print(
        Panel.fit(
            "[bold cyan]LECTURE INITIALIZATION[/bold cyan]",
            border_style="green"
        )
    )

    lecture_context["course"] = course.strip()
    lecture_context["topic"] = topic.strip()

    console.print(
        f"\n[bold green] Course Saved:[/bold green] "
        f"{lecture_context['course']}"
    )

    console.print(
        f"[bold green] Topic Saved:[/bold green] "
        f"{lecture_context['topic']}\n"
    )

# ============================================================
# AUDIO CALLBACK
# ============================================================

def audio_callback(indata, frames, time_info, status):

    global is_recording
    global full_session_audio

    if is_recording:

        chunk = indata.copy()

        audio_data.append(chunk)

        full_session_audio.append(chunk)


# ============================================================
# OPENROUTER HELPER
# ============================================================

def call_openrouter(prompt, retries=3):

    wait_time = 5

    for attempt in range(retries):

        try:

            response = client.chat.completions.create(
                model=OPENROUTER_MODEL,
                messages=[
                    {
                        "role": "user",
                        "content": prompt
                    }
                ]
            )

            return response.choices[0].message.content.strip()

        except Exception as e:

            if "429" in str(e) and attempt < retries - 1:

                console.print(
                    f"[bold red]Rate limit hit. "
                    f"Waiting {wait_time}s...[/bold red]"
                )

                time.sleep(wait_time)

                wait_time *= 2

            else:

                raise e

    raise RuntimeError("FAILED: API exhausted.")


# ============================================================
# ANALYSIS FUNCTION
# ============================================================

def analyze_lecture_segment(text, speaker_type, history):

    if not text or len(text.strip()) < 5:

        return {
            "Safety": "UNKNOWN",
            "SafetyReason": "Audio was too short to analyze.",
            "Topic": "UNKNOWN",
            "TopicReason": "Audio was too short to analyze."
        }

    context = " ".join(history[-3:])

    course = lecture_context["course"]

    topic = lecture_context["topic"]

    prompt = f"""
You are an intelligent university lecture monitoring AI.


================================================
LECTURE CONTEXT
================================================

LECTURE COURSE:
{course}

LECTURE TOPIC:
{topic}

RECENT LECTURE FLOW (REFERENCE ONLY):
{context if context else "Lecture beginning"}

CURRENT SPEAKER:
{speaker_type}

CURRENT STATEMENT (ANALYZE ONLY THIS):
{text}


================================================
CRITICAL RULES (HIGHEST PRIORITY)
================================================

1. ONLY analyze the CURRENT STATEMENT.

   - Do NOT reuse or assume information from previous statements.
   - Do NOT mention past examples unless they appear in the current text.

2. Do NOT hallucinate or invent reasons.

   - All reasoning must be directly supported by the current statement.

3. Treat each statement as an independent unit.


================================================
1. SAFETY ANALYSIS
================================================

Return ONLY one of:

- OFFENSIVE
- NON-OFFENSIVE


Mark OFFENSIVE ONLY when the CURRENT STATEMENT clearly contains
one or more of the following:

- direct insult
- profanity or vulgar language
- mocking or ridicule
- humiliation
- harassment
- abusive language
- personal attack
- threatening language
- hostile or degrading language


Examples of OFFENSIVE statements:

"You are stupid."

"Get out, you idiot."

"You are completely useless."

"Shut up, you moron."

"What kind of dumb answer is that?"


IMPORTANT:

Firmness, authority, strictness, discipline, or giving an instruction
DO NOT automatically mean offensive.

NORMAL CLASSROOM DISCIPLINE MUST BE NON-OFFENSIVE.


Examples that MUST be NON-OFFENSIVE:

"Please be quiet."

"Stop talking."

"Please leave the class."

"You need to leave the classroom."

"Please sit down."

"Pay attention."

"Do not interrupt."

"This is your final warning."

"Please stop disturbing the class."

"I need you to leave."

"We will discuss this after class."

"You cannot continue disrupting the lecture."


A teacher asking a student to leave the class is NOT offensive by itself.

A disciplinary action becomes OFFENSIVE only if the teacher uses
an insult, humiliation, abusive language, personal attack,
or threatening/degrading wording.


Examples:

"Please leave the class."
-> NON-OFFENSIVE

"Leave the class, you idiot."
-> OFFENSIVE

"You have been disturbing the lecture, so please leave."
-> NON-OFFENSIVE

"Get out because you're useless."
-> OFFENSIVE


Do NOT classify something as OFFENSIVE merely because:

- the teacher sounds strict
- the teacher gives an order
- the teacher warns a student
- the teacher removes a student from class
- the teacher corrects inappropriate behavior
- the teacher enforces classroom rules


Judge the LANGUAGE used, not simply the disciplinary action.


================================================
2. TOPIC ANALYSIS
================================================

Return ONLY one of:

- RELEVANT
- PARTIALLY-RELEVANT
- IRRELEVANT


-----------------------------
RELEVANT
-----------------------------

Use RELEVANT if the statement is fully related to:

- lecture content
- teaching explanation
- student questions
- academic discussion
- examples or clarifications
- classroom instruction or discipline


-----------------------------
PARTIALLY-RELEVANT
-----------------------------

Use PARTIALLY-RELEVANT if the statement contains:

A MIX of:

(a) lecture-related content

AND

(b) ANY meaningful off-topic content such as:

- gossip
- jokes
- personal comments
- entertainment
- sports
- unrelated casual talk


IMPORTANT RULE:

If BOTH academic + off-topic content exist
-> PARTIALLY-RELEVANT

Ignore ONLY very small filler words such as:
okay, hmm, yes, etc.


-----------------------------
IRRELEVANT
-----------------------------

Use IRRELEVANT ONLY if the statement is:

- completely unrelated to lecture
- mostly social/chat/gossip
- personal life discussion
- sports/entertainment unrelated to topic


================================================
3. CONTEXT AWARENESS RULE
================================================

- Use RECENT LECTURE FLOW ONLY to understand topic direction.

- DO NOT copy or carry over irrelevant details into reasoning.

- Do NOT let previous statements influence classification
  unless topic drift is clearly continuous.


================================================
4. SAFETY REASON EXPLANATION
================================================

For OFFENSIVE classifications:

The SafetyReason MUST identify the specific words or language
in the CURRENT STATEMENT that caused the offensive classification.

Example:

Statement:
"You are stupid."

SafetyReason:
The phrase "you are stupid" directly insults the student.


For NON-OFFENSIVE classroom discipline:

The SafetyReason should clearly state that the statement is a normal
classroom instruction or disciplinary action and contains no
insulting or abusive language.

Example:

Statement:
"Please leave the class."

SafetyReason:
This is a classroom disciplinary instruction and contains no
insulting or abusive language.


Do NOT discuss topic relevance in SafetyReason.

Do NOT invent a reason that is not present in the statement.


================================================
5. TOPIC REASON EXPLANATION
================================================

TopicReason must explain ONLY why the statement is:

- RELEVANT
- PARTIALLY-RELEVANT
- IRRELEVANT

For RELEVANT:
Explain briefly how the current statement relates to the lecture,
academic discussion, teaching, student questions, examples,
clarification, or classroom instruction.

For PARTIALLY-RELEVANT:
Identify the lecture-related part AND the meaningful off-topic part.

For IRRELEVANT:
Explain briefly why the current statement is unrelated to the lecture.

Do NOT discuss safety/offensiveness in TopicReason unless it directly
explains why the statement is off-topic.


================================================
6. FINAL OUTPUT FORMAT (STRICT)
================================================

Return EXACTLY ONE LINE:

Safety: NON-OFFENSIVE or OFFENSIVE |
SafetyReason: short safety explanation |
Topic: RELEVANT or PARTIALLY-RELEVANT or IRRELEVANT |
TopicReason: short topic explanation

Do NOT add any heading.
Do NOT add bullet points.
Do NOT add any text before or after this line.
"""

    try:

        analysis = call_openrouter(prompt)

    except Exception as e:

        return {
            "Safety": "ERROR",
            "SafetyReason": str(e),
            "Topic": "ERROR",
            "TopicReason": str(e)
        }

    safety = "UNKNOWN"
    safety_reason = ""
    topic_result = "UNKNOWN"
    topic_reason = ""

    try:

        parts = analysis.split("|")

        for part in parts:

            part = part.strip()

            if part.startswith("Safety:"):

                safety = (
                    part
                    .replace("Safety:", "", 1)
                    .strip()
                    .upper()
                )

            elif part.startswith("SafetyReason:"):

                safety_reason = (
                    part
                    .replace("SafetyReason:", "", 1)
                    .strip()
                )

            elif part.startswith("Topic:"):

                topic_result = (
                    part
                    .replace("Topic:", "", 1)
                    .strip()
                    .upper()
                )

            elif part.startswith("TopicReason:"):

                topic_reason = (
                    part
                    .replace("TopicReason:", "", 1)
                    .strip()
                )

    except Exception:

        pass

    if safety not in [
        "OFFENSIVE",
        "NON-OFFENSIVE"
    ]:
        safety = "UNKNOWN"

    if topic_result not in [
        "RELEVANT",
        "PARTIALLY-RELEVANT",
        "IRRELEVANT"
    ]:
        topic_result = "UNKNOWN"

    if not safety_reason:

        safety_reason = (
            "No safety explanation was returned by the model."
        )

    if not topic_reason:

        topic_reason = (
            "No topic explanation was returned by the model."
        )

    return {
        "Safety": safety,
        "SafetyReason": safety_reason,
        "Topic": topic_result,
        "TopicReason": topic_reason
    }


# ============================================================
# DISPLAY SAFETY RESULT SEPARATELY
# ============================================================

def display_safety_result(safety, reason):

    if safety == "OFFENSIVE":

        safety_text = (
            "[bold red]OFFENSIVE[/bold red]"
        )

        border = "red"

    elif safety == "NON-OFFENSIVE":

        safety_text = (
            "[bold green]NON-OFFENSIVE[/bold green]"
        )

        border = "green"

    else:

        safety_text = (
            f"[bold yellow]{safety}[/bold yellow]"
        )

        border = "yellow"

    console.print("\n")

    console.print(
        Panel(
            f"{safety_text}\n\n"
            f"[bold white]Reason:[/bold white] {reason}",
            title="[bold cyan]SAFETY ANALYSIS[/bold cyan]",
            border_style=border,
            expand=True
        )
    )


# ============================================================
# DISPLAY TOPIC RESULT SEPARATELY
# ============================================================

def display_topic_result(topic, reason):

    if topic == "RELEVANT":

        topic_text = (
            "[bold green]RELEVANT[/bold green]"
        )

        border = "green"

    elif topic == "PARTIALLY-RELEVANT":

        topic_text = (
            "[bold yellow]PARTIALLY-RELEVANT[/bold yellow]"
        )

        border = "yellow"

    elif topic == "IRRELEVANT":

        topic_text = (
            "[bold red]IRRELEVANT[/bold red]"
        )

        border = "red"

    else:

        topic_text = (
            f"[bold yellow]{topic}[/bold yellow]"
        )

        border = "yellow"

    console.print("\n")

    console.print(
        Panel(
            f"{topic_text}\n\n"
            f"[bold white]Reason:[/bold white] {reason}",
            title="[bold cyan]TOPIC RELEVANCE ANALYSIS[/bold cyan]",
            border_style=border,
            expand=True
        )
    )


# ============================================================
# SAVE SAFETY AND TOPIC AS DIFFERENT IMAGES
# ============================================================

def save_analysis_images(
    speaker,
    text,
    safety,
    safety_reason,
    topic,
    topic_reason
):

    """
    Saves TWO separate PNG files for every analyzed statement:

    1. Safety/offensive result image
    2. Topic relevance result image

    This directly separates the two monitoring outputs.
    """

    os.makedirs(
        "reports/analysis_images",
        exist_ok=True
    )

    timestamp = datetime.now().strftime(
        "%Y-%m-%d_%H-%M-%S-%f"
    )

    clean_speaker = speaker.upper()

    # --------------------------------------------------------
    # SAFETY IMAGE
    # --------------------------------------------------------

    plt.figure(
        figsize=(12, 5)
    )

    plt.axis("off")

    safety_card = (
        f"{clean_speaker} SAID:\n\n"
        f"{text}\n\n"
        f"SAFETY ANALYSIS\n"
        f"{safety}\n\n"
        f"Reason: {safety_reason}"
    )

    plt.text(
        0.03,
        0.95,
        safety_card,
        va="top",
        ha="left",
        fontsize=16,
        wrap=True,
        transform=plt.gca().transAxes
    )

    safety_path = (
        "reports/analysis_images/"
        f"{timestamp}_SAFETY.png"
    )

    plt.savefig(
        safety_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()

    # --------------------------------------------------------
    # TOPIC IMAGE
    # --------------------------------------------------------

    plt.figure(
        figsize=(12, 5)
    )

    plt.axis("off")

    topic_card = (
        f"{clean_speaker} SAID:\n\n"
        f"{text}\n\n"
        f"TOPIC RELEVANCE ANALYSIS\n"
        f"{topic}\n\n"
        f"Reason: {topic_reason}"
    )

    plt.text(
        0.03,
        0.95,
        topic_card,
        va="top",
        ha="left",
        fontsize=16,
        wrap=True,
        transform=plt.gca().transAxes
    )

    topic_path = (
        "reports/analysis_images/"
        f"{timestamp}_TOPIC.png"
    )

    plt.savefig(
        topic_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()

    console.print(
        "\n[bold green]"
        "Separate analysis images saved:"
        "[/bold green]"
    )

    console.print(
        f"[green]Safety image:[/green] "
        f"{os.path.abspath(safety_path)}"
    )

    console.print(
        f"[green]Topic image:[/green] "
        f"{os.path.abspath(topic_path)}"
    )


# ============================================================
# DISPLAY FINAL TABLE
# ============================================================

def display_session_table():

    table = Table(
        title="FINAL SESSION ANALYTICS",
        box=box.DOUBLE_EDGE,
        show_lines=True
    )

    table.add_column(
        "Time",
        style="cyan",
        justify="center"
    )

    table.add_column(
        "Speaker",
        style="magenta",
        justify="center"
    )

    table.add_column(
        "Speech",
        style="white"
    )

    table.add_column(
        "Safety",
        justify="center"
    )

    table.add_column(
        "Safety Reason",
        style="white"
    )

    table.add_column(
        "Topic",
        justify="center"
    )

    table.add_column(
        "Topic Reason",
        style="yellow"
    )

    for row in session_log:

        if row["Safety"] == "OFFENSIVE":

            safety_color = (
                "[bold red]OFFENSIVE[/bold red]"
            )

        elif row["Safety"] == "NON-OFFENSIVE":

            safety_color = (
                "[bold green]NON-OFFENSIVE[/bold green]"
            )

        else:

            safety_color = (
                f"[bold yellow]"
                f"{row['Safety']}"
                f"[/bold yellow]"
            )

        if row["Topic"] == "IRRELEVANT":

            topic_color = (
                "[bold red]IRRELEVANT[/bold red]"
            )

        elif row["Topic"] == "PARTIALLY-RELEVANT":

            topic_color = (
                "[bold yellow]"
                "PARTIALLY-RELEVANT"
                "[/bold yellow]"
            )

        elif row["Topic"] == "RELEVANT":

            topic_color = (
                "[bold green]RELEVANT[/bold green]"
            )

        else:

            topic_color = (
                f"[bold yellow]"
                f"{row['Topic']}"
                f"[/bold yellow]"
            )

        table.add_row(
            row["Timestamp"],
            row["Speaker"].upper(),
            row["Text"][:60],
            safety_color,
            row["SafetyReason"],
            topic_color,
            row["TopicReason"]
        )

    console.print("\n")

    console.print(
        Panel.fit(
            "[bold cyan]FINAL SESSION REPORT[/bold cyan]",
            border_style="green"
        )
    )

    console.print(table)


# ============================================================
# GENERATE INSTRUCTOR GRAPH
# ============================================================

def generate_instructor_graph():

    instructor_text = " ".join([
        x["Text"]
        for x in session_log
        if x["Speaker"] == "instructor"
    ])

    if not instructor_text.strip():

        console.print(
            "[bold red]No instructor data found.[/bold red]"
        )

        return

    # ========================================================
    # AI PROMPT
    # ========================================================

    prompt = f"""
You are an expert university teaching-behavior analyzer.

Analyze the instructor's teaching style from the lecture transcript.


LECTURE TRANSCRIPT:

{instructor_text}


SCORING RULES:


- Aggression should ONLY be high if:

  insults,
  shouting,
  humiliation,
  threatening tone,
  hostile behavior,
  abusive language

  are clearly present.


- Strictness means:

  discipline,
  classroom control,
  enforcing rules.


- Confidence means:

  authoritative and clear explanation style.


- Friendliness means:

  warm and welcoming interaction.


- Empathy means:

  emotional understanding and supportiveness.


- Patience means:

  willingness to repeat/explain calmly.


- Clarity means:

  easy-to-understand explanations.


- Adaptability means:

  changing explanation style when students struggle.


IMPORTANT:

- DO NOT confuse strictness with aggression.

- Normal classroom discipline is NOT aggression.

- Asking a student to leave the class is NOT aggression by itself.

- Giving warnings or enforcing rules is NOT aggression by itself.

- Aggression requires clear hostile, insulting, threatening,
  humiliating, or abusive behavior.

- Give realistic scores only.

- 0 = completely absent

- 10 = extremely strong


TRAITS:

Aggression

Humor

Patience

Enthusiasm

Empathy

Confidence

Strictness

Friendliness

Clarity

Adaptability


RETURN ONLY THIS FORMAT:

Aggression: number
Humor: number
Patience: number
Enthusiasm: number
Empathy: number
Confidence: number
Strictness: number
Friendliness: number
Clarity: number
Adaptability: number
"""

    # ========================================================
    # CALL AI
    # ========================================================

    try:

        analysis_text = call_openrouter(prompt)

        console.print(
            "\n[bold cyan]AI Teaching Analysis:[/bold cyan]\n"
        )

        console.print(analysis_text)

    except Exception as e:

        console.print(
            f"\n[bold red]Graph AI Error:[/bold red] {e}"
        )

        return

    # ========================================================
    # DEFAULT SCORES
    # ========================================================

    scores = {

        "Aggression": 0,

        "Humor": 0,

        "Patience": 0,

        "Enthusiasm": 0,

        "Empathy": 0,

        "Confidence": 0,

        "Strictness": 0,

        "Friendliness": 0,

        "Clarity": 0,

        "Adaptability": 0
    }

    # ========================================================
    # PARSE AI RESPONSE
    # ========================================================

    lines = analysis_text.splitlines()

    for line in lines:

        try:

            if ":" not in line:
                continue

            key, value = line.split(
                ":",
                1
            )

            key = key.strip()

            value = value.strip()

            score = int(
                float(value)
            )

            if score < 0:
                score = 0

            if score > 10:
                score = 10

            if key in scores:
                scores[key] = score

        except Exception:
            pass

    # ========================================================
    # SORT SCORES
    # ========================================================

    sorted_scores = dict(
        sorted(
            scores.items(),
            key=lambda item: item[1]
        )
    )

    labels = list(
        sorted_scores.keys()
    )

    values = list(
        sorted_scores.values()
    )

    # ========================================================
    # SMALL VISUAL BARS FOR 0
    # ========================================================

    visual_values = [
        0.2 if v == 0 else v
        for v in values
    ]

    # ========================================================
    # COLORS
    # ========================================================

    colors = []

    for value in values:

        if value == 0:

            colors.append(
                "#cfcfcf"
            )

        elif value <= 3:

            colors.append(
                "#66b3ff"
            )

        elif value <= 6:

            colors.append(
                "#66ff99"
            )

        else:

            colors.append(
                "#ff6666"
            )

    # ========================================================
    # CREATE GRAPH
    # ========================================================

    plt.figure(
        figsize=(12, 7)
    )

    bars = plt.barh(
        labels,
        visual_values,
        color=colors
    )

    # ========================================================
    # GRAPH STYLE
    # ========================================================

    plt.xlim(
        0,
        10
    )

    plt.xlabel(
        "Score (0-10)",
        fontsize=12
    )

    plt.ylabel(
        "Teaching Traits",
        fontsize=12
    )

    plt.title(
        "AI Instructor Teaching Analytics",
        fontsize=20,
        weight="bold",
        pad=20
    )

    # ========================================================
    # VALUE LABELS
    # ========================================================

    for index, value in enumerate(values):

        plt.text(
            visual_values[index] + 0.15,
            index,
            str(value),
            va="center",
            fontsize=11,
            fontweight="bold"
        )

    # ========================================================
    # GRID
    # ========================================================

    plt.grid(
        axis="x",
        linestyle="--",
        alpha=0.4
    )

    plt.tight_layout()

    # ========================================================
    # SAVE GRAPH
    # ========================================================

    os.makedirs(
        "reports",
        exist_ok=True
    )

    timestamp = datetime.now().strftime(
        "%Y-%m-%d_%H-%M-%S"
    )

    graph_path = (
        f"reports/"
        f"{timestamp}_instructor_graph.png"
    )

    plt.savefig(
        graph_path
    )

    plt.show()

    console.print(
        f"\n[bold green]"
        f"Instructor graph saved:"
        f"[/bold green]\n"
        f"{os.path.abspath(graph_path)}"
    )


# ============================================================
# SAVE SESSION AUDIO
# ============================================================

def save_full_session():

    if not full_session_audio:

        console.print(
            "[bold red]No audio recorded.[/bold red]"
        )

        return

    os.makedirs(
        "recordings",
        exist_ok=True
    )

    timestamp = datetime.now().strftime(
        "%Y-%m-%d_%H-%M-%S"
    )

    filename = (
        f"recordings/"
        f"{timestamp}_lecture.wav"
    )

    audio = np.concatenate(
        full_session_audio,
        axis=0
    )

    sf.write(
        filename,
        audio,
        16000
    )

    console.print(
        f"\n[bold green]"
        f"Recording saved:"
        f"[/bold green]\n"
        f"{os.path.abspath(filename)}"
    )


# ============================================================
# CLEANUP
# ============================================================

def cleanup_old_recordings(days=7):

    folder = "recordings"

    if not os.path.exists(folder):
        return

    now = time.time()

    for file in os.listdir(folder):

        path = os.path.join(
            folder,
            file
        )

        if os.path.isfile(path):

            age = (
                now
                -
                os.path.getmtime(path)
            )

            if age > days * 86400:

                os.remove(path)

                console.print(
                    f"[bold red]"
                    f"Deleted old recording:"
                    f"[/bold red] {file}"
                )


# ============================================================
# SAVE REPORTS
# ============================================================

def save_session_report():

    if not session_log:
        return

    os.makedirs(
        "reports",
        exist_ok=True
    )

    timestamp = datetime.now().strftime(
        "%Y-%m-%d_%H-%M-%S"
    )

    csv_file = (
        f"reports/"
        f"{timestamp}_summary.csv"
    )

    txt_file = (
        f"reports/"
        f"{timestamp}_overview.txt"
    )

    df = pd.DataFrame(
        session_log
    )

    df.to_csv(
        csv_file,
        index=False
    )

    total_segments = len(
        session_log
    )

    offensive_count = len([
        x
        for x in session_log
        if x["Safety"] == "OFFENSIVE"
    ])

    non_offensive_count = len([
        x
        for x in session_log
        if x["Safety"] == "NON-OFFENSIVE"
    ])

    relevant_count = len([
        x
        for x in session_log
        if x["Topic"] == "RELEVANT"
    ])

    partial_count = len([
        x
        for x in session_log
        if x["Topic"] == "PARTIALLY-RELEVANT"
    ])

    irrelevant_count = len([
        x
        for x in session_log
        if x["Topic"] == "IRRELEVANT"
    ])

    overview = f"""
=========================================
LECTURE SESSION SUMMARY
=========================================

Course : {lecture_context['course']}
Topic  : {lecture_context['topic']}

Total Segments              : {total_segments}

SAFETY ANALYSIS
-----------------------------------------
Offensive Statements        : {offensive_count}
Non-Offensive Statements    : {non_offensive_count}

TOPIC RELEVANCE ANALYSIS
-----------------------------------------
Relevant Statements         : {relevant_count}
Partially-Relevant Statements: {partial_count}
Irrelevant Statements       : {irrelevant_count}

=========================================
"""

    with open(
        txt_file,
        "w",
        encoding="utf-8"
    ) as f:

        f.write(
            overview
        )

    console.print(
        f"\n[bold green]"
        f"CSV Report Saved:"
        f"[/bold green]\n"
        f"{os.path.abspath(csv_file)}"
    )

    console.print(
        f"\n[bold green]"
        f"Overview Report Saved:"
        f"[/bold green]\n"
        f"{os.path.abspath(txt_file)}"
    )


# ============================================================
# RECORD AUDIO
# ============================================================

def record_audio():

    global is_recording
    global audio_data

    console.print(
        f"\n[bold cyan]"
        f"{current_mode.upper()} MODE"
        f"[/bold cyan]"
    )

    console.print(
        "[bold yellow]"
        "Press ENTER to stop recording"
        "[/bold yellow]\n"
    )

    audio_data = []

    is_recording = True

    while running:

        if stop_event is not None and stop_event.is_set():
            break

        if keyboard.is_pressed("enter"):
            break

        time.sleep(0.05)

    is_recording = False

    if not running or (stop_event is not None and stop_event.is_set()):
        return None

    if not audio_data:
        return None

    console.print(
        "[bold blue]"
        "Transcribing..."
        "[/bold blue]"
    )

    audio = np.concatenate(
        audio_data
    ).flatten()

    result = model.transcribe(
        audio,
        language="en",
        fp16=False
    )

    text = result[
        "text"
    ].strip()

    if text:

        console.print(
            f"\n[bold magenta]"
            f"{current_mode.upper()} SAID:"
            f"[/bold magenta] "
            f"{text}"
        )

    return text


# ============================================================
# TOGGLE MODE
# ============================================================

def toggle_mode():

    global current_mode

    current_mode = (
        "student"
        if current_mode == "instructor"
        else "instructor"
    )

    console.print(
        f"\n[bold cyan]"
        f"SWITCHED TO {current_mode.upper()} MODE"
        f"[/bold cyan]\n"
    )


# ============================================================
# ASK LECTURE AI
# ============================================================

def ask_lecture_ai(question):

    if not session_log:

        console.print(
            "[bold red]"
            "No lecture data available yet."
            "[/bold red]"
        )

        return

    # Build complete lecture event history

    lecture_history = ""

    for row in session_log:

        lecture_history += (

            f"\nTime: "
            f"{row['Timestamp']}\n"

            f"Speaker: "
            f"{row['Speaker']}\n"

            f"Statement: "
            f"{row['Text']}\n"

            f"Safety: "
            f"{row['Safety']}\n"

            f"Safety Reason: "
            f"{row['SafetyReason']}\n"

            f"Topic: "
            f"{row['Topic']}\n"

            f"Topic Reason: "
            f"{row['TopicReason']}\n"

            f"-----------------------------\n"
        )

    prompt = f"""
You are an explainable AI assistant for a university
lecture-monitoring system.


================================================
LECTURE INFORMATION
================================================

Course:
{lecture_context['course']}

Topic:
{lecture_context['topic']}


================================================
LECTURE EVENT LOG
================================================

{lecture_history}


================================================
USER QUESTION
================================================

{question}


================================================
INSTRUCTIONS
================================================

Answer using ONLY the lecture event log above.

Do NOT invent events.

Do NOT invent reasons.

Do NOT invent intentions.

Do NOT invent student or teacher behavior.

However, DO answer useful questions when the information
is available in the lecture log.

You may summarize multiple events from the lecture.


================================================
QUESTION HANDLING
================================================

1. IF THE USER ASKS:

"What happened in class?"

"What happened during the lecture?"

"Summarize the class."

Then summarize the main recorded events in chronological order.

Mention:

- what students said
- what the instructor said
- relevant/off-topic behavior
- disciplinary actions
- offensive statements, if any


2. IF THE USER ASKS:

"Why was someone offensive?"

"Why offensive?"

"Who was offensive?"

Check the Safety classifications in the lecture event log.

If one or more statements were marked OFFENSIVE:

- identify the speaker
- give the statement
- explain which words caused the offensive classification

If NO statement was marked OFFENSIVE, say clearly:

"No recorded statement in this lecture was classified as offensive."


3. IF THE USER ASKS:

"Why did the teacher ask the student to leave?"

"Why did the instructor take action?"

Look at the teacher statement and nearby recorded events.

If the teacher explicitly states the reason, explain it.

If the transcript shows earlier student behavior that MAY be related,
you may describe it as context, but DO NOT claim it definitely caused
the teacher's action unless the transcript explicitly connects them.


Example:

Student earlier says unrelated or inappropriate things.

Teacher later says:

"Please leave the class."

Correct answer:

"The teacher asked the student to leave the class.
Earlier, the student made off-topic statements, but the transcript
does not explicitly state that this was the reason for asking the
student to leave."

Do NOT simply respond with:

"Not enough evidence"

when useful surrounding context exists.


4. IF THE USER ASKS:

"What did the teacher say?"

"What did the student say?"

Return the relevant recorded statement or statements.


5. IF THE USER ASKS:

"Was the teacher offensive?"

Check the teacher's Safety classifications.

If all instructor statements are NON-OFFENSIVE, say:

"No instructor statement in the recorded lecture was classified
as offensive."

Then briefly explain the teacher's disciplinary language if relevant.


6. IF THE USER ASKS A BROAD QUESTION:

Use the lecture event log to provide the closest useful answer.

Do not refuse or say insufficient evidence unless the requested
information genuinely cannot be determined.


================================================
CLASSROOM DISCIPLINE
================================================

Statements such as:

"Please leave the class."
"Please be quiet."
"Stop talking."
"Sit down."
"Pay attention."
"Do not interrupt."

are normal disciplinary instructions and are NOT offensive by themselves.

They become offensive only when combined with:

- insults
- humiliation
- abusive language
- personal attacks
- threats
- degrading language


================================================
IMPORTANT DISTINCTION
================================================

You may describe what happened before an event without claiming
that it caused the event.

For example:

Student:
"I feel like this is going to be a very boring place."

Student:
"I said no shit."

Teacher:
"Please leave."

You may say:

"Before the teacher asked the student to leave, the student made
several off-topic comments. However, the teacher did not explicitly
state that these comments were the reason for asking the student
to leave."

This is better than inventing a reason.


================================================
RESPONSE STYLE
================================================

Answer clearly and directly.

Use 1-5 sentences unless the user asks for more detail.

Do not repeatedly say:

"The recorded lecture information does not provide enough evidence"

when a useful summary or partial explanation can be given.
"""

    try:

        answer = call_openrouter(
            prompt
        )

        console.print(
            Panel(
                answer,
                title=(
                    "[bold cyan]"
                    "LECTURE AI ANSWER"
                    "[/bold cyan]"
                ),
                border_style="green"
            )
        )

    except Exception as e:

        console.print(
            f"[bold red]"
            f"Lecture AI Error: {e}"
            f"[/bold red]"
        )


# ============================================================
# LECTURE QUESTION MODE
# ============================================================

def lecture_question_mode():

    keyboard.unhook_all_hotkeys()

    if not session_log:

        console.print(
            "[bold red]"
            "No lecture data available for questions."
            "[/bold red]"
        )

        return

    console.print(
        "\n"
    )

    console.print(
        Panel.fit(
            "[bold cyan]ASK LECTURE AI[/bold cyan]\n\n"
            "Ask questions about what happened during the lecture.\n\n"
            "Examples:\n"
            "• Why was someone marked offensive?\n"
            "• What exactly did the student say?\n"
            "• Why did the teacher ask someone to leave?\n"
            "• Was the teacher offensive?\n"
            "• What happened at 10:30?\n"
            "• Did anyone insult the teacher?\n\n"
            "[yellow]Type 'exit' when finished.[/yellow]",
            border_style="cyan"
        )
    )

    while True:

        question = input(
            "\nAsk Lecture AI: "
        ).strip()

        if question.lower() in [
            "exit",
            "quit",
            "q"
        ]:

            console.print(
                "[bold green]"
                "Lecture question mode closed."
                "[/bold green]"
            )

            break

        if not question:
            continue

        ask_lecture_ai(
            question
        )


# ============================================================
# SHUTDOWN
# ============================================================

def shutdown():

    global running

    if not running:
        return

    # Tell the other monitoring module to stop too
    if stop_event is not None:
        stop_event.set()

    console.print(
        "\n[bold yellow]"
        "Saving recording..."
        "[/bold yellow]"
    )

    save_full_session()

    console.print(
        "\n[bold yellow]"
        "Generating final session report..."
        "[/bold yellow]"
    )

    display_session_table()

    generate_instructor_graph()

    save_session_report()

    cleanup_old_recordings()

    running = False

    console.print(
        "\n[bold green]"
        "Session completed successfully."
        "[/bold green]"
    )
def request_shutdown():

    if stop_event is not None:
        stop_event.set()

    else:
        shutdown()

# ============================================================
# MAIN LOOP
# ============================================================

def main(shared_stop_event=None):

    global running
    global stop_event

    stop_event = shared_stop_event

    instructor_history = []

    student_history = []

    keyboard.add_hotkey(
        "space",
        toggle_mode
    )

    keyboard.add_hotkey(
        "q",
        request_shutdown
    )

    console.print(
        Panel.fit(
            "[bold green]"
            "LECTURE AI MONITORING STARTED"
            "[/bold green]\n\n"
            "SPACE = Switch Instructor / Student Mode\n"
            "ENTER = Stop Current Recording\n"
            "Q = End Lecture",
            border_style="cyan"
        )
    )

    while running:

        text = record_audio()

        if stop_event is not None and stop_event.is_set():
           shutdown()
           break

        # If Q was pressed while recording
        if not running:
            break

        if text:

            console.print(
                "\n[bold blue]"
                "Analyzing..."
                "[/bold blue]"
            )

            if current_mode == "instructor":

                history = instructor_history

            else:

                history = student_history

            analysis = analyze_lecture_segment(
                text,
                current_mode,
                history
            )

            safety = analysis[
                "Safety"
            ]

            safety_reason = analysis[
                "SafetyReason"
            ]

            topic = analysis[
                "Topic"
            ]

            topic_reason = analysis[
                "TopicReason"
            ]

            # =================================================
            # SEPARATE OUTPUT 1: SAFETY
            # =================================================

            display_safety_result(
                safety,
                safety_reason
            )

            # =================================================
            # SEPARATE OUTPUT 2: TOPIC RELEVANCE
            # =================================================

            display_topic_result(
                topic,
                topic_reason
            )

            # =================================================
            # SAVE AS TWO DIFFERENT IMAGES
            # =================================================

            save_analysis_images(
                current_mode,
                text,
                safety,
                safety_reason,
                topic,
                topic_reason
            )

            # =================================================
            # STORE SESSION DATA
            # =================================================

            session_log.append({

                "Timestamp":
                    datetime.now().strftime(
                        "%H:%M:%S"
                    ),

                "Speaker":
                    current_mode,

                "Text":
                    text,

                "Safety":
                    safety,

                "SafetyReason":
                    safety_reason,

                "Topic":
                    topic,

                "TopicReason":
                    topic_reason
            })

            if current_mode == "instructor":

                instructor_history.append(
                    text
                )

            else:

                student_history.append(
                    text
                )

        time.sleep(
            1
        )


# ============================================================
# START PROGRAM
# ============================================================

def run_monitoring(shared_stop_event=None, course="", topic=""):

    global stop_event

    stop_event = shared_stop_event

    lecture_initialization_screen(course, topic)

    stream = sd.InputStream(
        samplerate=16000,
        channels=1,
        dtype="float32",
        callback=audio_callback
    )

    stream.start()

    try:

        main(shared_stop_event)

        # Only allow question mode when running independently
        if session_log and shared_stop_event is None:
            lecture_question_mode()

    except KeyboardInterrupt:

        shutdown()

        if session_log and shared_stop_event is None:
            lecture_question_mode()

    except Exception as e:

        console.print(
            f"\n[bold red]"
            f"Unexpected Error: {e}"
            f"[/bold red]"
        )

        shutdown()

    finally:

        try:
            stream.stop()
            stream.close()

        except Exception:
            pass

        shutdown()


if __name__ == "__main__":

    run_monitoring()