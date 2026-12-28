# Yukmo CSDGT Slim (Corydoras Synthetic Dataset Generation Tool)
# Copyright (c) 2026 Kype720184, Yukmo Software
# Artificial Intelligence models have been used to assist the making of this program, but not used to replace human effort.
# SPDX-License-Identifier: AGPL-3.0-or-later
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License version 3.
# See the LICENSE file for more information.

import json
import os
import signal
import sys
import random

from openai import OpenAI

VERSION = "0.0.9 Alpha Slim"

# Models that rejected temperature with a 400 are remembered here, so later
# calls skip it instead of failing again.
no_temperature_models = set()


def content_to_text(content):
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
                parts.append(part.get("text", ""))
        return "".join(parts)
    return content or ""


def extract_json(text):
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        return text[start:end + 1]
    return text


def chat_with_retry(chat_client, **kwargs):
    model = kwargs.get("model")
    if model in no_temperature_models and "temperature" in kwargs:
        kwargs = {k: v for k, v in kwargs.items() if k != "temperature"}
    try:
        return chat_client.chat.completions.create(**kwargs)
    except Exception as problem:
        text = str(problem).lower()
        if ("temperature" in text or "reasoning_effort" in text) and "temperature" in kwargs:
            no_temperature_models.add(model)
            kwargs = {k: v for k, v in kwargs.items() if k != "temperature"}
            return chat_client.chat.completions.create(**kwargs)
        raise


def _sigint_handler(signum, frame):
    print()
    print("Interrupted. Goodbye.")
    sys.exit(0)


signal.signal(signal.SIGINT, _sigint_handler)

# Question forms, rotated per example so the surface shape of questions
# varies and not just the topics (audit finding in 0.0.8: one opening style
# covered 14.9% of questions).
question_forms = [
    "a direct technical question beginning with words like How, What, Which, When or Should",
    "a request to review or improve a short piece of writing the asker has drafted",
    "a troubleshooting question that describes a specific symptom and asks for the next step",
    "a request for a plain-English explanation of a technical term or idea",
    "a question asking for a recommendation between two named approaches",
    "a question about a mistake the asker made, asking how to fix it",
    "a question about how to explain a technical idea to a specific non-technical audience",
    "a question about what to include or leave out of one section of a document",
    "a question about how to test whether a piece of writing is understandable",
    "a question about the order in which to do the steps of a task",
]

# Settings (personas), rotated per example with a per-setting cap.
settings_list = [
    "a community radio station", "a repair cafe", "an allotment association",
    "a village library", "a school code club", "a Scout group",
    "a canal boat owners club", "a residents association", "a cricket club",
    "a seafront chip shop", "a beach clean-up group", "a small town museum",
    "a community choir", "a charity shop", "a bike repair workshop",
    "a youth club", "a parish council newsletter", "a family bakery",
    "a second-hand bookshop", "a board games club", "a hiking group",
    "a photography club", "a village drama society", "a community orchard",
    "a Men's Shed workshop", "a food bank", "a birdwatching group",
    "a model railway club", "a table tennis club", "a neighbourhood swap shop",
    "a guiding unit", "a brass band", "a community cafe",
    "a leisure centre reception", "a village fete committee",
    "a nature reserve visitor centre", "a toy library", "a ferry volunteer crew",
    "a tool lending library", "a tenants and residents group",
]
settings_used = {}
SETTINGS_CAP_SHARE = 0.03


def pick_setting(eg_num):
    cap = max(1, int(eg_num * SETTINGS_CAP_SHARE))
    for _ in range(20):
        choice = random.choice(settings_list)
        if settings_used.get(choice, 0) < cap:
            settings_used[choice] = settings_used.get(choice, 0) + 1
            return choice
    least = min(settings_list, key=lambda s: settings_used.get(s, 0))
    settings_used[least] = settings_used.get(least, 0) + 1
    return least


# Blocked once per example, then accepted on the retry so the run cannot
# loop: overused openings and the stock answer fragment from the audit.
blocked_openers = (
    "i'm writing", "i am writing", "i help run", "i volunteer at",
    "why does it matter", "how can i turn",
)
blocked_phrases = ("finally ask someone who did not write",)
style_rejects = 0


def style_is_blocked(record):
    q = str(record.get("question", "")).strip().lower()
    a = str(record.get("answer", "")).strip().lower()
    if q.startswith(blocked_openers):
        return True
    for phrase in blocked_phrases:
        if phrase in q or phrase in a:
            return True
    return False


generated_questions = []


print("Yukmo CSDGT " + VERSION + " .")
print("This program is licensed under the GNU Affero General Public License version 3.")
print("Slim version: convenience menu, web search, raw replies and the editor are not included.")
print()
print("Section 1: Setup ---")
print()
print("*[1/4] Base URL:")
base_url = input().strip()

print("*[2/4] API Key:")
api_key = input().strip()

print("*[3/4] Model Name: ")
model = input().strip()

temp = 0.65
print("[4/4] Temperature set to 0.65")

print("Web search is skipped in the slim version.")
print("Raw replies are not shown in the slim version.")
print("A resource folder is a folder of .txt and .md files the model can read for information.")
print("Resource folder path (leave blank for none):")
resource_folder = input().strip()

print()
print("Section 2: Dataset Preferences ---")
print()
print("*[1/3] Dataset Topic(s):")
topic = input().strip()
print("*[2/3] Number of examples:")
while True:
    try:
        eg_num = int(input())
        break
    except ValueError:
        print("Please enter a whole number:")
print("*[3/3] Output file:")
filename = input() or "custom_dataset.jsonl"

print()
print("Questions asked, let's get on with it.")
print()
print("Let's do it!")

resource_text = ""
if resource_folder != "":
    try:
        for file_name in sorted(os.listdir(resource_folder)):
            if file_name.endswith(".txt") or file_name.endswith(".md"):
                full_path = os.path.join(resource_folder, file_name)
                file_contents = open(full_path, "r", encoding="utf-8").read()
                if len(file_contents) > 1200:
                    file_contents = file_contents[:1200] + "\n... (file cut short)"
                resource_text = resource_text + "File: " + file_name + "\n"
                resource_text = resource_text + file_contents + "\n\n"
        print("Read " + str(resource_text.count("File: ")) + " file(s) from the folder.")
    except Exception:
        print("Could not read the folder. Continuing without resource files.")
        resource_text = ""

instructions = (
    "You generate training examples. Reply with JSON only, using the keys 'question' and 'answer'. "
    "Do not repeat or duplicate similar or exact examples. "
    "Vary the sentence structure and opening of every question; never reuse the same opening phrase or the same stock sentences in answers. "
    "Never invent specific commands, file names, timeout values, menu labels or product behaviour that is not in the material you were given. "
    "When such a detail is needed, write it as a placeholder in angle brackets (for example <your-router-admin-address>) or say that it depends on the setup."
)

client = OpenAI(base_url=base_url, api_key=api_key)

file = open(filename, "w", encoding="utf-8")
saved = 0
settings_used.clear()
style_rejects = 0

for number in range(1, eg_num + 1):
    saved_record = None
    for attempt in (1, 2):
        form = random.choice(question_forms)
        setting = pick_setting(eg_num)
        request = (
            "Write one question and answer about " + topic + " for the user in jsonl format. "
            "Write it as " + form + ". "
            "Write it from the point of view of " + setting
            + " if that makes sense for this question; if not, pick a different everyday or workplace setting and say which one through the question itself. "
            "Do not repeat examples."
        )
        if generated_questions:
            recent = random.sample(generated_questions, min(4, len(generated_questions)))
            request = request + "\nAvoid questions similar to these:\n- " + "\n- ".join(q[:80] for q in recent)
        if resource_text != "":
            request = (
                "Use this information from the resource folder if it is related to the topic:\n\n"
                + resource_text
                + "\n"
                + request
            )
        if attempt == 2:
            request = request + (
                "\nYour previous attempt reused a common template opening or a stock phrase. "
                "Write a differently structured question and answer this time."
            )
        try:
            reply = chat_with_retry(
                client,
                model=model,
                messages=[
                    {"role": "system", "content": instructions},
                    {"role": "user", "content": request},
                ],
                temperature=temp,
            )
            reply_text = content_to_text(reply.choices[0].message.content).strip()
            if reply_text.startswith("```"):
                first_line_break = reply_text.find("\n")
                inside_fence = reply_text[first_line_break + 1:]
                fence_end = inside_fence.rfind("```")
                if fence_end != -1:
                    inside_fence = inside_fence[:fence_end]
                reply_text = inside_fence.strip()
            record = json.loads(extract_json(reply_text))
            if attempt == 1 and style_is_blocked(record):
                style_rejects = style_rejects + 1
                continue
            if resource_text != "":
                record["source"] = "Resource folder files and model knowledge"
            else:
                record["source"] = "Model knowledge"
            file.write(json.dumps(record) + "\n")
            saved = saved + 1
            saved_record = record
            break
        except Exception as problem:
            print("Example " + str(number) + " failed: " + str(problem))
            break

    if isinstance(saved_record, dict) and isinstance(saved_record.get("question"), str) and saved_record["question"].strip():
        generated_questions.append(saved_record["question"].strip().lower()[:120])

    print(str(number) + " of " + str(eg_num) + " done, " + str(saved) + " saved")

file.close()

print("Finished: " + str(saved) + " of " + str(eg_num) + " examples written to " + filename
      + " (style regenerations: " + str(style_rejects) + ")")

print()
print("Section 3: Quality Check ---")
print()
print("The quality check reads the dataset back, removes broken, too short and duplicate records, and rewrites the file.")
print("*[1/1] Run quality check? 0 = no (default), 1 = yes:")
quality_on = input() or "0"
if quality_on == "1":
    good = []
    seen_questions = []
    bad_records = 0
    too_short = 0
    duplicates = 0
    try:
        for line in open(filename, "r", encoding="utf-8"):
            if line.strip() == "":
                continue
            try:
                record = json.loads(line)
            except Exception:
                bad_records = bad_records + 1
                continue
            if "question" not in record or "answer" not in record:
                bad_records = bad_records + 1
                continue
            question = record["question"]
            answer = record["answer"]
            if isinstance(question, str) == False or isinstance(answer, str) == False:
                bad_records = bad_records + 1
                continue
            question = question.strip()
            answer = answer.strip()
            if len(question) < 10 or len(answer) < 20:
                too_short = too_short + 1
                continue
            if question.lower() in seen_questions:
                duplicates = duplicates + 1
                continue
            seen_questions.append(question.lower())
            good.append(record)
        file = open(filename, "w", encoding="utf-8")
        for record in good:
            file.write(json.dumps(record) + "\n")
        file.close()
        print("Kept: " + str(len(good)) + ", broken or missing keys: " + str(bad_records) + ", too short: " + str(too_short) + ", duplicates: " + str(duplicates))
    except Exception:
        print("Could not check the file. It was left as it was.")
else:
    print("No quality check this time.")

print()
print("The editor will not run in the slim version.")
print()
print("Goodbye.")
