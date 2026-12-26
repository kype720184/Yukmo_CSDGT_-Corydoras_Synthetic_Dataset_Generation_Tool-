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
import urllib.parse
import urllib.request
import random

from openai import OpenAI

VERSION = "0.0.8 Alpha Slim"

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

# Question angles, rotated per example so the generated questions do not all
# share the same phrasing.
question_angles = [
    "a how-to question",
    "a common-mistakes question",
    "a comparison question",
    "a beginner-friendly explanation",
    "a troubleshooting question",
    "a real-world scenario",
    "a casual everyday use case",
    "a best-practices question",
    "a question about choosing between options",
    "a question explaining why something matters",
]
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

instructions = "You generate training examples. Reply with JSON only, using the keys 'question' and 'answer'. Do not repeat or duplicate similar or exact examples."

client = OpenAI(base_url=base_url, api_key=api_key)

file = open(filename, "w", encoding="utf-8")
saved = 0

for number in range(1, eg_num + 1):
    angle = random.choice(question_angles)
    request = (
        "Write one question and answer about " + topic + " for the user in jsonl format. "
        "Frame it as " + angle + ". Do not repeat examples."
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
        file.write(json.dumps(record) + "\n")
        saved = saved + 1
        if isinstance(record.get("question"), str) and record["question"].strip():
            generated_questions.append(record["question"].strip().lower()[:120])
    except Exception as problem:
        print("Example " + str(number) + " failed: " + str(problem))

    print(str(number) + " of " + str(eg_num) + " done, " + str(saved) + " saved")

file.close()

print("Finished: " + str(saved) + " of " + str(eg_num) + " examples written to " + filename)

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
