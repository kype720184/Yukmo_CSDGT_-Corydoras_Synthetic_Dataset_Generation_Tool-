# Yukmo CSDGT (Corydoras Synthetic Dataset Generation Tool)
# Copyright (c) 2026 Kype720184, Yukmo Software
# Artificial Intelligence models have been used to assist the making of this program, but not used to replace human effort.
# SPDX-License-Identifier: AGPL-3.0-or-later
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License version 3.
# See the LICENSE file for more information.

import json
import os
import urllib.parse
import urllib.request

from openai import OpenAI

VERSION = "0.0.3 Alpha Slim"

need_setup = True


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

while True:
    if need_setup:
        print("Yukmo CSDGT " + VERSION + " .")
        print("This program is licensed under the GNU Affero General Public License version 3.")
        print()
        print("Section 1: Convenience ---")
        print("Skipping in slim version.")
        edit_config=1
        print("Section 2: Setup ---")
        print()
        print("*[1/6] Base URL:")
        base_url = input().strip()

        print("*[2/6] API Key:")
        api_key = input().strip()

        print("*[3/6] Model Name: ")
        model = input().strip()

        temp=0.65
        print("[4/6] Temperature set to 0.65")

        print("Search option skipped in slim version.")
        print("A resource folder is a folder of .txt and .md files the model can read for information.")
        print("*[6/6] Resource folder path (leave blank for none):")
        resource_folder = input().strip()

        print("Show raw replies prints what the model actually said, for finding problems. Leave off normally.")
        print("[1/1] Not showing raw replies in slim.")
        print()
        print("Section 3: Dataset Preferences ---")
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
                        if len(file_contents) > 2000:
                            file_contents = file_contents[:2000] + "\n... (file cut short)"
                        resource_text = resource_text + "File: " + file_name + "\n"
                        resource_text = resource_text + file_contents + "\n\n"
                print("Read " + str(resource_text.count("File: ")) + " file(s) from the folder.")
            except Exception:
                print("Could not read the folder. Continuing without resource files.")
                resource_text = ""

        instructions = "You generate training examples. Reply with JSON only, using the keys 'question' and 'answer'."

    client = OpenAI(base_url=base_url, api_key=api_key)

    file = open(filename, "w", encoding="utf-8")
    saved = 0

    for number in range(1, eg_num + 1):
        request = "Write one question and answer about " + topic + " for the user."
        if resource_text != "":
            request = (
                "Use this information from the resource folder if it is related to the topic:\n\n"
                + resource_text
                + "\n"
                + request
            )
        if use_mojeek == "1":
            search_text = ""
            try:
                url = "https://api.mojeek.com/search?" + urllib.parse.urlencode(
                    {"q": topic, "api_key": mojeek_key, "fmt": "json"}
                )
                with urllib.request.urlopen(url) as page:
                    data = json.loads(page.read().decode("utf-8"))
                results = data["response"]["results"]
                for result in results[:5]:
                    search_text = search_text + "Title: " + result.get("title", "") + "\n"
                    search_text = search_text + "Description: " + result.get("desc", "") + "\n"
                    search_text = search_text + "URL: " + result.get("url", "") + "\n\n"
            except Exception:
                search_text = ""
            if search_text != "":
                request = (
                    "Use this web search information to write your answer:\n"
                    + search_text
                    + "\n"
                    + request
                )
        try:
            reply = client.chat.completions.create(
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
            if show_raw == "1":
                print("Raw reply: " + repr(reply.choices[0].message.content))
            record = json.loads(extract_json(reply_text))
            file.write(json.dumps(record) + "\n")
            saved = saved + 1
        except Exception as problem:
            print("Example " + str(number) + " failed: " + str(problem))

        print(str(number) + " of " + str(eg_num) + " done, " + str(saved) + " saved")

    file.close()

    print("Finished: " + str(saved) + " of " + str(eg_num) + " examples written to " + filename)

    print()
    print("Section 4: Quality Check ---")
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
    print("Section 5: Editor ---")
    print()
    print("A model reads each record, checks it for factual errors, duplication and redundancy, and edits or removes it.")
    print("[1/1] The editor will not run in the slim version.")
    print()
    print("Goodbye.")
    break
