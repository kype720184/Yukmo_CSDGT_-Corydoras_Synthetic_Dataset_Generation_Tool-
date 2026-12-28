# Yukmo CSDGT (Corydoras Synthetic Dataset Generation Tool)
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

VERSION = "0.0.9 Alpha"

need_setup = True

search_failure_reported = False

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

# Question forms, rotated per example. Rotating topics alone was not enough
# (audit: 14.9% of questions opened with "I'm writing a"), so the surface
# shape of the question is rotated too.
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

# Settings (personas), rotated per example with a per-setting cap, so no
# single scenario dominates (audit: repair cafe 8.4%, garden 9.4%, Ubuntu
# 15.9% clusters).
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


# Audit findings blocked once per example, then accepted on the retry so the
# run cannot loop: overused question openings and the stock answer fragment
# ("finally ask someone who did not write the guide to", 103 rows in the audit).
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


# Audit finding: Mojeek returned link-farm pages (privatebookmark.com,
# dirstop.com, thezenweb.com and friends) that ended up cited in answers.
# Results from known spam domains or with promo-style titles are skipped.
spam_domains = (
    "privatebookmark.com", "dirstop.com", "thezenweb.com",
    "bookmarkgroups.com", "bookmarkcart.com", "elyrajne.com",
)
spam_title_bits = (
    "write my ", "write-my", "case study writing", "assignment help",
    "essay writing", "homework help", "promo code", "% discount",
)
spam_skipped = 0


def result_is_spam(result_url, title):
    u = result_url.lower()
    t = title.lower()
    for domain in spam_domains:
        if domain in u:
            return True
    for bit in spam_title_bits:
        if bit in t:
            return True
    return False


search_modifiers = ["", " tips", " examples", " common mistakes", " basics", " explained"]

# Mojeek results are cached per query modifier: one fetch per modifier per
# run, not one fetch per example.
mojeek_cache = {}
generated_questions = []


def build_request(topic, resource_text, search_text, eg_num):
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
    if search_text != "":
        request = (
            "Use this web search information to write your answer:\n"
            + search_text
            + "\n"
            + request
        )
    return request


while True:
    if need_setup:
        print("Yukmo CSDGT " + VERSION + " - licensed under AGPLv3")
        print()
        print("Section 1: Convenience ---")
        print()
        print("*[1/1] Choose which convenience setting you want to use? Select one of the following:")
        print("0. Configure advanced")
        print("1. Configure normally (default)")
        print("2. Ollama, Port 11434")
        print("3. Mistral AI, Standard")
        print("4. Mistral AI, European Union")
        print("5. HuggingFace Inference")
        try:
            convenience_config=int(input())
        except ValueError:
            convenience_config=1
        if convenience_config != 0 and convenience_config != 1 and convenience_config != 2 and convenience_config != 3 and convenience_config != 4 and convenience_config != 5:
            convenience_config=1
            print("Option not set for config. Set to 1.")
        print()
        print("Section 2: Setup ---")
        print()
        if convenience_config == 2:
            base_url="http://localhost:11434/v1"
            print("[1/7] Set Base URL: http://localhost:11434/v1")
        elif convenience_config == 3:
            base_url="https://api.mistral.ai/v1"
            print("[1/7] Set Base URL: https://api.mistral.ai/v1")
        elif convenience_config == 4:
            base_url="https://eu.api.mistral.ai/v1"
            print("[1/7] Set Base URL: https://eu.api.mistral.ai/v1")
        elif convenience_config == 5:
            base_url="https://router.huggingface.co/v1"
            print("[1/7] Set Base URL: https://router.huggingface.co/v1")
        else:
            print("*[1/7] Base URL:")
            base_url = input().strip()

        if convenience_config == 2:
            api_key = "DEFAULT"
            print("[2/7] API Key set to placeholder 'DEFAULT'")
        else:
            print("*[2/7] API Key:")
            api_key = input().strip()


        print("*[3/7] Model Name: ")
        model = input().strip()

        if convenience_config == 0:
            print("*[4/7] Temperature:")
            try:
                temp=float(input())
            except ValueError:
                temp=0.65
                print("Temperature not a number. Set to 0.65.")
        else:
            temp=0.65
            print("[4/7] Temperature set to 0.65")

        print("Search can add real web results to help the model write its answers.")
        print("*[5/7] Use Mojeek Search? 0 = no (default), 1 = yes:")
        use_mojeek = input() or "0"
        if use_mojeek == "1":
            print("[5/7] Mojeek API Key:")
            mojeek_key = input().strip()
        else:
            mojeek_key = ""

        print("A resource folder is a folder of .txt and .md files the model can read for information.")
        print("*[6/7] Resource folder path (leave blank for none):")
        resource_folder = input().strip()

        if convenience_config == 0:
            print("Show raw replies prints what the model actually said, for finding problems. Leave off normally.")
            print("*[7/7] Show raw replies? 0 = no (default), 1 = yes:")
            show_raw = input() or "0"
        else:
            show_raw = "0"
            print("[7/7] Hiding raw replies by default")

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
        greetn = random.randint(1, 10)
        if greetn == 1:
            print("Let's do it!")
            print()
        elif greetn == 2:
            print("Let's do it, after a cup of tea.")
            print()
        elif greetn == 3:
            print("Let's do it, after a glass of water.")
            print()
        elif greetn == 4:
            print("Let's do it, after I play a level of SuperTux.")
            print()
        elif greetn == 5:
            print("Let's do it, after I get over the fear of snakes.")
            print()
        elif greetn == 6:
            print("Let's do it, after I lament about litter and how humans are destroying the planet.")
            print()
        elif greetn == 7:
            print("Let's do it, after I rant on about how data centres cannot sustain phones and phones cannot run big models.")
            print()
        elif greetn == 8:
            print("Let's do it, after I get a Swiss roll and write an essay on how it was a British thing, not a Swiss thing.")
            print()
        elif greetn == 9:
            print("Let's do it, oh dear, more paperwork for me!")
            print()
        elif greetn == 10:
            print("Let's do it, after I procrastinate.")
            print()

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

    output_dir = os.path.dirname(filename)
    if output_dir != "":
        os.makedirs(output_dir, exist_ok=True)
    file = open(filename, "w", encoding="utf-8")
    saved = 0
    settings_used.clear()
    style_rejects = 0
    spam_skipped = 0

    for number in range(1, eg_num + 1):
        search_text = ""
        search_used_url = ""
        if use_mojeek == "1":
            modifier = random.choice(search_modifiers)
            if modifier not in mojeek_cache:
                try:
                    url = "https://api.mojeek.com/search?timeout=20&" + urllib.parse.urlencode(
                        {"q": topic + modifier, "api_key": mojeek_key, "fmt": "json"}
                    )
                    with urllib.request.urlopen(url, timeout=20) as page:
                        data = json.loads(page.read().decode("utf-8"))
                    results = data["response"]["results"]
                    mojeek_cache[modifier] = random.sample(results, min(3, len(results)))
                except Exception as search_problem:
                    if not search_failure_reported:
                        print("Mojeek search failed (continuing without web results): " + str(search_problem))
                        search_failure_reported = True
                    mojeek_cache[modifier] = []
            used_results = []
            for result in mojeek_cache[modifier]:
                result_title = str(result.get("title", ""))
                result_url = str(result.get("url", ""))
                if result_is_spam(result_url, result_title):
                    spam_skipped = spam_skipped + 1
                    continue
                used_results.append(result_url)
                search_text = search_text + "Title: " + result_title + "\n"
                search_text = search_text + "Description: " + str(result.get("desc", "")) + "\n"
                search_text = search_text + "URL: " + result_url + "\n\n"
            if used_results:
                search_used_url = used_results[0]

        saved_record = None
        for attempt in (1, 2):
            request = build_request(topic, resource_text, search_text, eg_num)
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
                if show_raw == "1":
                    print("Raw reply: " + repr(reply.choices[0].message.content))
                record = json.loads(extract_json(reply_text))
                if attempt == 1 and style_is_blocked(record):
                    style_rejects = style_rejects + 1
                    continue
                if search_used_url:
                    record["source"] = "Mojeek web search result used as reference"
                    record["url"] = search_used_url
                elif resource_text != "":
                    record["source"] = "Resource folder files and model knowledge"
                    record["url"] = ""
                else:
                    record["source"] = "Model knowledge"
                    record["url"] = ""
                file.write(json.dumps(record) + "\n")
                saved = saved + 1
                saved_record = record
                break
            except KeyboardInterrupt:
                print("Interrupted. Goodbye.")
                file.close()
                sys.exit(0)
            except Exception as problem:
                print("Example " + str(number) + " failed: " + str(problem))
                break

        if isinstance(saved_record, dict) and isinstance(saved_record.get("question"), str) and saved_record["question"].strip():
            generated_questions.append(saved_record["question"].strip().lower()[:120])

        print(str(number) + " of " + str(eg_num) + " done, " + str(saved) + " saved")

    file.close()

    print("Finished: " + str(saved) + " of " + str(eg_num) + " examples written to " + filename
          + " (style regenerations: " + str(style_rejects)
          + ", spam results skipped: " + str(spam_skipped) + ")")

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
    print("*[1/1] Run the editor? 0 = no (default), 1 = yes with the current model config, 2 = yes with a new model config:")
    edit_on = input() or "0"

    if edit_on == "1":
        edit_client = client
        edit_model = model
        edit_temp = 0.2
        print("Using the current model config for editing.")
    elif edit_on == "2":
        print()
        print("Section 5a: Editor Model Setup ---")
        print()
        print("*[1/5] Choose which convenience setting you want to use? Select one of the following:")
        print("0. Configure advanced")
        print("1. Configure normally (default)")
        print("2. Ollama, Port 11434")
        print("3. Mistral AI, Standard")
        print("4. Mistral AI, European Union")
        print("5. HuggingFace Inference")
        try:
            edit_config = int(input())
        except ValueError:
            edit_config = 1
        if edit_config != 0 and edit_config != 1 and edit_config != 2 and edit_config != 3 and edit_config != 4 and edit_config != 5:
            edit_config = 1
            print("Option not set for config. Set to 1.")
        if edit_config == 2:
            edit_base_url = "http://localhost:11434/v1"
            print("[2/5] Set Base URL: http://localhost:11434/v1")
        elif edit_config == 3:
            edit_base_url = "https://api.mistral.ai/v1"
            print("[2/5] Set Base URL: https://api.mistral.ai/v1")
        elif edit_config == 4:
            edit_base_url = "https://eu.api.mistral.ai/v1"
            print("[2/5] Set Base URL: https://eu.api.mistral.ai/v1")
        elif edit_config == 5:
            edit_base_url = "https://router.huggingface.co/v1"
            print("[2/5] Set Base URL: https://router.huggingface.co/v1")
        else:
            print("*[2/5] Base URL:")
            edit_base_url = input().strip()
        if edit_config == 2:
            edit_api_key = "DEFAULT"
            print("[3/5] API Key set to placeholder 'DEFAULT'")
        else:
            print("*[3/5] API Key:")
            edit_api_key = input().strip()
        print("*[4/5] Model Name: ")
        edit_model = input().strip()
        if edit_config == 0:
            print("*[5/5] Temperature:")
            try:
                edit_temp = float(input())
            except ValueError:
                edit_temp = 0.2
                print("Temperature not a number. Set to 0.2.")
        else:
            edit_temp = 0.2
            print("[5/5] Temperature set to 0.2")
        edit_client = OpenAI(base_url=edit_base_url, api_key=edit_api_key)
        print("Using a new model config for editing.")

    if edit_on == "1" or edit_on == "2":
        edit_instructions = (
            "You are an editor of a question and answer dataset. You are given one record "
            "and the list of questions already kept in the dataset. "
            "Check the record for factual errors, and check whether it duplicates or is redundant with the kept questions. "
            "Reply with JSON only, using the key 'verdict' with the value 'keep' or 'remove'. "
            "If the record is factually wrong, correct the 'answer' or the whole record. "
            "If it merely repeats a kept question or adds nothing new, remove it. "
            "If you keep it, also include the keys 'question' and 'answer' with the final version, "
            "which may be unchanged, corrected or reworded."
        )
        kept = []
        kept_questions = []
        kept_unchanged = 0
        kept_edited = 0
        removed = 0
        unedited = 0
        total = 0
        try:
            for line in open(filename, "r", encoding="utf-8"):
                if line.strip() == "":
                    continue
                try:
                    record = json.loads(line)
                except Exception:
                    unedited = unedited + 1
                    continue
                if "question" not in record or "answer" not in record:
                    unedited = unedited + 1
                    continue
                total = total + 1
                if len(kept_questions) > 0:
                    kept_list = "\n".join(kept_questions)
                else:
                    kept_list = "(none yet)"
                edit_request = (
                    "Kept questions so far:\n"
                    + kept_list + "\n\n"
                    "Record to edit:\n"
                    "Question: " + str(record["question"]) + "\n"
                    "Answer: " + str(record["answer"]) + "\n\n"
                    "Edit this record according to your instructions."
                )
                verdict = ""
                new_question = ""
                new_answer = ""
                try:
                    edit_reply = chat_with_retry(
                        edit_client,
                        model=edit_model,
                        messages=[
                            {"role": "system", "content": edit_instructions},
                            {"role": "user", "content": edit_request},
                        ],
                        temperature=edit_temp,
                    )
                    edit_reply_text = content_to_text(edit_reply.choices[0].message.content).strip()
                    if edit_reply_text.startswith("```"):
                        edit_first_line_break = edit_reply_text.find("\n")
                        edit_inside_fence = edit_reply_text[edit_first_line_break + 1:]
                        edit_fence_end = edit_inside_fence.rfind("```")
                        if edit_fence_end != -1:
                            edit_inside_fence = edit_inside_fence[:edit_fence_end]
                        edit_reply_text = edit_inside_fence.strip()
                    if show_raw == "1":
                        print("Editor raw reply: " + repr(edit_reply.choices[0].message.content))
                    verdict_record = json.loads(extract_json(edit_reply_text))
                    verdict = verdict_record.get("verdict", "")
                    new_question = verdict_record.get("question", "")
                    new_answer = verdict_record.get("answer", "")
                except Exception as edit_problem:
                    print("Editor could not judge record " + str(total) + ": " + str(edit_problem))
                    verdict = ""
                if verdict == "keep":
                    if new_question != "" and new_answer != "":
                        final_question = new_question.strip()
                        final_answer = new_answer.strip()
                    else:
                        final_question = str(record["question"]).strip()
                        final_answer = str(record["answer"]).strip()
                    if final_question == str(record["question"]).strip() and final_answer == str(record["answer"]).strip():
                        kept_unchanged = kept_unchanged + 1
                    else:
                        kept_edited = kept_edited + 1
                    final_record = {"question": final_question, "answer": final_answer}
                    if record.get("source") is not None:
                        final_record["source"] = record["source"]
                    if record.get("url") is not None:
                        final_record["url"] = record["url"]
                    kept.append(final_record)
                    kept_questions.append(final_question)
                elif verdict == "remove":
                    removed = removed + 1
                else:
                    unedited = unedited + 1
                    final_record = {"question": str(record["question"]), "answer": str(record["answer"])}
                    if record.get("source") is not None:
                        final_record["source"] = record["source"]
                    if record.get("url") is not None:
                        final_record["url"] = record["url"]
                    kept.append(final_record)
                    kept_questions.append(final_record["question"])
                print("Edited " + str(total) + " record(s) so far")
            file = open(filename, "w", encoding="utf-8")
            for record in kept:
                file.write(json.dumps(record) + "\n")
            file.close()
            print("Editor finished: kept unchanged: " + str(kept_unchanged) + ", kept with changes: " + str(kept_edited) + ", removed (duplicate or redundant): " + str(removed) + ", could not edit (kept as they were): " + str(unedited))
        except Exception:
            print("Could not edit the file. It was left as it was.")
    else:
        print("No editing this time.")

    print()
    print("Section 6: What Next ---")
    print()
    print("*[1/1] Choose one of the following:")
    print("0. Exit")
    print("1. Generate another dataset with the same settings")
    print("2. Go back and set everything up again")
    what_next = input() or "0"
    if what_next == "1":
        print("Same settings, here we go again.")
        print()
        need_setup = False
    elif what_next == "2":
        print("Starting from the top.")
        print()
        need_setup = True
    else:
        print("Goodbye.")
        break
