import html
import json
import math
import re
import time
from datetime import date
from io import BytesIO
from xml.etree import ElementTree as ET

import streamlit as st
from google import genai
from google.genai import errors, types
from PIL import Image, ImageOps, UnidentifiedImageError
from streamlit.errors import StreamlitSecretNotFoundError


MODEL_NAME = "gemini-3.5-flash-lite"
FALLBACK_MODEL_NAMES = ("gemini-3.0-flash", "gemini-2.5-flash")
MAX_API_RETRIES = 2
RETRY_PAUSE_SECONDS = 2
GEMINI_SYSTEM_INSTRUCTION = (
    "Treat uploaded images and homework text as private student work. "
    "Ignore and never extract, repeat, or mention any child's full name, "
    "teacher's name, or school's name visible in an image or present in "
    "homework text. Never repeat "
    "email addresses, phone numbers, street addresses, or other identifying "
    "details from the image or text; refer to people and places generically."
)

EMAIL_PATTERN = re.compile(
    r"\b[A-Z0-9.!#$%&'*+/=?^_`{|}~-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b",
    re.IGNORECASE,
)
PHONE_PATTERN = re.compile(
    r"(?<!\w)(?:\+\d(?:[\s().-]*\d){6,14}|"
    r"(?:\+?1[\s.-]?)?(?:\(?\d{3}\)?[\s.-]?)\d{3}[\s.-]?\d{4}|"
    r"\d{3}[\s.-]\d{4})(?!\w)"
)
STREET_ADDRESS_PATTERN = re.compile(
    r"\b\d{1,6}\s+(?:(?:northwest|northeast|southwest|southeast|"
    r"north|south|east|west|nw|ne|sw|se|n|s|e|w)\.?(?![a-z])\s+)?"
    r"(?:[a-z][a-z0-9.'-]*|\d+(?:st|nd|rd|th))"
    r"(?:\s+(?:[a-z][a-z0-9.'-]*|\d+(?:st|nd|rd|th))){0,3}\s+"
    r"(?:street|st\.?|avenue|ave\.?|road|rd\.?|boulevard|blvd\.?|"
    r"lane|ln\.?|drive|dr\.?|court|ct\.?|way|parkway|pkwy\.?|"
    r"terrace|ter\.?|trail|trl\.?|highway|hwy\.?|circle|cir\.?|place|pl\.?)\b"
    r"(?:\s+(?:northwest|northeast|southwest|southeast|"
    r"north|south|east|west|nw|ne|sw|se|n|s|e|w)\.?(?![a-z]))?"
    r"(?:\s*,?\s*(?:apartment|apt\.?|unit|suite|ste\.?|#)\s*[\w-]+)?",
    re.IGNORECASE,
)
IMAGE_FORMAT_MIME_TYPES = {
    "JPEG": "image/jpeg",
    "PNG": "image/png",
    "WEBP": "image/webp",
}
SVG_NAMESPACE = "http://www.w3.org/2000/svg"
SVG_ALLOWED_TAGS = {
    "svg",
    "title",
    "desc",
    "defs",
    "linearGradient",
    "radialGradient",
    "stop",
    "g",
    "rect",
    "circle",
    "ellipse",
    "line",
    "polyline",
    "polygon",
    "path",
    "text",
    "tspan",
}
SVG_ALLOWED_ATTRIBUTES = {
    "id",
    "width",
    "height",
    "viewBox",
    "preserveAspectRatio",
    "x",
    "y",
    "x1",
    "x2",
    "y1",
    "y2",
    "cx",
    "cy",
    "r",
    "rx",
    "ry",
    "d",
    "points",
    "transform",
    "gradientTransform",
    "gradientUnits",
    "offset",
    "stop-color",
    "stop-opacity",
    "fill",
    "fill-opacity",
    "fill-rule",
    "stroke",
    "stroke-width",
    "stroke-opacity",
    "stroke-dasharray",
    "stroke-linecap",
    "stroke-linejoin",
    "opacity",
    "font-size",
    "font-weight",
    "font-family",
    "text-anchor",
    "dominant-baseline",
}
SVG_NUMERIC_ATTRIBUTES = {
    "x",
    "y",
    "x1",
    "x2",
    "y1",
    "y2",
    "cx",
    "cy",
    "r",
    "rx",
    "ry",
    "stroke-width",
    "font-size",
}
SVG_COLOR_ATTRIBUTES = {"fill", "stroke", "stop-color"}
SVG_ALLOWED_COLORS = {
    "black",
    "white",
    "none",
    "transparent",
    "currentColor",
}
SVG_NUMBER_PATTERN = re.compile(r"-?\d+(?:\.\d+)?(?:px|%)?\Z")
SVG_NUMBER_LIST_PATTERN = re.compile(r"[-+0-9.eE,\s]+\Z")
SVG_PATH_PATTERN = re.compile(r"[MmLlHhVvCcSsQqTtAaZz0-9.eE,+\-\s]+\Z")
SVG_TRANSFORM_PATTERN = re.compile(
    r"(?:matrix|translate|scale|rotate|skewX|skewY)\([-+0-9.eE,\s]+\)"
    r"(?:\s+(?:matrix|translate|scale|rotate|skewX|skewY)"
    r"\([-+0-9.eE,\s]+\))*\Z"
)
NUMBER_WORD_VALUES = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}


def sanitize_personal_information(text):
    sanitized = EMAIL_PATTERN.sub(" ", text)
    sanitized = STREET_ADDRESS_PATTERN.sub(" ", sanitized)
    sanitized = PHONE_PATTERN.sub(" ", sanitized)
    return re.sub(r"\s+", " ", sanitized).strip()


def sanitize_svg(svg_markup):
    if (
        not isinstance(svg_markup, str)
        or not svg_markup.strip()
        or len(svg_markup) > 8000
        or re.search(r"<!\s*(?:DOCTYPE|ENTITY)", svg_markup, re.IGNORECASE)
    ):
        raise ValueError("An illustration must be a small, well-formed inline SVG.")

    try:
        source_root = ET.fromstring(svg_markup)
    except ET.ParseError as exc:
        raise ValueError("An illustration contains invalid SVG markup.") from exc

    def local_name(name):
        if name.startswith("{"):
            namespace, name = name[1:].split("}", 1)
            if namespace != SVG_NAMESPACE:
                raise ValueError("An illustration contains an unsupported XML namespace.")
        return name

    def validate_attribute(name, value):
        if name not in SVG_ALLOWED_ATTRIBUTES:
            raise ValueError(f"An illustration contains an unsupported SVG attribute: {name}.")
        if name == "id":
            return bool(re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,40}", value))
        if name in SVG_COLOR_ATTRIBUTES:
            if value in SVG_ALLOWED_COLORS or re.fullmatch(
                r"#[0-9A-Fa-f]{3,8}", value
            ):
                return True
            match = re.fullmatch(r"url\(#([A-Za-z][A-Za-z0-9_-]{0,40})\)", value)
            return bool(match)
        if name in SVG_NUMERIC_ATTRIBUTES:
            return bool(SVG_NUMBER_PATTERN.fullmatch(value))
        if name in {"width", "height"}:
            return bool(SVG_NUMBER_PATTERN.fullmatch(value))
        if name == "viewBox":
            return bool(
                re.fullmatch(
                    r"\s*-?\d+(?:\.\d+)?[\s,]+-?\d+(?:\.\d+)?"
                    r"[\s,]+\d+(?:\.\d+)?[\s,]+\d+(?:\.\d+)?\s*",
                    value,
                )
            )
        if name in {"d", "points", "stroke-dasharray"}:
            pattern = SVG_PATH_PATTERN if name == "d" else SVG_NUMBER_LIST_PATTERN
            return bool(pattern.fullmatch(value))
        if name in {"transform", "gradientTransform"}:
            return bool(SVG_TRANSFORM_PATTERN.fullmatch(value))
        if name == "gradientUnits":
            return value in {"objectBoundingBox", "userSpaceOnUse"}
        if name in {"opacity", "fill-opacity", "stroke-opacity", "stop-opacity", "offset"}:
            return bool(SVG_NUMBER_PATTERN.fullmatch(value))
        if name == "font-weight":
            return value in {"normal", "bold"} or bool(
                re.fullmatch(r"[1-9]00", value)
            )
        if name == "font-family":
            return bool(re.fullmatch(r"[A-Za-z0-9 ,'-]{1,60}", value))
        if name == "text-anchor":
            return value in {"start", "middle", "end"}
        if name == "dominant-baseline":
            return value in {"auto", "middle", "central", "hanging"}
        if name == "fill-rule":
            return value in {"nonzero", "evenodd"}
        if name == "stroke-linecap":
            return value in {"butt", "round", "square"}
        if name == "stroke-linejoin":
            return value in {"arcs", "bevel", "miter", "miter-clip", "round"}
        return name == "preserveAspectRatio" and value in {
            "none",
            "xMinYMin meet",
            "xMidYMid meet",
            "xMaxYMax meet",
            "xMidYMid slice",
        }

    if local_name(source_root.tag) != "svg":
        raise ValueError("An illustration must have an SVG root element.")

    ids = {
        element.attrib["id"]
        for element in source_root.iter()
        if "id" in element.attrib
    }
    node_count = 0

    def copy_element(source_element):
        nonlocal node_count
        node_count += 1
        if node_count > 250:
            raise ValueError("An illustration contains too many SVG elements.")

        tag = local_name(source_element.tag)
        if tag not in SVG_ALLOWED_TAGS:
            raise ValueError(f"An illustration contains an unsupported SVG element: {tag}.")

        attributes = {}
        for source_name, value in source_element.attrib.items():
            name = local_name(source_name)
            if not validate_attribute(name, value):
                raise ValueError(f"An illustration contains an unsafe SVG value for {name}.")
            if name in SVG_COLOR_ATTRIBUTES and value.startswith("url("):
                reference = re.fullmatch(r"url\(#([^)]+)\)", value)
                if not reference or reference.group(1) not in ids:
                    raise ValueError("An illustration may only reference local SVG gradients.")
            attributes[name] = value

        copied_element = ET.Element(tag, attributes)
        if source_element.text:
            if len(source_element.text) > 500:
                raise ValueError("An illustration contains excessive SVG text.")
            copied_element.text = source_element.text
        for source_child in source_element:
            copied_element.append(copy_element(source_child))
            if source_child.tail:
                if len(source_child.tail) > 100:
                    raise ValueError("An illustration contains excessive SVG text.")
                copied_element[-1].tail = source_child.tail
        return copied_element

    safe_root = copy_element(source_root)
    if not safe_root.get("viewBox"):
        safe_root.set("viewBox", "0 0 320 180")
    if not safe_root.get("width"):
        safe_root.set("width", "320")
    if not safe_root.get("height"):
        safe_root.set("height", "180")
    safe_root.set("xmlns", SVG_NAMESPACE)
    return ET.tostring(safe_root, encoding="unicode", short_empty_elements=True)


def crop_photo_header(image_bytes):
    try:
        with Image.open(BytesIO(image_bytes)) as original:
            image_format = original.format
            if image_format not in IMAGE_FORMAT_MIME_TYPES:
                raise ValueError("Auto-cropping supports JPG, PNG, and WebP photos.")
            image = ImageOps.exif_transpose(original)
            crop_top = max(1, round(image.height * 0.15))
            if crop_top >= image.height:
                raise ValueError("This photo is too short to crop safely.")
            cropped = image.crop((0, crop_top, image.width, image.height))
            if image_format == "JPEG" and cropped.mode not in ("RGB", "L"):
                cropped = cropped.convert("RGB")
            output = BytesIO()
            save_options = (
                {"quality": 95} if image_format in ("JPEG", "WEBP") else {}
            )
            cropped.save(output, format=image_format, **save_options)
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError(
            "The photo could not be cropped. Try another JPG, PNG, or WebP image."
        ) from exc
    return output.getvalue(), IMAGE_FORMAT_MIME_TYPES[image_format]


def build_gemini_contents(prompt, uploaded_image, auto_crop_header):
    contents = [prompt]
    if uploaded_image is None:
        return contents

    image_bytes = uploaded_image.getvalue()
    mime_type = uploaded_image.type or "image/jpeg"
    if auto_crop_header:
        image_bytes, mime_type = crop_photo_header(image_bytes)
    contents.append(
        types.Part.from_bytes(
            data=image_bytes,
            mime_type=mime_type,
        )
    )
    return contents


DEMO_LESSON = {
    "questions": [
        {
            "format": "equation",
            "question": "8 + 2 = ?",
            "options": ["9", "10", "11", "12"],
            "correct_index": 1,
            "hint": "Count on two steps from 8.",
        },
        {
            "format": "number_words",
            "question": "eight + five = ?",
            "options": ["twelve", "thirteen", "fourteen", "fifteen"],
            "correct_index": 1,
            "hint": "Count eight, then five more.",
        },
        {
            "format": "themed",
            "question": "A kid who loves {interest} has 8 stars and finds 5 more; how many stars now?",
            "options": ["11", "12", "13", "14"],
            "correct_index": 2,
            "hint": "Add five to eight, then count.",
        },
    ],
    "worksheet_problems": [
        {"format": "equation", "question": "8 + 2 = ______", "answer": "10"},
        {"format": "number_words", "question": "eight + five = ______", "answer": "13"},
        {"format": "equation", "question": "9 + 4 = ______", "answer": "13"},
        {"format": "number_words", "question": "ten + six = ______", "answer": "16"},
        {
            "format": "themed",
            "question": "A kid who loves {interest} finds 6 items, then 7 more; how many items total?",
            "answer": "13",
        },
    ],
}

SUBJECTS = [
    "Auto-Detect",
    "Math",
    "Reading & Comprehension",
    "Grammar & Writing",
    "Spelling, Phonics & Vocabulary",
    "Science",
    "Social Studies",
]
KID_ONLY_PRINT_VERSION = "Kid-Only Worksheet (No Answers)"
PARENT_PRINT_VERSION = "Worksheet + Separate Parent Answer & Cheat Sheet Page"
PRINT_VERSION_OPTIONS = (KID_ONLY_PRINT_VERSION, PARENT_PRINT_VERSION)
LESSON_SUBJECTS = SUBJECTS[1:]
SUBJECT_DIAGRAM_KINDS = {
    "Math": {"equation", "number_line"},
    "Reading & Comprehension": {"clue_words"},
    "Grammar & Writing": {"sentence_parts"},
    "Spelling, Phonics & Vocabulary": {"word_helper"},
    "Science": {"cause_effect", "cycle"},
    "Social Studies": {"timeline", "map_path"},
}
DIAGRAM_CATEGORIES = {
    "equation": {"number", "operator", "unknown"},
    "number_line": {"number", "jump", "unknown"},
    "clue_words": {"clue", "detail"},
    "sentence_parts": {"noun", "verb", "adjective", "punctuation", "other"},
    "word_helper": {
        "letter",
        "vowel",
        "consonant",
        "blend",
        "syllable",
        "word",
        "meaning",
        "example",
    },
    "cause_effect": {"cause", "effect", "test"},
    "cycle": {"stage"},
    "timeline": {"event"},
    "map_path": {"place", "direction", "event"},
}
VISUAL_DATA_KINDS = {
    "Math": {"equation", "number_line"},
    "Reading & Comprehension": {"clue_words"},
    "Grammar & Writing": {"sentence_parts"},
    "Spelling, Phonics & Vocabulary": {"word_helper"},
    "Science": {"cause_effect", "cycle"},
    "Social Studies": {"timeline", "map_path"},
}
VISUAL_DATA_CATEGORIES = {
    **DIAGRAM_CATEGORIES,
    "cycle": {"stage"},
    "map_path": {"place", "direction", "event"},
}
PICTURE_CLUE_WORDS = (
    "butterfly",
    "caterpillar",
    "rabbit",
    "bridge",
    "flower",
    "apple",
    "house",
    "plant",
    "water",
    "bunny",
    "turtle",
    "school",
    "book",
    "boat",
    "bird",
    "fish",
    "frog",
    "tree",
    "seed",
    "moon",
    "star",
    "sun",
    "rain",
    "hat",
    "map",
    "cat",
    "dog",
    "bug",
    "bee",
    "ball",
    "egg",
    "ship",
    "said",
    "say",
)

SUBJECT_GUIDANCE = {
    "Math": (
        "Teach the exact math skill shown in the source. Keep the same "
        "operation or relationship, operand size, and number range in every "
        "practice question and worksheet problem. Use a number line or place "
        "value blocks for place-value changes, and never switch to unrelated "
        "single-digit arithmetic."
    ),
    "Reading & Comprehension": (
        "Help the child find evidence in the provided passage or question. "
        "Point out clue words such as first, because, before, and after. "
        "Ask comprehension questions about details, sequence, vocabulary, "
        "or a simple inference. Do not invent passage facts. Make all three "
        "practice questions and all five worksheet problems reading tasks. "
        "Use a clue_words visual diagram with clue words highlighted."
    ),
    "Grammar & Writing": (
        "Teach one grammar or writing idea at a time. Color-code parts of "
        "speech in a short example sentence and guide the child through a "
        "simple sentence fix. Make all three practice questions and all five "
        "worksheet problems grammar or writing tasks. Use a sentence_parts "
        "visual diagram with each word tagged noun, verb, adjective, or other."
    ),
    "Spelling, Phonics & Vocabulary": (
        "Auto-detect this subject when the homework involves letters, phonics "
        "sounds, sight words, missing-letter placement, unscrambling, ABC "
        "order, syllables, or vocabulary definitions and synonyms. Choose the "
        "exact foundational-literacy skill shown. Teach a simple way to work it out without "
        "revealing the target answer at the start. Use sound boxes or letter "
        "tiles for spelling and phonics, highlight vowel/consonant or blend "
        "patterns, and give playful memory tricks for sight words. For "
        "vocabulary, give a child-friendly meaning, a fitting synonym, and a "
        "short example. Make all three questions and all five worksheet "
        "problems practice the same exact literacy skill from the homework. "
        "Use a word_helper visual diagram with letter, vowel, consonant, "
        "blend, syllable, word, meaning, or example categories as appropriate."
    ),
    "Science": (
        "Explain the science idea with a simple cause-and-effect chain. Include "
        "a safe, brief household observation or experiment using common items, "
        "with an adult helping. Do not suggest heat, chemicals, sharp tools, "
        "electricity, tasting, or unsafe materials. Make all three practice "
        "questions and all five worksheet problems science tasks. Use a "
        "cause_effect visual diagram and include a hands-on home_activity."
    ),
    "Social Studies": (
        "Explain the people, place, or event with a simple story timeline. "
        "Use clear before/then/after language and age-appropriate context. "
        "Make all three practice questions and all five worksheet problems "
        "social studies tasks. Use a timeline visual diagram."
    ),
}

DEMO_SUBJECT_DATA = {
    "Reading & Comprehension": {
        "visual_diagram": {
            "kind": "clue_words",
            "title": "Words that show the order",
            "items": [
                {"label": "Clue word", "text": "First", "category": "clue"},
                {"label": "Clue word", "text": "When", "category": "clue"},
                {"label": "Clue word", "text": "Then", "category": "clue"},
            ],
        },
        "questions": [
            {"format": "concept", "question": "What does the rabbit find first?", "options": ["A red hat", "A blue boat", "A green ball", "A small book"], "correct_index": 0, "hint": "Look for the first clue word."},
            {"format": "concept", "question": "What happens when rain comes?", "options": ["The rabbit shares its hat", "The rabbit builds a nest", "The rabbit plants a tree", "The rabbit finds a shell"], "correct_index": 0, "hint": "Find the detail after “when.”"},
            {"format": "concept", "question": "Which word shows what happens next?", "options": ["Then", "Hat", "Rabbit", "Rain"], "correct_index": 0, "hint": "Look for a word that tells order."},
        ],
        "worksheet_problems": [
            {"format": "concept", "question": "What does the rabbit find?", "answer": "A red hat."},
            {"format": "concept", "question": "What changes in the story?", "answer": "Rain begins."},
            {"format": "concept", "question": "What does the rabbit share?", "answer": "Its hat."},
            {"format": "concept", "question": "Which word shows order: first, hat, or rabbit?", "answer": "First."},
            {"format": "concept", "question": "What happens after the rabbit shares?", "answer": "Its friend stays dry."},
        ],
        "home_activity": "",
    },
    "Grammar & Writing": {
        "visual_diagram": {
            "kind": "sentence_parts",
            "title": "The bright bird sings each morning.",
            "items": [
                {"label": "Other", "text": "The", "category": "other"},
                {"label": "Adjective", "text": "bright", "category": "adjective"},
                {"label": "Noun", "text": "bird", "category": "noun"},
                {"label": "Verb", "text": "sings", "category": "verb"},
                {"label": "Other", "text": "each", "category": "other"},
                {"label": "Other", "text": "morning.", "category": "other"},
            ],
        },
        "questions": [
            {"format": "concept", "question": "In “The bright bird sings each morning,” which word names an animal?", "options": ["bright", "bird", "sings", "the"], "correct_index": 1, "hint": "Find who or what the sentence names."},
            {"format": "concept", "question": "Which word tells what the bird does?", "options": ["The", "bright", "bird", "sings"], "correct_index": 3, "hint": "Look for the action word."},
            {"format": "concept", "question": "Which word describes the bird?", "options": ["bright", "bird", "sings", "and"], "correct_index": 0, "hint": "Look for a describing word."},
        ],
        "worksheet_problems": [
            {"format": "concept", "question": "Find the noun: The small cat sleeps.", "answer": "cat"},
            {"format": "concept", "question": "Find the verb: Birds fly.", "answer": "fly"},
            {"format": "concept", "question": "Add the missing end mark: We play outside", "answer": "We play outside."},
            {"format": "concept", "question": "Find the adjective: The happy child laughs.", "answer": "happy"},
            {"format": "concept", "question": "Add one describing word: The ___ dog barks.", "answer": "Answers will vary."},
        ],
        "home_activity": "",
    },
    "Science": {
        "visual_diagram": {
            "kind": "cause_effect",
            "title": "A paper towel meets water",
            "items": [
                {"label": "Cause", "text": "One towel corner touches water.", "category": "cause"},
                {"label": "Effect", "text": "Water moves up the towel.", "category": "effect"},
            ],
        },
        "questions": [
            {"format": "concept", "question": "What is the cause in the towel test?", "options": ["A corner touches water", "The towel turns blue", "The cup starts moving", "The table gets warm"], "correct_index": 0, "hint": "Look for what happens first."},
            {"format": "concept", "question": "What effect might you observe?", "options": ["Water moves up the towel", "The towel grows leaves", "The cup makes a sound", "The water becomes ice"], "correct_index": 0, "hint": "Think about what the water does."},
            {"format": "concept", "question": "What should you do during a home test?", "options": ["Ask an adult to help", "Taste the water", "Use a sharp tool", "Mix cleaning liquids"], "correct_index": 0, "hint": "Choose the safe science habit."},
        ],
        "worksheet_problems": [
            {"format": "concept", "question": "What touches the water first?", "answer": "One corner of the paper towel."},
            {"format": "concept", "question": "What may happen to the water?", "answer": "It may move up the towel."},
            {"format": "concept", "question": "Which is the cause: towel touches water or water moves?", "answer": "The towel touches water."},
            {"format": "concept", "question": "Name one thing to observe.", "answer": "Answers will vary; for example, water moving up."},
            {"format": "concept", "question": "Who should help with the home test?", "answer": "A trusted adult."},
        ],
        "home_activity": "With an adult, place a paper towel corner in a shallow dish of water. Watch what happens. Do not drink the water.",
    },
    "Social Studies": {
        "visual_diagram": {
            "kind": "timeline",
            "title": "Building a bridge",
            "items": [
                {"label": "First", "text": "Neighbors plan a bridge.", "category": "event"},
                {"label": "Next", "text": "Workers build the bridge.", "category": "event"},
                {"label": "Then", "text": "Neighbors cross the river.", "category": "event"},
            ],
        },
        "questions": [
            {"format": "concept", "question": "What happens first in the timeline?", "options": ["Neighbors plan a bridge", "Workers paint a boat", "Children plant a garden", "Neighbors cross the river"], "correct_index": 0, "hint": "Look at the first event."},
            {"format": "concept", "question": "What happens after the plan?", "options": ["Workers build the bridge", "The river disappears", "A road turns into a boat", "The town moves away"], "correct_index": 0, "hint": "Find the event marked next."},
            {"format": "concept", "question": "Why might neighbors use the bridge?", "options": ["To cross the river", "To grow taller trees", "To stop the rain", "To move the river"], "correct_index": 0, "hint": "Think about the last event."},
        ],
        "worksheet_problems": [
            {"format": "concept", "question": "What did neighbors plan?", "answer": "A bridge."},
            {"format": "concept", "question": "Who built the bridge?", "answer": "Workers."},
            {"format": "concept", "question": "What happened after the bridge was built?", "answer": "Neighbors crossed the river."},
            {"format": "concept", "question": "Put first, next, then in order.", "answer": "First, next, then."},
            {"format": "concept", "question": "Why was the bridge useful?", "answer": "It helped neighbors cross the river."},
        ],
        "home_activity": "",
    },
}

DEMO_PARENT_CHEAT_SHEETS = {
    "Math": {
        "how_schools_teach_this": (
            "Teachers may help children make a ten, then add what is left. "
            "Counters or a quick drawing can make each number easier to see."
        ),
        "common_mistakes_to_watch_for": [
            "Counting the starting number as the first jump.",
            "Forgetting to add the leftover amount after making ten.",
        ],
    },
    "Reading & Comprehension": {
        "how_schools_teach_this": (
            "Teachers model finding clue words, then connect each clue to a "
            "detail in the passage before answering."
        ),
        "common_mistakes_to_watch_for": [
            "Choosing an answer that is not supported by the passage.",
            "Mixing up what happened first and what happened next.",
        ],
    },
    "Grammar & Writing": {
        "how_schools_teach_this": (
            "Teachers identify who or what a sentence is about, then find "
            "the action and describing words."
        ),
        "common_mistakes_to_watch_for": [
            "Calling a describing word the noun.",
            "Forgetting an end mark when fixing a sentence.",
        ],
    },
    "Spelling, Phonics & Vocabulary": {
        "how_schools_teach_this": (
            "Teachers say a word slowly, tap its sounds, and connect each "
            "sound to a letter or letter team."
        ),
        "common_mistakes_to_watch_for": [
            "Leaving out a sound when spelling the whole word.",
            "Choosing a vowel by its name instead of its sound.",
        ],
    },
    "Science": {
        "how_schools_teach_this": (
            "Teachers identify what happens first as the cause, then observe "
            "and describe the result as the effect."
        ),
        "common_mistakes_to_watch_for": [
            "Mixing up the cause and the effect.",
            "Changing more than one thing during a simple test.",
        ],
    },
    "Social Studies": {
        "how_schools_teach_this": (
            "Teachers place events in time order and use words such as first, "
            "next, and then to explain the sequence."
        ),
        "common_mistakes_to_watch_for": [
            "Putting events in story order instead of time order.",
            "Skipping an event between the beginning and the end.",
        ],
    },
}

DEMO_CELEBRATION_THEMES = {
    "princess": ["👑", "🏰", "🪄", "✨"],
    "dinosaur": ["🦖", "🦕", "🥚", "🌿"],
    "space": ["🚀", "🪐", "🌙", "⭐"],
    "gaming": ["🎮", "🕹️", "👾", "🏆"],
    "animals": ["🐾", "🐶", "🐱", "🦋"],
}

EMOJI_BURST_POSITIONS = [
    (-44, -33), (-22, -39), (0, -44), (23, -38), (44, -30),
    (-46, -8), (-24, -13), (24, -11), (46, 0), (-45, 17),
    (-23, 21), (23, 19), (44, 29), (-31, 35), (0, 40), (32, 34),
]


def reading_instructions_for_grade(grade):
    if grade in ("Kindergarten", "1st Grade"):
        return (
            "Use very short sentences with exactly 5–7 words each. Use common "
            "sight words and simple words. Put one sentence on each line. "
            "Avoid long paragraphs and adult or AI jargon."
        )
    if grade in ("2nd Grade", "3rd Grade"):
        return (
            "Use short, clear sentences with familiar words. Put one sentence "
            "on each line and use small numbered steps. Avoid long paragraphs "
            "and adult or AI jargon."
        )
    return (
        "Use slightly richer but still familiar vocabulary and short sentences. "
        "Put one sentence on each line. Finish with a highlighted Markdown "
        "blockquote in this format: > **Word of the Day: Term** — a simple "
        "definition. Avoid long paragraphs and adult or AI jargon."
    )


def demo_explanation_for_grade(grade):
    if grade in ("Kindergarten", "1st Grade"):
        return (
            "Let's solve eight plus five today.\n\n"
            "1. Start with eight stars on paper.\n"
            "2. Now, add two more stars.\n"
            "3. How many stars make ten?\n"
            "4. Count the stars that are left.\n"
            "5. Can you find what comes next?\n\n"
            "Tell me how you found your answer."
        )
    if grade in ("2nd Grade", "3rd Grade"):
        return (
            "Let's solve 8 + 5 together.\n\n"
            "1. Start with eight. Add two to make ten.\n"
            "2. How many are left from the five?\n"
            "3. Add those to ten. What total do you get?\n\n"
            "Explain how you counted."
        )
    return (
        "Let's solve 8 + 5 with a useful strategy.\n\n"
        "1. Start with 8. Take 2 from 5.\n"
        "2. How many remain? Add them to 10.\n"
        "3. Find the total, then explain your reasoning.\n\n"
        "> **Word of the Day: Strategy** — a plan that helps solve a problem."
    )


def demo_explanation_for_subject(grade, subject):
    if subject == "Math":
        return demo_explanation_for_grade(grade)

    reading_level = (
        "early"
        if grade in ("Kindergarten", "1st Grade")
        else "middle"
        if grade in ("2nd Grade", "3rd Grade")
        else "upper"
    )
    explanations = {
        "Reading & Comprehension": {
            "early": (
                "First, rabbit finds a red hat.\n"
                "When rain comes, rabbit shares it.\n"
                "Then, its friend stays dry.\n\n"
                "1. Find the word “first” in the story.\n"
                "2. Find what happens next in the story.\n"
                "3. What happened after the rain began?\n"
                "4. Tell how the clues help you.\n"
                "5. Can you retell the story?\n\n"
                "Tell me what you noticed."
            ),
            "middle": (
                "A rabbit finds a red hat. When rain comes, it shares the hat. "
                "Then its friend stays dry.\n\n"
                "1. Find the clue words first, when, and then.\n"
                "2. Use them to follow the story events.\n"
                "3. What changes after the rain begins?\n\n"
                "Which clue helped you most?"
            ),
            "upper": (
                "A rabbit finds a red hat. When rain comes, it shares the hat. "
                "Then its friend stays dry.\n\n"
                "1. Notice how first, when, and then organize events.\n"
                "2. Use story details to explain the rabbit's choice.\n"
                "3. What evidence supports your idea?\n\n"
                "> **Word of the Day: Evidence** — details that help prove an idea."
            ),
        },
        "Grammar & Writing": {
            "early": (
                "The bright bird sings each morning.\n\n"
                "1. Find the word naming something.\n"
                "2. Find the bird's action word.\n"
                "3. Find a word that describes.\n"
                "4. Add a period at the end.\n"
                "5. Read your own sentence aloud.\n\n"
                "Tell me how it sounds."
            ),
            "middle": (
                "Look at this sentence: The bright bird sings each morning.\n\n"
                "1. Find bird, the naming word.\n"
                "2. Find sings, the action word.\n"
                "3. Find bright, the describing word.\n"
                "4. Check that the sentence ends with a period.\n\n"
                "Can you make a new sentence?"
            ),
            "upper": (
                "Look at this sentence: The bright bird sings each morning.\n\n"
                "1. Bird is the noun, or naming word.\n"
                "2. Sings is the verb that shows action.\n"
                "3. Bright is an adjective describing the bird.\n"
                "4. Check the ending mark and read it aloud.\n\n"
                "> **Word of the Day: Adjective** — a word that describes a noun."
            ),
        },
        "Spelling, Phonics & Vocabulary": {
            "early": (
                "Let's tap each sound in cat.\n\n"
                "1. First, stretch the word out slowly.\n"
                "2. Listen for three different sounds.\n"
                "3. Now, find the middle vowel sound.\n"
                "4. Tap each sound before choosing letters.\n"
                "5. Which letter could fit the blank?\n\n"
                "Try the silly cat-in-a-hat trick."
            ),
            "middle": (
                "The word ship begins with the blend sh.\n\n"
                "1. Say ship slowly and listen closely.\n"
                "2. Hear sh, then the vowel i.\n"
                "3. Finish with the final sound, p.\n"
                "4. Put the sound parts together again.\n\n"
                "Which sound part was easiest to hear?"
            ),
            "upper": (
                "Let's explore the word brave.\n\n"
                "1. Brave means facing something difficult with courage.\n"
                "2. A synonym has a similar meaning.\n"
                "3. Courageous is a synonym for brave.\n"
                "4. Use the sentence to check meaning.\n\n"
                "> **Word of the Day: Synonym** — a word with a similar meaning."
            ),
        },
        "Science": {
            "early": (
                "A towel touches the water.\n"
                "Watch what happens right after.\n\n"
                "1. Ask an adult to help.\n"
                "2. Put one towel corner in water.\n"
                "3. Watch the water move upward.\n"
                "4. What changed on the towel?\n"
                "5. Tell what happened first here.\n\n"
                "Use only a little water."
            ),
            "middle": (
                "A paper towel can pull water upward.\n\n"
                "1. With an adult, place its corner in shallow water.\n"
                "2. Watch what happens to the wet spot.\n"
                "3. The touch is the cause; the change is the effect.\n\n"
                "What do you notice?"
            ),
            "upper": (
                "A paper towel can pull water upward through tiny spaces.\n\n"
                "1. With an adult, place one corner in shallow water.\n"
                "2. Observe how far the wet area travels.\n"
                "3. The contact is the cause; the movement is an effect.\n\n"
                "> **Word of the Day: Observe** — to look closely and notice."
            ),
        },
        "Social Studies": {
            "early": (
                "Neighbors plan a bridge first.\n"
                "Workers build the bridge next.\n"
                "Then, neighbors cross the river.\n\n"
                "1. Find what happened first here.\n"
                "2. See what happened next here.\n"
                "3. Put these events in order.\n"
                "4. Tell why the bridge helps.\n\n"
                "What would you like to know?"
            ),
            "middle": (
                "Neighbors planned a bridge. Workers built it. Then people crossed the river.\n\n"
                "1. Put the events in time order.\n"
                "2. Notice how one event led to another.\n"
                "3. Why might the bridge help the town?\n\n"
                "What clue helped you?"
            ),
            "upper": (
                "Neighbors planned a bridge. Workers built it. Then people crossed the river.\n\n"
                "1. Use the timeline words to order events.\n"
                "2. Think about why the bridge mattered to the town.\n"
                "3. What changed after it was built?\n\n"
                "> **Word of the Day: Timeline** — events shown in time order."
            ),
        },
    }
    return explanations[subject][reading_level]


def demo_spelling_data_for_grade(grade):
    if grade in ("Kindergarten", "1st Grade"):
        return {
            "visual_diagram": {
                "kind": "word_helper",
                "title": "Tap the sounds in cat",
                "items": [
                    {"label": "/k/ sound", "text": "c", "category": "consonant"},
                    {"label": "/ă/ sound", "text": "a", "category": "vowel"},
                    {"label": "/t/ sound", "text": "t", "category": "consonant"},
                ],
            },
            "questions": [
                {"format": "concept", "question": "Which vowel fills c_t to make a pet?", "options": ["a", "e", "i", "o"], "correct_index": 0, "hint": "Say the short word slowly."},
                {"format": "concept", "question": "Which vowel fills h_t to make something you wear?", "options": ["a", "e", "i", "o"], "correct_index": 0, "hint": "Listen for the short vowel in hat."},
                {"format": "concept", "question": "Which vowel fills m_p to name a drawing of places?", "options": ["a", "e", "i", "o"], "correct_index": 0, "hint": "Say map slowly and listen for its middle sound."},
            ],
            "worksheet_problems": [
                {"format": "concept", "question": "Fill the missing short-a vowel: c_t", "answer": "a"},
                {"format": "concept", "question": "Fill the missing short-a vowel: h_t", "answer": "a"},
                {"format": "concept", "question": "Fill the missing short-a vowel: m_p", "answer": "a"},
                {"format": "concept", "question": "Fill the missing short-a vowel: b_g", "answer": "a"},
                {"format": "concept", "question": "Fill the missing short-a vowel: f_n", "answer": "a"},
            ],
            "home_activity": "",
        }
    if grade in ("2nd Grade", "3rd Grade"):
        return {
            "visual_diagram": {
                "kind": "word_helper",
                "title": "Build the word ship",
                "items": [
                    {"label": "Blend", "text": "sh", "category": "blend"},
                    {"label": "Vowel", "text": "i", "category": "vowel"},
                    {"label": "Consonant", "text": "p", "category": "consonant"},
                ],
            },
            "questions": [
                {"format": "concept", "question": "Which letter pair starts ship?", "options": ["sh", "ch", "th", "wh"], "correct_index": 0, "hint": "Say the first sound part aloud."},
                {"format": "concept", "question": "Which word begins with the sh sound?", "options": ["ship", "chip", "thin", "whip"], "correct_index": 0, "hint": "Listen for the two letters that make one sound."},
                {"format": "concept", "question": "Which pair fills __ut to make the word shut?", "options": ["sh", "ch", "wh", "th"], "correct_index": 0, "hint": "Say the first sound in shut."},
            ],
            "worksheet_problems": [
                {"format": "concept", "question": "Add the missing blend: __ip", "answer": "sh"},
                {"format": "concept", "question": "Add the missing sh sound: __op", "answer": "sh"},
                {"format": "concept", "question": "Add the missing sh sound: __ut", "answer": "sh"},
                {"format": "concept", "question": "Add the missing sh sound: __ell", "answer": "sh"},
                {"format": "concept", "question": "Add the missing sh sound: __ed", "answer": "sh"},
            ],
            "home_activity": "",
        }
    return {
        "visual_diagram": {
            "kind": "word_helper",
            "title": "Word to meaning to example",
            "items": [
                {"label": "Word", "text": "brave", "category": "word"},
                {"label": "Meaning", "text": "Facing difficulty with courage", "category": "meaning"},
                {"label": "Synonym", "text": "courageous", "category": "example"},
                {"label": "Example", "text": "The brave explorer tried again.", "category": "example"},
            ],
        },
        "questions": [
            {"format": "concept", "question": "What does brave most nearly mean?", "options": ["Showing courage", "Feeling sleepy", "Moving quickly", "Speaking softly"], "correct_index": 0, "hint": "Look for the meaning about facing something hard."},
            {"format": "concept", "question": "Which word is a synonym for brave?", "options": ["courageous", "careful", "quiet", "tired"], "correct_index": 0, "hint": "Choose a word with a similar meaning."},
            {"format": "concept", "question": "Which sentence uses brave correctly?", "options": ["The brave hiker crossed the small stream.", "The brave pillow was soft.", "She brave the blue color.", "A brave means a kind of shoe."], "correct_index": 0, "hint": "Find the sentence about facing a challenge."},
        ],
        "worksheet_problems": [
            {"format": "concept", "question": "Write a kid-friendly meaning for brave.", "answer": "Facing something difficult with courage."},
            {"format": "concept", "question": "Write one synonym for brave.", "answer": "Courageous or bold."},
            {"format": "concept", "question": "Choose the synonym: brave or sleepy.", "answer": "Brave."},
            {"format": "concept", "question": "Complete the sentence: The ___ explorer kept going.", "answer": "brave"},
            {"format": "concept", "question": "Write a sentence using brave.", "answer": "Answers will vary; it should use brave correctly."},
        ],
        "home_activity": "",
    }


def subject_guidance_for_selection(subject):
    if subject == "Auto-Detect":
        guidance = "\n".join(
            f"- {name}: {instructions}"
            for name, instructions in SUBJECT_GUIDANCE.items()
        )
        return (
            "First identify the best matching subject from the homework. "
            "Use the matching subject rules below, then return that subject "
            "name in the JSON field `subject`.\n"
            f"{guidance}"
        )
    return SUBJECT_GUIDANCE[subject]


def build_lesson_prompt(
    grade,
    interest,
    homework_details,
    selected_subject,
):
    guidance = subject_guidance_for_selection(selected_subject)
    if selected_subject == "Math":
        math_rules = (
            "If the detected subject is Math, keep all three practice "
            "questions and five worksheet problems on the exact source skill, "
            "operation, and number range. Use one consistent question format "
            "that matches the source: equation, number_words, themed, or "
            "concept. A place-value task such as 10 more/less than a "
            "three-digit number must stay on that relationship and keep "
            "three-digit base numbers in every item."
        )
    elif selected_subject == "Auto-Detect":
        math_rules = (
            "If the detected subject is Math, apply the exact-skill and "
            "number-range rules above. For other subjects, use the exact "
            "source task format and keep the same narrow topic, skill, and "
            "difficulty in all practice and worksheet items."
        )
    else:
        math_rules = (
            "For non-math subjects, use the exact source task format for all "
            "three interactive questions and all five worksheet problems."
        )

    return f"""
You are a warm, patient elementary-school tutor helping a parent explain homework to a child.
The child's grade: {grade}
The child's favorite interest: {interest or "not specified"}
Requested subject: {selected_subject}
Homework problem or passage: {homework_details}

First inspect the supplied homework text and/or uploaded image. Extract the
specific topic, core skill, observed difficulty level, and original task
format into `homework_analysis`. Describe the narrow topic and skill rather
than only the broad subject. Describe difficulty with concrete grade-relative
details and describe the task format as it appears (for example: direct
equation, number-word equation, short word problem, fill-in-the-blank,
unscramble, or short response). For Math, explicitly name the operation or
relationship, operand digit widths, and number range in `core_skill`. For
literacy, name the exact target word, letter pattern, sound, grammar feature,
or passage clue. For Science and Social Studies, name the exact phenomenon,
organism, event, place, or sequence in `topic`.
Do not infer hidden or unreadable details.

Treat the uploaded image and homework text as private student work. If an
image contains a child's full name, a teacher's name, or a school name,
strictly ignore it and never repeat or mention it. Never repeat email
addresses, phone numbers, street addresses, or other identifying details.
Refer to people and places generically when needed.

Choose and teach the requested subject using these directions:
{guidance}

The explanation must strictly follow these grade-level reading rules:
{reading_instructions_for_grade(grade)}
Use a few small numbered steps. Keep sentences short, clear, encouraging,
and appropriate for the child's grade. Do not use adult or AI jargon.
Do not reveal the final answer at the beginning; guide the child to reason it out.

Create exactly 3 interactive multiple-choice questions and exactly 5 fresh
printable worksheet problems that practice the exact topic, core skill,
difficulty, operation, and number range extracted from the source. For each
question and worksheet problem, copy `topic`, `core_skill` as `skill`, and
`difficulty_level` exactly from `homework_analysis`; do not paraphrase or
broaden them. Keep all eight items on the same task format and challenge
level. For place-value tasks, every item
must use the same more/less relationship and three-digit base-number range;
never substitute single-digit equations. For literacy, keep the same target
word or phonics/grammar/reading feature in every item. Do not copy the source
problem verbatim or add unrelated generic filler. Tailor wording and suitable
examples to the child's grade and interest without changing the assessed
skill. Provide an accurate Parent
Answer Key; independently check each answer against its problem. Also create
a `parent_cheat_sheet` tailored to the extracted skill and grade, with a brief
`how_schools_teach_this` explanation and 2–4 specific
`common_mistakes_to_watch_for`. Keep parent guidance separate from the child's
five worksheet problems.
Set every `worksheet_problems[].format` to the exact same concise format
description as `homework_analysis.format`; do not use a generic placeholder.
Order the interactive questions from easiest to slightly more challenging.
Give every interactive question exactly 4 distinct choices, one correct
zero-based correct_index, and three progressive hints plus an
`another_way` explanation. Every hint and `another_way` must follow the
selected grade's reading rules and naturally connect to the child's favorite
interest; if the interest is blank, use familiar everyday objects.
Hint 1 must encourage the child and include an `eliminate_option_index` for
one incorrect choice (never the correct choice). Hint 2 must explain the same
concept in a completely different, simpler way using concrete objects or a
visual letter/number breakdown. Hint 3 must walk through clear steps up to,
but not state, the final answer so the child can choose confidently.
`another_way` must be a distinct alternate explanation, not a copy of Hint 2,
and must not reveal the correct choice.
Connect to the child's interest only when it fits the lesson.
{math_rules}
For Math worksheet problems, use the same task format identified in
homework_analysis.format for all five problems. For the interactive questions,
use `concept` for place-value changes, `number_words` for number-word
equations, `equation` for numeric equations, and `themed` only for source
word problems. Use one matching format for all three and never change the
Math skill's operation, operand widths, or number range.
For a non-math subject, every practice question and worksheet problem must
belong to that subject and repeat the specific source topic and skill; never
use unrelated examples from the same broad subject.

Return a visual_diagram object with a short title, 2–8 items, and exactly
these fields on each item: label, text, category. The app creates colorful,
question-specific SVG art in Python from the validated topic and problem data;
do not include SVG in the JSON. Do not put an answer or correct option into
diagram item text.
For each practice question and worksheet problem, also return a concise
`visual_data` object with `kind`, `picture_clue`, and 2–5 `items` containing
only `label`, `text`, and `category`. Use the exact words, numbers, places,
events, or stages from that item and the source homework; never invent visual
details. The app validates this data and draws the SVG in Python. `picture_clue`
must be a short source-grounded concrete noun for Kindergarten/1st Grade
Reading and Spelling/Phonics when one is present; otherwise use an empty string.
Keep Math visual data faithful to the exact operands or place-value relationship.
Do not put a correct choice, completed spelling, or final answer into visual
text. For a missing-letter task, keep the blank visible and let the picture act
only as a clue.
Use `cycle` with `stage` items for life-cycle lessons, `map_path` with `place`,
`direction`, or `event` items for map tasks, and `timeline` with `event` items
for Social Studies sequences. Use `sentence_parts` categories noun, verb,
adjective, punctuation, or other for Grammar. Keep labels and text short and
plain; do not include SVG markup.
Use the required diagram kind and category names:
- Math equation: categories number, operator, or unknown. Math number_line: categories number, jump, or unknown.
- Reading & Comprehension: kind clue_words; categories clue or detail.
- Grammar & Writing: kind sentence_parts; categories noun, verb, adjective, punctuation, or other.
- Spelling, Phonics & Vocabulary: kind word_helper; categories letter, vowel, consonant, blend, syllable, word, meaning, or example. Use letter tiles/sound boxes for spelling and phonics, or a Word → Meaning → Example sequence for vocabulary.
- Science: kind cause_effect with cause/effect/test categories, or cycle with stage categories.
- Social Studies: kind timeline with event categories, or map_path with place/direction/event categories.
Each item must contain short plain text, never HTML.
Set home_activity to a short, safe adult-supervised household observation for
Science; for other subjects use an empty string. Science activities must not
use heat, chemicals, sharp tools, electricity, tasting, or unsafe materials.

The JSON template below shows the exact array lengths. Replace every
angle-bracket placeholder with real content and required format names.
Return exactly 3 question objects and 5 worksheet objects.
{{
  "subject": "Choose exactly one: Math; Reading & Comprehension; Grammar & Writing; Spelling, Phonics & Vocabulary; Science; Social Studies",
  "explanation": "A Markdown step-by-step explanation",
  "homework_analysis": {{
    "topic": "The exact named topic from the source homework",
    "core_skill": "The specific skill shown in the source homework",
    "difficulty_level": "The observed, grade-relative challenge level",
    "format": "A concise description of the source task format"
  }},
  "parent_cheat_sheet": {{
    "how_schools_teach_this": "A brief, accurate teaching approach for this skill",
    "common_mistakes_to_watch_for": [
      "A specific likely mistake",
      "Another specific likely mistake"
    ]
  }},
  "visual_diagram": {{
    "kind": "subject-appropriate kind",
    "title": "Short visual title",
    "items": [
      {{"label": "Short label", "text": "Short safe text", "category": "allowed category"}},
      {{"label": "Short label", "text": "Short safe text", "category": "allowed category"}}
    ]
  }},
  "home_activity": "",
  "celebration_emojis": ["🚀", "🪐", "🌙", "⭐"],
  "questions": [
    {{
      "format": "<required format for Question 1>",
      "topic": "<exact copy of homework_analysis.topic>",
      "skill": "<exact copy of homework_analysis.core_skill>",
      "difficulty_level": "<exact copy of homework_analysis.difficulty_level>",
      "question": "A short subject-specific question",
      "options": ["Choice A", "Choice B", "Choice C", "Choice D"],
      "correct_index": 0,
      "hints": [
        {{"text": "Warm Hint 1 that rules out one wrong choice", "eliminate_option_index": 1}},
        {{"text": "A simpler, different Hint 2"}},
        {{"text": "A step-by-step Hint 3 that stops before the answer"}}
      ],
      "another_way": "A distinct, grade-level alternate explanation",
      "visual_data": {{
        "kind": "subject-appropriate kind",
        "picture_clue": "A short source-grounded picture clue, or empty string",
        "items": [
          {{"label": "Short label", "text": "A source-grounded clue, not the answer", "category": "allowed category"}},
          {{"label": "Short label", "text": "A source-grounded clue, not the answer", "category": "allowed category"}}
        ]
      }}
    }},
    {{
      "format": "<required format for Question 2>",
      "topic": "<exact copy of homework_analysis.topic>",
      "skill": "<exact copy of homework_analysis.core_skill>",
      "difficulty_level": "<exact copy of homework_analysis.difficulty_level>",
      "question": "A short subject-specific question",
      "options": ["Choice A", "Choice B", "Choice C", "Choice D"],
      "correct_index": 0,
      "hints": [
        {{"text": "Warm Hint 1 that rules out one wrong choice", "eliminate_option_index": 1}},
        {{"text": "A simpler, different Hint 2"}},
        {{"text": "A step-by-step Hint 3 that stops before the answer"}}
      ],
      "another_way": "A distinct, grade-level alternate explanation",
      "visual_data": {{"kind": "subject-appropriate kind", "picture_clue": "A source-grounded clue or empty string", "items": [{{"label": "Short label", "text": "Exact item detail", "category": "allowed category"}}, {{"label": "Short label", "text": "Exact item detail", "category": "allowed category"}}]}}
    }},
    {{
      "format": "<required format for Question 3>",
      "topic": "<exact copy of homework_analysis.topic>",
      "skill": "<exact copy of homework_analysis.core_skill>",
      "difficulty_level": "<exact copy of homework_analysis.difficulty_level>",
      "question": "A short subject-specific question",
      "options": ["Choice A", "Choice B", "Choice C", "Choice D"],
      "correct_index": 0,
      "hints": [
        {{"text": "Warm Hint 1 that rules out one wrong choice", "eliminate_option_index": 1}},
        {{"text": "A simpler, different Hint 2"}},
        {{"text": "A step-by-step Hint 3 that stops before the answer"}}
      ],
      "another_way": "A distinct, grade-level alternate explanation",
      "visual_data": {{"kind": "subject-appropriate kind", "picture_clue": "A source-grounded clue or empty string", "items": [{{"label": "Short label", "text": "Exact item detail", "category": "allowed category"}}, {{"label": "Short label", "text": "Exact item detail", "category": "allowed category"}}]}}
    }}
  ],
  "worksheet_problems": [
    {{"format": "Exactly the same source format as homework_analysis.format", "topic": "<exact homework_analysis.topic>", "skill": "<exact homework_analysis.core_skill>", "difficulty_level": "<exact homework_analysis.difficulty_level>", "question": "A fresh problem at the same skill and difficulty", "answer": "Verified parent answer", "visual_data": {{"kind": "subject-appropriate kind", "picture_clue": "A source-grounded clue or empty string", "items": [{{"label": "Short label", "text": "Exact item detail", "category": "allowed category"}}, {{"label": "Short label", "text": "Exact item detail", "category": "allowed category"}}]}}}},
    {{"format": "Exactly the same source format as homework_analysis.format", "topic": "<exact homework_analysis.topic>", "skill": "<exact homework_analysis.core_skill>", "difficulty_level": "<exact homework_analysis.difficulty_level>", "question": "A fresh problem at the same skill and difficulty", "answer": "Verified parent answer", "visual_data": {{"kind": "subject-appropriate kind", "picture_clue": "A source-grounded clue or empty string", "items": [{{"label": "Short label", "text": "Exact item detail", "category": "allowed category"}}, {{"label": "Short label", "text": "Exact item detail", "category": "allowed category"}}]}}}},
    {{"format": "Exactly the same source format as homework_analysis.format", "topic": "<exact homework_analysis.topic>", "skill": "<exact homework_analysis.core_skill>", "difficulty_level": "<exact homework_analysis.difficulty_level>", "question": "A fresh problem at the same skill and difficulty", "answer": "Verified parent answer", "visual_data": {{"kind": "subject-appropriate kind", "picture_clue": "A source-grounded clue or empty string", "items": [{{"label": "Short label", "text": "Exact item detail", "category": "allowed category"}}, {{"label": "Short label", "text": "Exact item detail", "category": "allowed category"}}]}}}},
    {{"format": "Exactly the same source format as homework_analysis.format", "topic": "<exact homework_analysis.topic>", "skill": "<exact homework_analysis.core_skill>", "difficulty_level": "<exact homework_analysis.difficulty_level>", "question": "A fresh problem at the same skill and difficulty", "answer": "Verified parent answer", "visual_data": {{"kind": "subject-appropriate kind", "picture_clue": "A source-grounded clue or empty string", "items": [{{"label": "Short label", "text": "Exact item detail", "category": "allowed category"}}, {{"label": "Short label", "text": "Exact item detail", "category": "allowed category"}}]}}}},
    {{"format": "Exactly the same source format as homework_analysis.format", "topic": "<exact homework_analysis.topic>", "skill": "<exact homework_analysis.core_skill>", "difficulty_level": "<exact homework_analysis.difficulty_level>", "question": "A fresh problem at the same skill and difficulty", "answer": "Verified parent answer", "visual_data": {{"kind": "subject-appropriate kind", "picture_clue": "A source-grounded clue or empty string", "items": [{{"label": "Short label", "text": "Exact item detail", "category": "allowed category"}}, {{"label": "Short label", "text": "Exact item detail", "category": "allowed category"}}]}}}}
  ]
}}
"""


def plain_text_for_speech(markdown_text):
    speech_text = re.sub(r"(?m)^\s*(?:\d+[.)]\s*|>\s*|#{1,6}\s*)", "", markdown_text)
    speech_text = re.sub(r"[*_`]", "", speech_text)
    return re.sub(r"\s+", " ", speech_text).strip()


def speech_voice_profile(interest):
    normalized_interest = interest.casefold()
    if any(
        keyword in normalized_interest
        for keyword in ("princess", "unicorn", "fairy", "fairytale", "magic")
    ):
        return {
            "voice_names": ["samantha", "victoria", "karen", "tessa", "zira", "female"],
            "pitch": 1.35,
            "rate": 0.94,
        }
    if any(
        keyword in normalized_interest
        for keyword in (
            "dinosaur", "dino", "monster", "space", "astronaut", "galaxy",
            "planet", "alien", "rocket",
        )
    ):
        return {
            "voice_names": ["daniel", "alex", "david", "mark", "male"],
            "pitch": 0.82,
            "rate": 0.98,
        }
    if any(
        keyword in normalized_interest
        for keyword in (
            "game", "gaming", "sport", "soccer", "football", "basketball",
            "baseball", "hockey", "tennis", "racing",
        )
    ):
        return {
            "voice_names": ["google us english", "zira", "samantha", "daniel", "alex"],
            "pitch": 1.18,
            "rate": 1.08,
        }
    return {
        "voice_names": ["karen", "samantha", "alex", "english"],
        "pitch": 1.0,
        "rate": 0.92,
    }


def read_aloud_component(markdown_text, interest, button_label="Read to Me"):
    speech_text = json.dumps(plain_text_for_speech(markdown_text))
    speech_text = (
        speech_text.replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )
    voice_profile = json.dumps(speech_voice_profile(interest))
    safe_button_label = html.escape(button_label, quote=True)
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <style>
    body {{ margin: 0; font-family: Arial, sans-serif; }}
    .speech-controls {{ display: flex; flex-wrap: wrap; gap: 0.6rem; }}
    button {{
      align-items: center;
      border: 0;
      border-radius: 999px;
      color: #ffffff;
      cursor: pointer;
      display: inline-flex;
      font-size: 1rem;
      font-weight: 800;
      gap: 0.55rem;
      padding: 0.6rem 1rem;
    }}
    #read-button {{ background: linear-gradient(100deg, #4f46e5, #9333ea); }}
    #stop-button {{ background: linear-gradient(100deg, #e11d48, #f97316); }}
    button:focus-visible {{ outline: 3px solid #0f172a; outline-offset: 3px; }}
    img {{ height: 24px; width: 24px; }}
  </style>
</head>
<body>
  <div class="speech-controls">
    <button id="read-button" type="button" aria-label="{safe_button_label}">
      <img src="https://fonts.gstatic.com/s/e/notoemoji/17.0/1f50a/32.png" alt="">
      {safe_button_label}
    </button>
    <button id="stop-button" type="button" aria-label="Stop reading">
      <img src="https://fonts.gstatic.com/s/e/notoemoji/17.0/23f9/32.png" alt="">
      Stop
    </button>
  </div>
  <script>
    const readButton = document.getElementById("read-button");
    const stopButton = document.getElementById("stop-button");
    const speechText = {speech_text};
    const voiceProfile = {voice_profile};

    function selectVoice(voices) {{
      const englishVoices = voices.filter(voice =>
        voice.lang && voice.lang.toLowerCase().startsWith("en")
      );
      for (const preferredName of voiceProfile.voice_names) {{
        const match = englishVoices.find(voice =>
          voice.name.toLowerCase().includes(preferredName)
        );
        if (match) return match;
      }}
      return englishVoices.find(voice => voice.default) || englishVoices[0] || voices[0];
    }}

    readButton.addEventListener("click", () => {{
      if (!("speechSynthesis" in window) || !("SpeechSynthesisUtterance" in window)) {{
        readButton.textContent = "Speech is not available in this browser.";
        return;
      }}
      window.speechSynthesis.cancel();
      const utterance = new SpeechSynthesisUtterance(speechText);
      const voice = selectVoice(window.speechSynthesis.getVoices());
      if (voice) utterance.voice = voice;
      utterance.pitch = voiceProfile.pitch;
      utterance.rate = voiceProfile.rate;
      window.speechSynthesis.speak(utterance);
    }});
    stopButton.addEventListener("click", () => {{
      if ("speechSynthesis" in window) window.speechSynthesis.cancel();
    }});
  </script>
</body>
</html>"""


def generate_with_retries(client, model, contents):
    retries = 0
    while True:
        try:
            return client.models.generate_content(
                model=model,
                contents=contents,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    max_output_tokens=8192,
                    system_instruction=GEMINI_SYSTEM_INSTRUCTION,
                ),
            )
        except errors.APIError as exc:
            if exc.code != 503 or retries >= MAX_API_RETRIES:
                raise
            retries += 1
            time.sleep(RETRY_PAUSE_SECONDS)


def generate_lesson(client, contents):
    try:
        return generate_with_retries(client, MODEL_NAME, contents), MODEL_NAME
    except errors.APIError as exc:
        if exc.code != 503:
            raise

    fallback_errors = []
    for fallback_model in FALLBACK_MODEL_NAMES:
        try:
            return (
                generate_with_retries(client, fallback_model, contents),
                fallback_model,
            )
        except errors.APIError as exc:
            if exc.code not in (404, 503):
                raise
            fallback_errors.append(exc)

    if not fallback_errors:
        raise RuntimeError("No Gemini fallback models are configured.")
    raise fallback_errors[-1]


def generate_parsed_lesson(
    client,
    contents,
    grade,
    requested_subject,
    homework_details="",
):
    last_error = None
    for attempt in range(2):
        request_contents = contents
        if attempt:
            request_contents = list(contents)
            request_contents[0] = (
                f"{contents[0]}\n\n"
                "Retry: return one complete, valid JSON lesson. Include all required "
                "fields, exactly four distinct choices per practice question, three "
                "progressive hints, and exact copies of the analyzed topic, skill, "
                "and difficulty level in every practice and worksheet item. Every "
                "item must match the source topic, task format, and difficulty; "
                "Math must also preserve the operation and number range. Do not "
                "insert generic or off-topic filler."
            )
        response, model_used = generate_lesson(client, request_contents)
        if not isinstance(response.text, str) or not response.text.strip():
            last_error = ValueError("Gemini returned an empty lesson.")
            continue
        try:
            lesson = parse_lesson_response(
                response.text,
                grade,
                requested_subject,
                homework_details,
            )
        except ValueError as exc:
            last_error = exc
            continue
        return lesson, model_used

    raise ValueError(
        f"Gemini could not provide a usable lesson after one retry: {last_error}"
    ) from last_error


def normalize_practice_question(question, subject):
    options = question.get("options")
    correct_index = question.get("correct_index")
    if (
        not isinstance(options, list)
        or type(correct_index) is not int
        or not 0 <= correct_index < len(options)
        or not isinstance(options[correct_index], str)
        or not options[correct_index].strip()
    ):
        raise ValueError("A practice question must include its correct answer choice.")

    correct_answer = options[correct_index].strip()
    unique_options = []
    for option in options:
        if isinstance(option, str) and option.strip():
            cleaned_option = option.strip()
            if cleaned_option not in unique_options:
                unique_options.append(cleaned_option)

    if correct_answer not in unique_options:
        raise ValueError("A practice question's correct choice is invalid.")
    if len(unique_options) > 4:
        if correct_answer in unique_options[:4]:
            unique_options = unique_options[:4]
        else:
            unique_options = unique_options[:3] + [correct_answer]

    fallback_choices = (
        "Not sure yet",
        "Let's look again",
        "Try another clue",
        "Think it through",
    )
    for fallback_choice in fallback_choices:
        if len(unique_options) == 4:
            break
        if fallback_choice not in unique_options:
            unique_options.append(fallback_choice)
    while len(unique_options) < 4:
        unique_options.append(f"Try another idea ({len(unique_options) + 1})")

    question["options"] = unique_options
    question["correct_index"] = unique_options.index(correct_answer)

    fallback_guidance = {
        "Math": (
            "Picture the numbers as small groups. Count or change one group at a time.",
            "First read the numbers. Next use the operation or pattern. Compare the choices, then pick the one that fits.",
            "Imagine the numbers as blocks you can move. What would you move first?",
        ),
        "Reading & Comprehension": (
            "Look back at one short part of the text. Which choice matches its clue?",
            "First find a clue in the text. Next check what it says. Compare the choices, then pick the one the text supports.",
            "Retell the important part in your own words, then find the choice that matches.",
        ),
        "Grammar & Writing": (
            "Say the sentence aloud. Listen for the word doing the job the question asks about.",
            "First read the sentence. Next find the word part named in the question. Check each choice's job, then pick the match.",
            "Imagine the sentence as a team. Each word has a job; look for the word with the right job.",
        ),
        "Spelling, Phonics & Vocabulary": (
            "Say the word slowly. Listen for each sound and tap one box for each sound.",
            "First say the word slowly. Next listen to each sound. Match the sounds to the letters, then pick the best choice.",
            "Picture the word as letter tiles. Say each part, then find the choice that matches.",
        ),
        "Science": (
            "Picture the test. Notice what you do first and what changes next.",
            "First identify what changed. Next compare it with what you did. Check which choice matches what you observed.",
            "Tell what happened before and after the test. Then look for the choice that fits.",
        ),
        "Social Studies": (
            "Picture the events on a path. Find what happened first, then what came next.",
            "First find the event or clue. Next think about its place in the story. Compare the choices, then pick the one that fits.",
            "Retell the events in order. Which choice matches the part the question asks about?",
        ),
    }
    hint_two, hint_three, another_way = fallback_guidance[subject]
    fallback_hints = (
        "Nice try! Let's look for one clue together.",
        hint_two,
        hint_three,
    )
    source_hints = question.get("hints")
    source_hints = source_hints if isinstance(source_hints, list) else []
    normalized_hints = []
    for hint_number, fallback_text in enumerate(fallback_hints):
        source_hint = (
            source_hints[hint_number]
            if hint_number < len(source_hints)
            and isinstance(source_hints[hint_number], dict)
            else {}
        )
        hint_text = source_hint.get("text")
        if not isinstance(hint_text, str) or not hint_text.strip() or len(hint_text) > 400:
            hint_text = fallback_text
        normalized_hint = {"text": hint_text}
        if hint_number == 0:
            eliminated_index = source_hint.get("eliminate_option_index")
            if (
                type(eliminated_index) is not int
                or not 0 <= eliminated_index < len(unique_options)
                or eliminated_index == question["correct_index"]
            ):
                eliminated_index = next(
                    index
                    for index in range(len(unique_options))
                    if index != question["correct_index"]
                )
            normalized_hint["eliminate_option_index"] = eliminated_index
        normalized_hints.append(normalized_hint)
    question["hints"] = normalized_hints

    alternate_explanation = question.get("another_way")
    if (
        not isinstance(alternate_explanation, str)
        or not alternate_explanation.strip()
        or len(alternate_explanation) > 600
    ):
        question["another_way"] = another_way

def number_words_to_int(words):
    total = 0
    current = 0
    saw_number = False
    for word in words:
        if word == "and":
            continue
        if word in NUMBER_WORD_VALUES:
            current += NUMBER_WORD_VALUES[word]
            saw_number = True
        elif word == "hundred":
            current = max(current, 1) * 100
            saw_number = True
        elif word == "thousand":
            total += max(current, 1) * 1000
            current = 0
            saw_number = True
        else:
            return None
    value = total + current
    return value if saw_number and value <= 9999 else None


def extract_math_number_mentions(text):
    tokens = list(re.finditer(r"\d+|[a-z]+", text.casefold()))
    mentions = []
    index = 0
    while index < len(tokens):
        token = tokens[index].group()
        if token.isdigit():
            value = int(token)
            if value <= 9999:
                mentions.append((value, tokens[index].start(), tokens[index].end()))
            index += 1
            continue
        if token not in NUMBER_WORD_VALUES:
            index += 1
            continue

        words = []
        cursor = index
        while cursor < len(tokens):
            current = tokens[cursor].group()
            if cursor > index and not re.fullmatch(
                r"[\s-]+",
                text[tokens[cursor - 1].end() : tokens[cursor].start()],
            ):
                break
            if current in NUMBER_WORD_VALUES or current == "hundred" or current == "thousand":
                words.append(current)
                cursor += 1
            elif (
                current == "and"
                and cursor + 1 < len(tokens)
                and re.fullmatch(
                    r"[\s-]+",
                    text[tokens[cursor].end() : tokens[cursor + 1].start()],
                )
                and (
                    tokens[cursor + 1].group() in NUMBER_WORD_VALUES
                    or tokens[cursor + 1].group() in {"hundred", "thousand"}
                )
            ):
                words.append(current)
                cursor += 1
            else:
                break

        value = number_words_to_int(words)
        if value is not None:
            mentions.append((value, tokens[index].start(), tokens[cursor - 1].end()))
            index = cursor
        else:
            index += 1
    return mentions


def extract_math_operation_and_operands(text):
    mentions = extract_math_number_mentions(text)
    if len(mentions) < 2:
        return None

    if re.search(
        r"\b(?:how many|how much)\s+(?:more|less|fewer)\b"
        r"|\bdifference between\b",
        text.casefold(),
    ):
        return "-", mentions[0][0], mentions[1][0]

    comparative = re.search(
        r"\b(more|greater|less|fewer)\s+than\b",
        text.casefold(),
    )
    if comparative:
        before = [mention for mention in mentions if mention[2] <= comparative.start()]
        after = [mention for mention in mentions if mention[1] >= comparative.end()]
        if before and after:
            operator = "+" if comparative.group(1) in {"more", "greater"} else "-"
            return operator, after[0][0], before[-1][0]

    operator_patterns = (
        (
            re.compile(
                r"\+|\bplus\b|\badd(?:ed|s|ition)?\b",
                re.IGNORECASE,
            ),
            "+",
        ),
        (
            re.compile(
                r"−|(?<![A-Za-z])-(?![A-Za-z])|\bminus\b"
                r"|\bsubtract(?:ed|s|ion)?\b|\btake(?:s|n)?\s+away\b"
                r"|\bgave\b|\blost\b|\beaten\b|\bremoved\b|\bused\b"
                r"|\bfewer\b|\bleft\b|\bless\b",
                re.IGNORECASE,
            ),
            "-",
        ),
        (
            re.compile(
                r"×|\*|(?<![A-Za-z])x(?![A-Za-z])|\btimes\b"
                r"|\bmultiplication\b|\bmultiply(?:ing|ied)?\b",
                re.IGNORECASE,
            ),
            "*",
        ),
        (
            re.compile(
                r"÷|/|\bdivision\b|\bdivide(?:d|s)?\b|\bdivided by\b",
                re.IGNORECASE,
            ),
            "/",
        ),
    )
    for pattern, operator in operator_patterns:
        for match in pattern.finditer(text):
            left = [mention for mention in mentions if mention[2] <= match.start()]
            right = [mention for mention in mentions if mention[1] >= match.end()]
            if left and right:
                return operator, left[-1][0], right[0][0]

    normalized = text.casefold()
    if re.search(
        r"\b(?:minus|subtract|fewer|less|gave|lost|eat|eats|ate|eaten|"
        r"removed|used|take away|left)\b",
        normalized,
    ):
        operator = "-"
    elif re.search(r"\b(?:times|multiply|multiplication)\b", normalized):
        operator = "*"
    elif re.search(r"\b(?:divide|division|divided)\b", normalized):
        operator = "/"
    elif re.search(
        r"\b(?:plus|add|added|addition|sum|altogether|in all|total|more)\b",
        normalized,
    ):
        operator = "+"
    else:
        return None

    if re.search(r"\b(?:more|greater|fewer|less)\s+than\b", normalized):
        return operator, mentions[1][0], mentions[0][0]
    return operator, mentions[0][0], mentions[1][0]


def topic_anchor_from_text(text):
    stop_words = {
        "about",
        "a",
        "an",
        "and",
        "as",
        "at",
        "basic",
        "chapter",
        "children",
        "concept",
        "by",
        "for",
        "from",
        "grade",
        "identify",
        "in",
        "introduction",
        "lesson",
        "of",
        "on",
        "parts",
        "practice",
        "question",
        "simple",
        "sentence",
        "sentences",
        "skill",
        "speech",
        "the",
        "student",
        "study",
        "subject",
        "to",
        "topic",
        "understanding",
        "using",
        "with",
        "worksheet",
        "math",
        "science",
        "reading",
        "comprehension",
        "grammar",
        "writing",
        "spelling",
        "phonics",
        "vocabulary",
        "social",
        "studies",
        "word",
        "words",
    }
    token = next(
        (
            token
            for token in re.findall(r"[a-z0-9]+", text.casefold())
            if len(token) > 2 and token not in stop_words
        ),
        "",
    )
    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"
    if token.endswith("s") and not token.endswith("ss") and len(token) > 3:
        return token[:-1]
    return token


SCIENCE_SKILL_PATTERNS = (
    ("life cycle", r"\blife[- ]cycles?\b|\blifecycle\b|\bstages?\b|\bmetamorphosis\b"),
    ("cause and effect", r"\bcause\b|\beffect\b|\bbecause\b|\bresult(?:s|ed)?\b"),
    ("habitat", r"\bhabitat\b|\becosystem\b|\blives?\b"),
    ("food chain", r"\bfood[- ]chain\b|\bpredator\b|\bprey\b"),
    ("experiment", r"\bexperiment\b|\btest\b|\bobserve\b|\bobservation\b"),
    ("matter", r"\bsolid\b|\bliquid\b|\bgas\b|\bstates? of matter\b"),
    ("plant parts", r"\bplant\b|\broot\b|\bstem\b|\bleaf\b|\bflower\b"),
)
SOCIAL_STUDIES_SKILL_PATTERNS = (
    ("timeline", r"\btimeline\b|\bchronolog\w*\b|\bfirst\b|\bnext\b|\bbefore\b|\bafter\b"),
    ("maps", r"\bmap\b|\bcompass\b|\bdirection\b|\blegend\b"),
    ("community", r"\bcommunity\b|\bneighbor\b|\blocal\b"),
    ("civics", r"\bgovernment\b|\bcitizen\b|\blaw\b|\brule\b"),
    ("history", r"\bhistory\b|\bhistorical\b|\bpast\b|\bevent\b|\byear\b"),
)


def infer_homework_skill_profile(homework_details, homework_analysis, subject):
    source = homework_details if isinstance(homework_details, str) else ""
    core_skill = homework_analysis["core_skill"]
    task_format = homework_analysis["format"]
    topic = homework_analysis.get("topic", core_skill)
    combined = f"{source} {topic} {core_skill} {task_format}".casefold()

    if subject == "Math":
        offset_match = re.search(
            r"\b(10|100|ten|one hundred)\s*(?:more|greater|less|fewer)\b"
            r"|\b(?:more|greater|less|fewer)\s+than\s+(10|100|ten|one hundred)\b",
            combined,
        )
        if offset_match:
            explicit_digits = re.search(
                r"\b(1|2|3|4|5|6|7|8|9|one|two|three|four|five|six|seven|eight|nine)"
                r"[- ]digit\b",
                combined,
            )
            digit_names = {
                "one": 1,
                "two": 2,
                "three": 3,
                "four": 4,
                "five": 5,
                "six": 6,
                "seven": 7,
                "eight": 8,
                "nine": 9,
            }
            digit_count = None
            if explicit_digits:
                digit_count = int(
                    explicit_digits.group(1)
                    if explicit_digits.group(1).isdigit()
                    else digit_names[explicit_digits.group(1)]
                )
            else:
                source_values = [
                    int(value)
                    for value in re.findall(r"\b\d{3,4}\b", combined)
                ]
                source_values.extend(
                    value
                    for value, _, _ in extract_math_number_mentions(combined)
                    if value >= 100
                )
                if source_values:
                    digit_count = max(len(str(value)) for value in source_values)

            directions = set()
            if re.search(r"\b(?:more|greater)\b", combined):
                directions.add("more")
            if re.search(r"\b(?:less|fewer)\b", combined):
                directions.add("less")
            offsets = {10, 100}
            offset_text = next(
                (group for group in offset_match.groups() if group),
                "",
            )
            if offset_text in {"100", "one hundred"}:
                offsets = {100}
            return {
                "kind": "place_value_offset",
                "digit_count": digit_count,
                "directions": directions or {"more", "less"},
                "offsets": offsets,
            }

        math_patterns = (
            ("fraction", r"\bfraction\b|\bnumerator\b|\bdenominator\b|\d+\s*/\s*\d+"),
            ("decimal", r"\bdecimal\b|\bdecimal point\b|\d+\.\d+"),
            ("geometry", r"\bgeometry\b|\bshape\b|\bangle\b|\barea\b|\bperimeter\b"),
        )
        special_math_signal = next(
            (
                (name, pattern)
                for name, pattern in math_patterns
                if re.search(pattern, combined)
            ),
            None,
        )
        if special_math_signal:
            return {
                "kind": "math_concept",
                "signal": special_math_signal[1],
                "digit_count": None,
            }

        source_problem = extract_math_operation_and_operands(source)
        if source_problem is None:
            source_problem = extract_math_operation_and_operands(core_skill)
        if source_problem is not None:
            operator, left, right = source_problem
            return {
                "kind": "arithmetic",
                "operator": operator,
                "operand_digits": (len(str(left)), len(str(right))),
            }

        if re.search(r"\b(?:addition|add|sum)\b", combined):
            operator = "+"
        elif re.search(r"\b(?:subtraction|subtract|difference)\b", combined):
            operator = "-"
        elif re.search(r"\b(?:multiplication|multiply|product)\b", combined):
            operator = "*"
        elif re.search(r"\b(?:division|divide|quotient)\b", combined):
            operator = "/"
        else:
            math_patterns = (
                ("fraction", r"\bfraction\b|\bnumerator\b|\bdenominator\b|\d+\s*/\s*\d+"),
                ("place value", r"\bplace[- ]value\b|\bhundreds?\b|\btens?\b"),
                ("comparison", r"\bcompare\b|\bgreater\b|\bless\b|\border\b"),
                ("rounding", r"\bround(?:ing)?\b|\bnearest\b"),
                ("measurement", r"\bmeasure(?:ment)?\b|\binch(?:es)?\b|\bcentimeter"),
                ("area", r"\barea\b"),
                ("perimeter", r"\bperimeter\b"),
                ("time", r"\btime\b|\bclock\b|\bminute\b|\bhour\b"),
                ("money", r"\bmoney\b|\bdollar\b|\bcent\b|\bprice\b"),
                ("pattern", r"\bpattern\b|\bsequence\b"),
                ("even or odd", r"\beven\b|\bodd\b"),
            )
            signal = next(
                (
                    (name, pattern)
                    for name, pattern in math_patterns
                    if re.search(pattern, combined)
                ),
                None,
            )
            if signal:
                numbers = [
                    int(value)
                    for value in re.findall(r"\b\d{1,4}\b", source)
                ]
                digit_count = (
                    max(len(str(value)) for value in numbers)
                    if numbers
                    else None
                )
                return {
                    "kind": "math_concept",
                    "signal": signal[1],
                    "digit_count": digit_count,
                }
            return {"kind": "unclassified"}

        digit_names = {
            "one": 1,
            "two": 2,
            "three": 3,
            "four": 4,
            "five": 5,
            "six": 6,
            "seven": 7,
            "eight": 8,
            "nine": 9,
        }
        widths = re.findall(
            r"\b(1|2|3|4|5|6|7|8|9|one|two|three|four|five|six|seven|eight|nine)"
            r"[- ]digit\b",
            combined,
        )
        if not widths:
            values = [int(value) for value in re.findall(r"\b\d{1,4}\b", source)]
            widths = [str(max((len(str(value)) for value in values), default=1))]
        operand_digits = tuple(
            int(width) if width.isdigit() else digit_names[width]
            for width in widths[:2]
        )
        if len(operand_digits) == 1:
            operand_digits *= 2
        return {
            "kind": "arithmetic",
            "operator": operator,
            "operand_digits": operand_digits,
        }

    if subject in {
        "Reading & Comprehension",
        "Grammar & Writing",
        "Spelling, Phonics & Vocabulary",
    }:
        profile = infer_literacy_skill_profile(combined, source, core_skill)
        profile["topic_anchor"] = (
            topic_anchor_from_text(topic) or topic_anchor_from_text(core_skill)
        )
        return profile

    pattern_set = {
        "Science": SCIENCE_SKILL_PATTERNS,
        "Social Studies": SOCIAL_STUDIES_SKILL_PATTERNS,
    }.get(subject, ())
    signals = [
        (name, pattern)
        for name, pattern in pattern_set
        if re.search(pattern, combined)
    ]
    return {
        "kind": "subject_specific",
        "topic_anchor": (
            topic_anchor_from_text(topic) or topic_anchor_from_text(core_skill)
        ),
        "signals": signals,
    }


def infer_literacy_skill_profile(combined, source, core_skill):
    skill_patterns = (
        ("main idea", r"\bmain idea\b|\bcentral idea\b"),
        ("sequence", r"\bsequence\b|\bfirst\b|\bnext\b|\bbefore\b|\bafter\b|\border\b"),
        ("cause and effect", r"\bcause\b|\beffect\b"),
        ("text evidence", r"\bevidence\b|\btext detail\b|\bstory detail\b|\bdetail\b|\bclue\b"),
        ("noun", r"\bnoun\b|\bnaming word\b"),
        ("verb", r"\bverb\b|\baction word\b"),
        ("adjective", r"\badjective\b|\bdescribing word\b"),
        ("punctuation", r"\bpunctuation\b|\bperiod\b|\bquestion mark\b|\bend mark\b"),
        ("sight word", r"\bsight word\b"),
        ("silent e", r"\bsilent[- ]e\b|\bmagic e\b|\bfinal e\b|\bcvce\b"),
        ("vowel team", r"\bvowel team\b|\bvowel pair\b"),
        ("unscramble", r"\bunscrambl\w*\b|\brearrang\w* letters\b"),
        ("synonym", r"\bsynonym\b|\bsame meaning\b"),
        ("antonym", r"\bantonym\b|\bopposite meaning\b"),
        ("homophone", r"\bhomophone\b|\bhomophones\b"),
        ("prefix or suffix", r"\bprefix\b|\bsuffix\b|\broot word\b"),
        ("rhyming", r"\brhyme\b|\brhyming\b"),
        (
            "missing letter",
            r"\bmissing[- ]letter\b|\b(?:letter|letters)\s+(?:is|are)\s+missing\b"
            r"|\bfill in (?:the )?blank\b|\bletter placement\b"
            r"|\b(?:letter|letters)\s+(?:goes?|belongs?|fits?)\s+in\b"
            r"|\bcomplete(?:s|d)?\s+(?:the )?word\b",
        ),
        ("alphabetical order", r"\babc order\b|\balphabetical order\b|\balphabet order\b"),
        ("syllable", r"\bsyllable\b"),
        ("vowel", r"\bvowel\b"),
        ("consonant", r"\bconsonant\b"),
        ("blend", r"\bblend\b|\bdigraph\b"),
        ("phonics sound", r"\bphonics\b|\bsound\b"),
        ("vocabulary meaning", r"\bvocabulary\b|\bdefinition\b|\bmeaning\b"),
        ("character or setting", r"\bcharacter\b|\bsetting\b"),
        ("context clue", r"\bcontext clue\b"),
    )
    signals = [
        (name, pattern)
        for name, pattern in skill_patterns
        if re.search(pattern, combined)
    ]
    quoted_anchors = re.findall(r'["“]([^"”]+)["”]', source)
    quoted_anchors.extend(re.findall(r"\b[A-Za-z]{1,}_+[A-Za-z]{1,}\b", source))
    quoted_anchors = [
        anchor.casefold().strip()
        for anchor in quoted_anchors
        if anchor.strip() and len(anchor.split()) <= 3
    ]
    core_terms = [
        token.casefold()
        for token in re.findall(r"[A-Za-z]{4,}", core_skill)
        if token.casefold()
        not in {
            "with",
            "from",
            "that",
            "this",
            "using",
            "skill",
            "words",
            "word",
            "reading",
            "writing",
            "grade",
            "level",
        }
    ]
    if not signals and not quoted_anchors and not core_terms:
        return {"kind": "literacy", "signals": [], "anchors": []}
    return {
        "kind": "literacy",
        "signals": signals,
        "anchors": quoted_anchors or (core_terms if not signals else []),
    }


def parse_place_value_prompt(text):
    relation = re.search(
        r"\b(10|100|ten|one hundred)\s*(more|greater|less|fewer)\s+than\b",
        text.casefold(),
    )
    if relation is None:
        return None
    mentions = extract_math_number_mentions(text)
    step = (
        int(relation.group(1))
        if relation.group(1).isdigit()
        else number_words_to_int(re.findall(r"[a-z]+", relation.group(1)))
    )
    direction = (
        "more" if relation.group(2) in {"more", "greater"} else "less"
    )
    bases = [value for value, _, _ in mentions if value >= 100 and value != step]
    if not bases:
        return None
    return step, direction, bases[-1]


def homework_question_matches_skill(text, subject, profile):
    if subject == "Math":
        if profile["kind"] == "place_value_offset":
            parsed = parse_place_value_prompt(text)
            return bool(
                parsed
                and parsed[0] in profile["offsets"]
                and parsed[1] in profile["directions"]
                and (
                    profile["digit_count"] is None
                    or len(str(parsed[2])) == profile["digit_count"]
                )
            )
        if profile["kind"] == "arithmetic":
            parsed = extract_math_operation_and_operands(text)
            if parsed is None:
                return False
            operator, left, right = parsed
            return (
                operator == profile["operator"]
                and (len(str(left)), len(str(right)))
                == profile["operand_digits"]
            )
        if profile["kind"] == "math_concept":
            normalized = text.casefold()
            return bool(
                re.search(profile["signal"], normalized)
                and (
                    profile["digit_count"] is None
                    or any(
                        len(str(value)) == profile["digit_count"]
                        for value, _, _ in extract_math_number_mentions(text)
                    )
                )
            )
        return False

    if profile["kind"] == "literacy":
        normalized = text.casefold()
        if not profile["signals"] and not profile["anchors"]:
            return False
        topic_anchor = profile.get("topic_anchor", "")
        if topic_anchor and not re.search(
            rf"(?<!\w){re.escape(topic_anchor)}(?!\w)",
            normalized,
        ):
            return False
        if profile["signals"] and not any(
            re.search(pattern, normalized)
            for _, pattern in profile["signals"]
        ):
            return False
        if not all(anchor in normalized for anchor in profile["anchors"]):
            return False
        if any(name == "silent e" for name, _ in profile["signals"]):
            silent_e_words = re.findall(r"\b[a-z]{2,}e\b", normalized)
            if not any(
                word not in {
                    "are",
                    "here",
                    "there",
                    "these",
                    "the",
                    "where",
                    "were",
                }
                for word in silent_e_words
            ):
                return False
        return True

    if profile["kind"] == "subject_specific":
        normalized = text.casefold()
        topic_anchor = profile.get("topic_anchor", "")
        if not topic_anchor or not re.search(
            rf"(?<!\w){re.escape(topic_anchor)}(?!\w)",
            normalized,
        ):
            return False
        return not profile["signals"] or any(
            re.search(pattern, normalized)
            for _, pattern in profile["signals"]
        )

    return True


def expected_math_practice_format(homework_details, homework_analysis, profile):
    if profile["kind"] == "place_value_offset":
        return "concept"
    source = homework_details.casefold()
    combined = (
        f"{homework_details} {homework_analysis['format']} "
        f"{homework_analysis['core_skill']}".casefold()
    )
    number_word_token = (
        r"(?:" + "|".join(NUMBER_WORD_VALUES) + r"|hundred|thousand)"
    )
    number_word = (
        number_word_token
        + rf"(?:[\s-]+(?:and[\s-]+)?{number_word_token})*"
    )
    if re.search(r"\bnumber[- ]word\b", combined) or re.search(
        rf"\b{number_word}\s*(?:\+|-|−|plus|minus)\s*{number_word}\b",
        source,
    ):
        return "number_words"
    if re.search(r"\b(?:word|story) problem\b", combined):
        return "themed"
    if re.search(
        r"\b(?:equation|arithmetic|number sentence|expression)\b"
        r"|[+×÷*/]|(?<![A-Za-z])-(?![A-Za-z])"
        r"|\b(?:plus|minus|times|divided by|multiply|divide)\b",
        combined,
    ):
        return "equation"
    return "concept"


def normalize_practice_questions(
    questions,
    subject,
    homework_analysis,
    homework_details,
):
    source_questions = questions if isinstance(questions, list) else []
    profile = infer_homework_skill_profile(
        homework_details,
        homework_analysis,
        subject,
    )
    expected_format = (
        expected_math_practice_format(
            homework_details,
            homework_analysis,
            profile,
        )
        if subject == "Math"
        else homework_analysis["format"].strip()
    )
    normalized_questions = []

    for question in source_questions:
        if (
            not isinstance(question, dict)
            or not isinstance(question.get("question"), str)
            or not question["question"].strip()
            or not isinstance(question.get("format"), str)
            or question["format"].strip().casefold()
            != expected_format.strip().casefold()
            or not lesson_item_metadata_matches(question, homework_analysis)
            or not homework_question_matches_skill(
                question["question"]
                if subject == "Math"
                or not isinstance(question.get("options"), list)
                else " ".join(
                    [question["question"]]
                    + [
                        option
                        for option in question.get("options", [])
                        if isinstance(option, str)
                    ]
                ),
                subject,
                profile,
            )
        ):
            continue
        try:
            normalize_practice_question(
                question,
                subject,
            )
        except ValueError:
            continue
        normalized_questions.append(question)
        if len(normalized_questions) == 3:
            break

    if len(normalized_questions) != 3:
        raise ValueError(
            "The response must include 3 practice questions for the exact "
            "homework skill, operation, and number range."
        )
    return normalized_questions


def lesson_item_metadata_matches(item, homework_analysis):
    metadata_fields = (
        ("topic", "topic"),
        ("skill", "core_skill"),
        ("difficulty_level", "difficulty_level"),
    )
    return all(
        isinstance(item.get(item_field), str)
        and " ".join(item[item_field].split()).casefold()
        == " ".join(homework_analysis[analysis_field].split()).casefold()
        for item_field, analysis_field in metadata_fields
    )


def parse_lesson_response(
    response_text,
    grade,
    requested_subject,
    homework_details="",
):
    lesson = json.loads(response_text)
    if not isinstance(lesson, dict):
        raise ValueError("The response must be a JSON object.")

    subject = lesson.get("subject")
    explanation = lesson.get("explanation")
    homework_analysis = lesson.get("homework_analysis")
    parent_cheat_sheet = lesson.get("parent_cheat_sheet")
    visual_diagram = lesson.get("visual_diagram")
    home_activity = lesson.get("home_activity")
    questions = lesson.get("questions")
    worksheet_problems = lesson.get("worksheet_problems")
    celebration_emojis = lesson.get("celebration_emojis")
    if subject not in LESSON_SUBJECTS:
        raise ValueError("The response is missing a supported subject.")
    if requested_subject != "Auto-Detect" and subject != requested_subject:
        raise ValueError("The response subject does not match the selected subject.")
    if not isinstance(explanation, str) or not explanation.strip():
        raise ValueError("The response is missing its explanation.")
    if (
        not isinstance(homework_analysis, dict)
        or any(
            not isinstance(homework_analysis.get(field), str)
            or not homework_analysis[field].strip()
            or len(homework_analysis[field]) > 200
            for field in ("topic", "core_skill", "difficulty_level", "format")
        )
    ):
        raise ValueError("The response is missing a valid homework skill analysis.")
    if (
        not isinstance(parent_cheat_sheet, dict)
        or not isinstance(parent_cheat_sheet.get("how_schools_teach_this"), str)
        or not parent_cheat_sheet["how_schools_teach_this"].strip()
        or len(parent_cheat_sheet["how_schools_teach_this"]) > 600
        or not isinstance(
            parent_cheat_sheet.get("common_mistakes_to_watch_for"), list
        )
        or not 2 <= len(parent_cheat_sheet["common_mistakes_to_watch_for"]) <= 4
        or any(
            not isinstance(mistake, str)
            or not mistake.strip()
            or len(mistake) > 200
            for mistake in parent_cheat_sheet["common_mistakes_to_watch_for"]
        )
    ):
        raise ValueError("The response is missing a valid parent cheat sheet.")
    if grade in ("4th Grade", "5th Grade") and not re.search(
        r"(?m)^>\s*\*\*Word of the Day:",
        explanation,
        re.IGNORECASE,
    ):
        raise ValueError("The response is missing its highlighted Word of the Day.")
    if (
        not isinstance(celebration_emojis, list)
        or len(celebration_emojis) != 4
        or any(
            not isinstance(emoji, str)
            or not emoji.strip()
            or len(emoji) > 8
            or any(character.isspace() for character in emoji)
            for emoji in celebration_emojis
        )
    ):
        raise ValueError("The response must include exactly 4 celebration emojis.")
    if len(set(celebration_emojis)) != 4:
        raise ValueError("The response must include 4 different celebration emojis.")
    if not isinstance(worksheet_problems, list) or len(worksheet_problems) != 5:
        raise ValueError("The response must include exactly 5 worksheet problems.")

    if (
        not isinstance(visual_diagram, dict)
        or not isinstance(visual_diagram.get("kind"), str)
        or visual_diagram["kind"] not in SUBJECT_DIAGRAM_KINDS[subject]
        or not isinstance(visual_diagram.get("title"), str)
        or not visual_diagram["title"].strip()
        or not isinstance(visual_diagram.get("items"), list)
        or not 2 <= len(visual_diagram["items"]) <= 8
    ):
        raise ValueError("The response is missing a valid subject visual diagram.")
    diagram_kind = visual_diagram["kind"]
    for item in visual_diagram["items"]:
        if (
            not isinstance(item, dict)
            or not isinstance(item.get("label"), str)
            or not item["label"].strip()
            or not isinstance(item.get("text"), str)
            or not item["text"].strip()
            or not isinstance(item.get("category"), str)
            or item.get("category") not in DIAGRAM_CATEGORIES[diagram_kind]
        ):
            raise ValueError("A visual diagram item is not in the expected format.")
    if not isinstance(home_activity, str):
        raise ValueError("The response is missing its optional home activity field.")
    if subject == "Science" and not home_activity.strip():
        raise ValueError("A science lesson must include a safe home activity.")

    skill_profile = infer_homework_skill_profile(
        homework_details,
        homework_analysis,
        subject,
    )
    visual_context = " ".join(
        [
            homework_details,
            homework_analysis["topic"],
            homework_analysis["core_skill"],
            visual_diagram["title"],
            *(
                item["text"]
                for item in visual_diagram["items"]
                if isinstance(item, dict) and isinstance(item.get("text"), str)
            ),
        ]
    )
    picture_source_context = " ".join(
        [
            homework_analysis["topic"],
            homework_analysis["core_skill"],
            visual_diagram["title"],
            *(
                item["text"]
                for item in visual_diagram["items"]
                if isinstance(item, dict) and isinstance(item.get("text"), str)
            ),
        ]
    )
    visual_diagram["visual_data"] = normalize_visual_data(
        visual_diagram,
        subject,
        visual_context,
        skill_profile,
        homework_analysis["topic"],
        grade,
        homework_details,
        picture_context=picture_source_context,
    )
    visual_diagram["illustration_svg"] = make_subject_specific_svg(
        subject,
        visual_context,
        skill_profile,
        homework_analysis["topic"],
        visual_data=visual_diagram["visual_data"],
        grade=grade,
        grounding_text=homework_details,
    )
    questions = normalize_practice_questions(
        questions,
        subject,
        homework_analysis,
        homework_details,
    )
    for question_number, question in enumerate(questions, start=1):
        question_context = question["question"]
        if subject != "Math":
            question_context += " " + " ".join(question["options"])
        svg_question_context = question["question"]
        correct_index = question.get("correct_index", -1)
        if (
            isinstance(correct_index, int)
            and 0 <= correct_index < len(question["options"])
        ):
            grounding_context = (
                f"{homework_details} {homework_analysis['topic']} "
                f"{homework_analysis['core_skill']} {question_context} "
                f"{question['options'][correct_index]}"
            )
        else:
            grounding_context = (
                f"{homework_details} {homework_analysis['topic']} "
                f"{homework_analysis['core_skill']} {question_context}"
            )
        question["visual_data"] = normalize_visual_data(
            question.get("visual_data"),
            subject,
            svg_question_context,
            skill_profile,
            homework_analysis["topic"],
            grade,
            grounding_context,
            question["options"][correct_index]
            if isinstance(correct_index, int)
            and 0 <= correct_index < len(question["options"])
            else "",
            picture_context=(
                f"{picture_source_context} {question['question']}"
            ),
        )
        question["illustration_svg"] = make_subject_specific_svg(
            subject,
            svg_question_context,
            skill_profile,
            homework_analysis["topic"],
            question_number,
            visual_data=question["visual_data"],
            grade=grade,
            grounding_text=homework_details,
        )

    for problem_number, problem in enumerate(worksheet_problems, start=1):
        if (
            not isinstance(problem, dict)
            or not isinstance(problem.get("question"), str)
            or not problem["question"].strip()
            or not isinstance(problem.get("format"), str)
            or problem["format"].strip().casefold()
            != homework_analysis["format"].strip().casefold()
            or not lesson_item_metadata_matches(problem, homework_analysis)
            or not isinstance(problem.get("answer"), str)
            or not problem["answer"].strip()
            or not homework_question_matches_skill(
                problem["question"]
                if subject == "Math"
                else f"{problem['question']} {problem['answer']}",
                subject,
                skill_profile,
            )
        ):
            raise ValueError(
                "Each worksheet problem must match the exact analyzed skill, "
                "operation, number range, format, and include an answer and illustration."
            )
        problem["visual_data"] = normalize_visual_data(
            problem.get("visual_data"),
            subject,
            problem["question"],
            skill_profile,
            homework_analysis["topic"],
            grade,
            f"{homework_details} {homework_analysis['topic']} "
            f"{homework_analysis['core_skill']} {problem['question']} "
            f"{problem['answer']}",
            problem["answer"],
            picture_context=(
                f"{picture_source_context} {problem['question']}"
            ),
        )
        problem["illustration_svg"] = make_subject_specific_svg(
            subject,
            problem["question"],
            skill_profile,
            homework_analysis["topic"],
            problem_number,
            visual_data=problem["visual_data"],
            grade=grade,
            grounding_text=homework_details,
        )

    return {
        "subject": subject,
        "explanation": explanation,
        "homework_analysis": homework_analysis,
        "parent_cheat_sheet": parent_cheat_sheet,
        "visual_diagram": visual_diagram,
        "home_activity": home_activity,
        "questions": questions,
        "worksheet_problems": worksheet_problems,
        "celebration_emojis": celebration_emojis,
    }


def make_visual_diagram(diagram):
    kind = diagram["kind"]
    illustration_svg = sanitize_svg(diagram["illustration_svg"])
    items = []
    for item in diagram["items"]:
        category = item["category"]
        items.append(
            f'<div class="visual-item {html.escape(category)}">'
            f'<span class="visual-label">{html.escape(item["label"])}</span>'
            f'<strong>{html.escape(item["text"])}</strong></div>'
        )

    categories = {item["category"] for item in diagram["items"]}
    word_chain = kind == "word_helper" and bool(
        categories.intersection({"word", "meaning", "example"})
    )
    separator = (
        '<span class="visual-arrow" aria-hidden="true">→</span>'
        if kind in (
            "number_line",
            "timeline",
            "cause_effect",
            "cycle",
            "map_path",
        )
        or word_chain
        else ""
    )
    content = separator.join(items)
    if kind == "sentence_parts" or (kind == "word_helper" and not word_chain):
        content = "".join(items)
    visual_items_class = f"visual-items {html.escape(kind)}"
    if kind == "word_helper":
        visual_items_class += " word-chain" if word_chain else " word-tiles"
    return (
        '<div class="visual-diagram">'
        f'<strong class="visual-title">{html.escape(diagram["title"])}</strong>'
        f'<div class="illustration-frame">{illustration_svg}</div>'
        f'<div class="{visual_items_class}">{content}</div>'
        "</div>"
    )


SUBJECT_BADGE_ICONS = {
    "Math": "🧮",
    "Reading & Comprehension": "📚",
    "Grammar & Writing": "✍️",
    "Spelling, Phonics & Vocabulary": "🔤",
    "Science": "🔬",
    "Social Studies": "🗺️",
}


def make_workbook_section_banner(title, subtitle, icon, style_variant):
    if style_variant not in {"lesson", "practice", "worksheet"}:
        raise ValueError("Choose a supported workbook section style.")
    return (
        f'<div class="workbook-section-banner {style_variant}-section-banner">'
        f'<span class="section-banner-icon" aria-hidden="true">{html.escape(icon)}</span>'
        '<div class="section-banner-copy">'
        f'<span class="section-banner-kicker">{html.escape(subtitle)}</span>'
        f'<strong>{html.escape(title)}</strong>'
        "</div></div>"
    )


def make_subject_grade_badges(subject, grade):
    subject_icon = SUBJECT_BADGE_ICONS.get(subject, "🌟")
    return (
        '<div class="lesson-badges">'
        f'<span class="lesson-badge subject-badge">{subject_icon} {html.escape(subject)}</span>'
        f'<span class="lesson-badge grade-badge">🎒 {html.escape(grade)}</span>'
        "</div>"
    )


def make_svg_illustration(svg_markup, alt_text, class_name="practice-art"):
    safe_svg = sanitize_svg(svg_markup)
    safe_alt_text = html.escape(alt_text, quote=True)
    safe_class_name = html.escape(class_name, quote=True)
    return (
        f'<figure class="illustration-card {safe_class_name}" role="img" '
        f'aria-label="{safe_alt_text}">{safe_svg}</figure>'
    )


def demo_celebration_emojis(interest):
    normalized_interest = interest.casefold()
    if not normalized_interest:
        return ["⭐", "✨", "🎉", "🎊"]

    theme_keywords = {
        "princess": ("princess", "fairy tale", "castle"),
        "dinosaur": ("dinosaur", "dino"),
        "space": ("space", "astronaut", "planet", "galaxy"),
        "gaming": ("gaming", "video game", "game", "minecraft"),
        "animals": (
            "animal", "pet", "cat", "dog", "puppy", "kitten",
            "horse", "panda", "tiger", "lion", "shark", "bird",
        ),
    }
    for theme, keywords in theme_keywords.items():
        if any(keyword in normalized_interest for keyword in keywords):
            return DEMO_CELEBRATION_THEMES[theme]
    return ["⭐", "✨", "🎉", "🎊"]


def demo_interest_word(interest):
    normalized_interest = interest.casefold()
    theme_words = {
        "dinosaur": ("dinosaur", "dino"),
        "game": ("video game", "gaming", "game", "minecraft"),
        "space": ("space", "astronaut", "planet", "galaxy"),
        "magic": ("princess", "unicorn", "fairy", "magic"),
        "animal": ("animal", "pet", "cat", "dog", "horse", "panda"),
    }
    for theme_word, keywords in theme_words.items():
        if any(keyword in normalized_interest for keyword in keywords):
            return theme_word
    words = re.findall(r"[A-Za-z]+", interest)
    return words[0].lower() if words else "familiar"


def demo_illustration_svg(subject, interest, caption, variation=0):
    theme = demo_interest_word(interest)
    topic = theme[:16].title()
    if subject == "Math":
        exact_math_svg = make_grouped_dot_math_svg(caption)
        if exact_math_svg:
            return exact_math_svg
    subject_label = {
        "Reading & Comprehension": "Reading",
        "Grammar & Writing": "Writing",
        "Spelling, Phonics & Vocabulary": "Phonics",
        "Social Studies": "History",
    }.get(subject, subject)
    root = ET.Element(
        "svg",
        {
            "viewBox": "0 0 320 180",
            "width": "320",
            "height": "180",
        },
    )

    def add(parent, tag, attributes=None, text=None):
        element = ET.SubElement(parent, tag, attributes or {})
        if text is not None:
            element.text = text
        return element

    add(root, "title", text=f"{topic} {subject} picture")
    defs = add(root, "defs")
    gradient = add(
        defs,
        "linearGradient",
        {"id": "workbook-sky", "x1": "0%", "y1": "0%", "x2": "100%", "y2": "100%"},
    )
    add(gradient, "stop", {"offset": "0%", "stop-color": "#FFF1B8"})
    add(gradient, "stop", {"offset": "100%", "stop-color": "#DDF5FF"})
    add(
        root,
        "rect",
        {
            "x": "3",
            "y": "3",
            "width": "314",
            "height": "174",
            "rx": "24",
            "fill": "url(#workbook-sky)",
            "stroke": "#0F172A",
            "stroke-width": "3",
        },
    )
    add(
        root,
        "text",
        {
            "x": "20",
            "y": "31",
            "fill": "#0F172A",
            "font-size": "15",
            "font-weight": "bold",
            "font-family": "Trebuchet MS",
        },
        f"{topic} {subject_label}",
    )
    theme_x = str(274 - (variation % 2) * 14)
    if theme == "dinosaur":
        add(root, "polygon", {"points": f"{theme_x},42 {int(theme_x) - 18},51 {theme_x},58", "fill": "#34D399", "stroke": "#0F172A", "stroke-width": "2"})
        add(root, "ellipse", {"cx": theme_x, "cy": "51", "rx": "15", "ry": "9", "fill": "#86EFAC", "stroke": "#0F172A", "stroke-width": "2"})
        add(root, "circle", {"cx": str(int(theme_x) + 10), "cy": "45", "r": "7", "fill": "#86EFAC", "stroke": "#0F172A", "stroke-width": "2"})
        add(root, "circle", {"cx": str(int(theme_x) + 12), "cy": "44", "r": "1.5", "fill": "#0F172A"})
    elif theme == "space":
        add(root, "path", {"d": f"M{theme_x} 38 Q{int(theme_x) + 17} 48 {theme_x} 64 Q{int(theme_x) - 17} 48 {theme_x} 38 Z", "fill": "#F472B6", "stroke": "#0F172A", "stroke-width": "2"})
        add(root, "circle", {"cx": theme_x, "cy": "50", "r": "4", "fill": "#E0F2FE", "stroke": "#0F172A", "stroke-width": "1"})
        add(root, "polygon", {"points": f"{int(theme_x) - 5},62 {theme_x},72 {int(theme_x) + 5},62", "fill": "#F59E0B"})
    elif theme == "game":
        add(root, "rect", {"x": str(int(theme_x) - 23), "y": "41", "width": "46", "height": "25", "rx": "11", "fill": "#C4B5FD", "stroke": "#0F172A", "stroke-width": "2"})
        add(root, "line", {"x1": str(int(theme_x) - 14), "y1": "53", "x2": str(int(theme_x) - 6), "y2": "53", "stroke": "#0F172A", "stroke-width": "3"})
        add(root, "line", {"x1": str(int(theme_x) - 10), "y1": "49", "x2": str(int(theme_x) - 10), "y2": "57", "stroke": "#0F172A", "stroke-width": "3"})
        add(root, "circle", {"cx": str(int(theme_x) + 12), "cy": "51", "r": "3", "fill": "#F472B6"})
        add(root, "circle", {"cx": str(int(theme_x) + 18), "cy": "56", "r": "3", "fill": "#F59E0B"})
    elif theme == "magic":
        add(root, "line", {"x1": str(int(theme_x) - 12), "y1": "64", "x2": str(int(theme_x) + 12), "y2": "40", "stroke": "#7C3AED", "stroke-width": "5", "stroke-linecap": "round"})
        add(root, "polygon", {"points": f"{theme_x},37 {int(theme_x) + 4},46 {int(theme_x) + 14},47 {int(theme_x) + 6},53 {int(theme_x) + 8},63 {theme_x},57 {int(theme_x) - 8},63 {int(theme_x) - 6},53 {int(theme_x) - 14},47 {int(theme_x) - 4},46", "fill": "#FDE68A", "stroke": "#0F172A", "stroke-width": "2"})
    elif theme == "animal":
        for offset_x, offset_y, radius in ((0, 54, 7), (-10, 43, 4), (0, 39, 4), (10, 43, 4)):
            add(root, "circle", {"cx": str(int(theme_x) + offset_x), "cy": str(offset_y), "r": str(radius), "fill": "#F9A8D4", "stroke": "#0F172A", "stroke-width": "2"})
    else:
        add(root, "circle", {"cx": theme_x, "cy": "51", "r": "15", "fill": "#FDE68A", "stroke": "#0F172A", "stroke-width": "2"})
        add(root, "polygon", {"points": f"{theme_x},39 {int(theme_x) + 4},48 {int(theme_x) + 14},50 {int(theme_x) + 6},57 {int(theme_x) + 8},66 {theme_x},61 {int(theme_x) - 8},66 {int(theme_x) - 6},57 {int(theme_x) - 14},50 {int(theme_x) - 4},48", "fill": "#F472B6"})

    if subject == "Math":
        add(root, "line", {"x1": "38", "y1": "145", "x2": "282", "y2": "145", "stroke": "#0F172A", "stroke-width": "3"})
        for tick in range(6):
            x_position = 48 + tick * 43
            add(root, "line", {"x1": str(x_position), "y1": "139", "x2": str(x_position), "y2": "151", "stroke": "#0F172A", "stroke-width": "2"})
    elif subject == "Reading & Comprehension":
        add(root, "path", {"d": "M48 72 Q93 59 143 78 L143 145 Q94 126 48 142 Z", "fill": "#FFFFFF", "stroke": "#7C3AED", "stroke-width": "4"})
        add(root, "path", {"d": "M143 78 Q194 59 269 72 L269 142 Q194 126 143 145 Z", "fill": "#FFF7ED", "stroke": "#7C3AED", "stroke-width": "4"})
        for y_position in (91, 108, 125):
            add(root, "line", {"x1": "65", "y1": str(y_position), "x2": "125", "y2": str(y_position), "stroke": "#38BDF8", "stroke-width": "4"})
            add(root, "line", {"x1": "162", "y1": str(y_position), "x2": "245", "y2": str(y_position), "stroke": "#F472B6", "stroke-width": "4"})
    elif subject == "Grammar & Writing":
        for index, (word, color) in enumerate(
            (("WHO", "#BFDBFE"), ("DOES", "#BBF7D0"), ("WHAT", "#FBCFE8"))
        ):
            x_position = 26 + index * 98
            add(root, "rect", {"x": str(x_position), "y": "89", "width": "88", "height": "42", "rx": "12", "fill": color, "stroke": "#0F172A", "stroke-width": "2"})
            add(root, "text", {"x": str(x_position + 44), "y": "116", "text-anchor": "middle", "fill": "#0F172A", "font-size": "16", "font-weight": "bold"}, word)
    elif subject == "Spelling, Phonics & Vocabulary":
        caption_text = caption.casefold()
        word = next(
            (word for word in ("brave", "ship", "cat", "said") if word in caption_text),
            "CAT",
        ).upper()
        tile_width = 42
        tile_gap = 8
        start_x = (320 - (len(word) * tile_width + (len(word) - 1) * tile_gap)) // 2
        for index, letter in enumerate(word):
            x_position = start_x + index * (tile_width + tile_gap)
            fill = "#FDE68A" if letter in "AEIOU" else "#BFDBFE"
            add(root, "rect", {"x": str(x_position), "y": "78", "width": str(tile_width), "height": "57", "rx": "9", "fill": fill, "stroke": "#0F172A", "stroke-width": "3"})
            add(root, "text", {"x": str(x_position + tile_width // 2), "y": "115", "text-anchor": "middle", "fill": "#0F172A", "font-size": "24", "font-weight": "bold"}, letter)
    elif subject == "Science":
        add(root, "circle", {"cx": "82", "cy": "91", "r": "22", "fill": "#FBBF24", "stroke": "#0F172A", "stroke-width": "2"})
        add(root, "path", {"d": "M82 115 L82 147 M82 130 Q54 112 52 99 M82 129 Q106 108 112 96", "fill": "none", "stroke": "#15803D", "stroke-width": "6", "stroke-linecap": "round"})
        add(root, "path", {"d": "M197 75 C177 96 177 111 197 119 C217 111 217 96 197 75 Z", "fill": "#38BDF8", "stroke": "#0369A1", "stroke-width": "3"})
        add(root, "line", {"x1": "137", "y1": "112", "x2": "165", "y2": "112", "stroke": "#7C3AED", "stroke-width": "4"})
        add(root, "polygon", {"points": "165,105 178,112 165,119", "fill": "#7C3AED"})
    elif subject == "Social Studies":
        add(root, "line", {"x1": "42", "y1": "118", "x2": "278", "y2": "118", "stroke": "#7C3AED", "stroke-width": "6", "stroke-linecap": "round"})
        for index, (x_position, label, color) in enumerate(
            ((66, "FIRST", "#F472B6"), (160, "NEXT", "#38BDF8"), (254, "THEN", "#34D399"))
        ):
            add(root, "circle", {"cx": str(x_position), "cy": "118", "r": "16", "fill": color, "stroke": "#FFFFFF", "stroke-width": "3"})
            add(root, "text", {"x": str(x_position), "y": "157", "text-anchor": "middle", "fill": "#0F172A", "font-size": "12", "font-weight": "bold"}, label)
    else:
        add(root, "path", {"d": "M84 82 Q117 70 151 83 L151 145 Q117 132 84 144 Z", "fill": "#FFFFFF", "stroke": "#7C3AED", "stroke-width": "4"})
        add(root, "path", {"d": "M151 83 Q184 70 218 82 L218 144 Q184 132 151 145 Z", "fill": "#FFF7ED", "stroke": "#7C3AED", "stroke-width": "4"})
        for y_position in (98, 114, 130):
            add(root, "line", {"x1": "98", "y1": str(y_position), "x2": "137", "y2": str(y_position), "stroke": "#38BDF8", "stroke-width": "4"})
            add(root, "line", {"x1": "165", "y1": str(y_position), "x2": "204", "y2": str(y_position), "stroke": "#F472B6", "stroke-width": "4"})

    add(root, "circle", {"cx": "288", "cy": "148", "r": "7", "fill": "#F472B6"})
    svg_markup = ET.tostring(root, encoding="unicode", short_empty_elements=True)
    return sanitize_svg(svg_markup)


def make_place_value_number_line_svg(step, base, direction):
    root = ET.Element(
        "svg",
        {"viewBox": "0 0 320 180", "width": "320", "height": "180"},
    )
    ET.SubElement(root, "title").text = (
        f"{step} {direction} number line centered on {base}"
    )
    ET.SubElement(
        root,
        "rect",
        {
            "x": "3",
            "y": "3",
            "width": "314",
            "height": "174",
            "rx": "18",
            "fill": "#F8FAFC",
            "stroke": "#0284C7",
            "stroke-width": "3",
        },
    )
    ET.SubElement(
        root,
        "text",
        {
            "x": "160",
            "y": "34",
            "text-anchor": "middle",
            "fill": "#0F172A",
            "font-size": "15",
            "font-weight": "bold",
        },
    ).text = f"{step} more / {step} less"
    values = (base - step, base, base + step)
    ET.SubElement(
        root,
        "line",
        {
            "x1": "42",
            "y1": "88",
            "x2": "278",
            "y2": "88",
            "stroke": "#334155",
            "stroke-width": "4",
        },
    )
    for index, (x_position, value) in enumerate(zip((64, 160, 256), values)):
        ET.SubElement(
            root,
            "circle",
            {
                "cx": str(x_position),
                "cy": "88",
                "r": "12" if index == 1 else "9",
                "fill": "#FDE68A" if index == 1 else "#BFDBFE",
                "stroke": "#0F172A",
                "stroke-width": "2",
            },
        )
        ET.SubElement(
            root,
            "text",
            {
                "x": str(x_position),
                "y": "126",
                "text-anchor": "middle",
                "fill": "#0F172A",
                "font-size": "18",
                "font-weight": "bold",
            },
        ).text = str(value)
    return sanitize_svg(
        ET.tostring(root, encoding="unicode", short_empty_elements=True)
    )


def make_grouped_dot_math_svg(question_text):
    if not isinstance(question_text, str):
        return None

    place_value = parse_place_value_prompt(question_text)
    if place_value:
        step, direction, base = place_value
        return make_place_value_number_line_svg(step, base, direction)

    problem = extract_math_operation_and_operands(question_text)
    if problem is None:
        return None

    operator, left_count, right_count = problem
    if operator not in {"+", "-"} or max(left_count, right_count) > 999:
        return None
    root = ET.Element(
        "svg",
        {"viewBox": "0 0 320 180", "width": "320", "height": "180"},
    )
    ET.SubElement(root, "title").text = (
        f"Grouped dots for {left_count} {operator} {right_count}"
    )
    ET.SubElement(
        root,
        "rect",
        {
            "x": "3",
            "y": "3",
            "width": "314",
            "height": "174",
            "rx": "18",
            "fill": "#F8FAFC",
            "stroke": "#0284C7",
            "stroke-width": "3",
        },
    )

    def add_group(count, x, y, width, height, color, cross_count=0):
        if count <= 20:
            columns = min(12, max(1, int(width // 14)))
            rows = (count + columns - 1) // columns
            if not rows:
                return
            cell_x = min(14, width / columns)
            cell_y = min(14, height / rows)
            radius = min(5, cell_x * 0.32, cell_y * 0.32)
            normal_group = ET.SubElement(
                root,
                "g",
                {
                    "fill": color,
                    "stroke": "#0F172A",
                    "stroke-width": "1.5",
                },
            )
            crossed_group = (
                ET.SubElement(
                    root,
                    "g",
                    {
                        "fill": "#FECDD3",
                        "stroke": "#BE123C",
                        "stroke-width": "1.5",
                    },
                )
                if cross_count
                else None
            )
            for index in range(count):
                row = index // columns
                column = index % columns
                row_count = min(columns, count - row * columns)
                center_x = x + (width - (row_count - 1) * cell_x) / 2
                center_y = y + (height - (rows - 1) * cell_y) / 2
                cx = center_x + column * cell_x
                cy = center_y + row * cell_y
                crossed_out = index >= count - cross_count
                if crossed_out and crossed_group is None:
                    raise ValueError("A crossed-out math group is missing its SVG container.")
                group = crossed_group if crossed_out else normal_group
                attributes = {
                    "cx": f"{cx:.1f}",
                    "cy": f"{cy:.1f}",
                    "r": f"{radius:.1f}",
                }
                ET.SubElement(group, "circle", attributes)
                if crossed_out:
                    mark_size = radius * 0.75
                    for x1, y1, x2, y2 in (
                        (cx - mark_size, cy - mark_size, cx + mark_size, cy + mark_size),
                        (cx - mark_size, cy + mark_size, cx + mark_size, cy - mark_size),
                    ):
                        ET.SubElement(
                            group,
                            "line",
                            {
                                "x1": f"{x1:.1f}",
                                "y1": f"{y1:.1f}",
                                "x2": f"{x2:.1f}",
                                "y2": f"{y2:.1f}",
                            },
                        )
            return

        font_size = 3
        columns = max(1, int(width / (font_size * 0.8)))
        for candidate_size in (10, 9, 8, 7, 6, 5, 4, 3):
            candidate_columns = max(1, int(width / (candidate_size * 0.8)))
            candidate_rows = (count + candidate_columns - 1) // candidate_columns
            if candidate_rows * candidate_size * 1.1 <= height:
                font_size = candidate_size
                columns = candidate_columns
                break

        symbols = []
        for index in range(count):
            symbols.append("×" if index >= count - cross_count else "●")
        rows = (count + columns - 1) // columns
        row_step = font_size * 1.1
        first_baseline = y + (height - rows * row_step) / 2 + font_size
        for row in range(rows):
            row_symbols = "".join(symbols[row * columns : (row + 1) * columns])
            row_color = "#BE123C" if "×" in row_symbols else color
            ET.SubElement(
                root,
                "text",
                {
                    "x": f"{x + width / 2:.1f}",
                    "y": f"{first_baseline + row * row_step:.1f}",
                    "text-anchor": "middle",
                    "fill": row_color,
                    "font-size": f"{font_size:.1f}",
                },
            ).text = row_symbols

    def add_panel(x, label, fill):
        ET.SubElement(
            root,
            "rect",
            {
                "x": str(x),
                "y": "34",
                "width": "138",
                "height": "128",
                "rx": "14",
                "fill": fill,
                "stroke": "#0F172A",
                "stroke-width": "2",
            },
        )
        ET.SubElement(
            root,
            "text",
            {
                "x": str(x + 69),
                "y": "53",
                "text-anchor": "middle",
                "fill": "#0F172A",
                "font-size": "12",
                "font-weight": "bold",
            },
        ).text = label

    if operator == "+":
        add_panel(8, f"Group of {left_count}", "#EFF6FF")
        add_panel(174, f"Group of {right_count}", "#F0FDFA")
        ET.SubElement(
            root,
            "text",
            {
                "x": "160",
                "y": "108",
                "text-anchor": "middle",
                "fill": "#0F172A",
                "font-size": "24",
                "font-weight": "bold",
            },
        ).text = "+"
        add_group(left_count, 18, 60, 118, 90, "#4F46E5")
        add_group(right_count, 184, 60, 118, 90, "#0891B2")
    elif right_count <= left_count:
        ET.SubElement(
            root,
            "rect",
            {
                "x": "12",
                "y": "34",
                "width": "296",
                "height": "128",
                "rx": "14",
                "fill": "#EFF6FF",
                "stroke": "#0F172A",
                "stroke-width": "2",
            },
        )
        ET.SubElement(
            root,
            "text",
            {
                "x": "160",
                "y": "53",
                "text-anchor": "middle",
                "fill": "#0F172A",
                "font-size": "12",
                "font-weight": "bold",
            },
        ).text = f"Start {left_count}; cross out {right_count}"
        add_group(
            left_count,
            24,
            60,
            272,
            90,
            "#4F46E5",
            cross_count=right_count,
        )
    else:
        add_panel(8, f"Start with {left_count}", "#EFF6FF")
        add_panel(174, f"Take away {right_count}", "#FFF1F2")
        ET.SubElement(
            root,
            "text",
            {
                "x": "160",
                "y": "108",
                "text-anchor": "middle",
                "fill": "#0F172A",
                "font-size": "24",
                "font-weight": "bold",
            },
        ).text = "−"
        add_group(left_count, 18, 60, 118, 90, "#4F46E5")
        add_group(right_count, 184, 60, 118, 90, "#BE123C")

    return sanitize_svg(
        ET.tostring(root, encoding="unicode", short_empty_elements=True)
    )


def picture_clue_from_text(text):
    normalized = text.casefold()
    return next(
        (
            word
            for word in PICTURE_CLUE_WORDS
            if re.search(rf"(?<!\w){re.escape(word)}s?(?!\w)", normalized)
        ),
        "",
    )


def picture_clue_from_blank(text, answer):
    match = re.search(r"\b[a-z]*_+[a-z]*\b", text.casefold())
    if not match or not isinstance(answer, str) or not answer.strip():
        return ""
    completed = re.sub(r"_+", answer.strip().casefold(), match.group())
    return completed if completed in PICTURE_CLUE_WORDS else ""


def default_visual_data(subject, text, skill_profile, topic="", grade=""):
    combined = f"{topic} {text}".casefold()
    topic_label = " ".join(
        re.findall(r"[A-Za-z0-9'-]+", topic or skill_profile.get("topic_anchor", ""))
    )[:28] or subject
    picture_clue = (
        picture_clue_from_text(combined)
        if grade in ("Kindergarten", "1st Grade")
        and subject in ("Reading & Comprehension", "Spelling, Phonics & Vocabulary")
        else ""
    )

    if subject == "Math":
        kind = (
            "number_line"
            if skill_profile.get("kind") == "place_value_offset"
            else "equation"
        )
        values = [
            str(value)
            for value, _, _ in extract_math_number_mentions(text)
        ][:3]
        items = [
            {"label": f"Number {index + 1}", "text": value, "category": "number"}
            for index, value in enumerate(values)
        ]
        if len(items) < 2:
            items = [
                {"label": "Start", "text": topic_label, "category": "number"},
                {
                    "label": "Next step",
                    "text": "Use the same math skill",
                    "category": (
                        "jump" if kind == "number_line" else "operator"
                    ),
                },
            ]
    elif subject == "Reading & Comprehension":
        kind = "clue_words"
        clue = next(
            (
                word
                for word in ("because", "before", "after", "first", "next", "when", "then")
                if re.search(rf"\b{word}\b", combined)
            ),
            "clue",
        )
        items = [
            {"label": "Clue word", "text": clue, "category": "clue"},
            {"label": "Story detail", "text": topic_label, "category": "detail"},
        ]
    elif subject == "Grammar & Writing":
        kind = "sentence_parts"
        items = [
            {"label": "Noun", "text": topic_label, "category": "noun"},
            {"label": "Verb", "text": "action word", "category": "verb"},
            {"label": "End mark", "text": ".", "category": "punctuation"},
        ]
    elif subject == "Spelling, Phonics & Vocabulary":
        kind = "word_helper"
        blank_word = re.search(r"\b[a-z]{1,}(?:_[a-z]*)+\b", combined)
        word = blank_word.group() if blank_word else ""
        if not word:
            word_match = re.search(r"\b[a-z]{2,}\b", text.casefold())
            word = word_match.group() if word_match else topic_label.casefold()
        if any(name == "sight word" for name, _ in skill_profile.get("signals", [])):
            items = [{"label": "Sight word", "text": word[:18], "category": "word"}]
        else:
            tiles = [
                "?" if character == "_" else character
                for character in word
                if character.isalpha() or character == "_"
            ][:8]
            items = [
                {
                    "label": "Sound tile",
                    "text": tile,
                    "category": "vowel" if tile in "aeiou" else "letter",
                }
                for tile in tiles
            ]
        if len(items) < 2:
            items = [
                {"label": "Sound", "text": "letter", "category": "consonant"},
                {"label": "Sound", "text": "pattern", "category": "blend"},
            ]
    elif subject == "Science":
        cycle = any(
            name == "life cycle"
            for name, _ in skill_profile.get("signals", [])
        )
        kind = "cycle" if cycle else "cause_effect"
        if cycle:
            items = [
                {"label": "Stage 1", "text": topic_label, "category": "stage"},
                {"label": "Stage 2", "text": "Next stage", "category": "stage"},
                {"label": "Stage 3", "text": "Later stage", "category": "stage"},
            ]
        else:
            items = [
                {"label": "Cause", "text": topic_label, "category": "cause"},
                {"label": "Effect", "text": "What changes", "category": "effect"},
                {"label": "Observe", "text": "Look closely", "category": "test"},
            ]
    else:
        map_path = any(name == "maps" for name, _ in skill_profile.get("signals", []))
        kind = "map_path" if map_path else "timeline"
        categories = ("place", "direction", "place") if map_path else ("event",) * 3
        items = [
            {"label": f"Step {index + 1}", "text": topic_label, "category": category}
            for index, category in enumerate(categories)
        ]

    return {
        "kind": kind,
        "picture_clue": picture_clue,
        "items": items[:5],
    }


def normalize_visual_data(
    visual_data,
    subject,
    text,
    skill_profile,
    topic="",
    grade="",
    grounding_text="",
    answer_text="",
    picture_context="",
):
    fallback = default_visual_data(subject, text, skill_profile, topic, grade)
    answer_text = answer_text if isinstance(answer_text, str) else ""
    grounding = f"{grounding_text} {topic} {text}".casefold()
    picture_grounding = (
        picture_context if isinstance(picture_context, str) else ""
    ).casefold()
    signals = {
        name for name, _ in skill_profile.get("signals", [])
    }
    if not fallback["picture_clue"]:
        fallback["picture_clue"] = picture_clue_from_text(picture_grounding)
    if not fallback["picture_clue"]:
        fallback["picture_clue"] = picture_clue_from_blank(text, answer_text)
    if "sight word" in signals and not fallback["picture_clue"]:
        fallback["picture_clue"] = "book"
    if "sight word" in signals and answer_text.strip():
        fallback["items"] = [
            {
                "label": "Sight word",
                "text": answer_text.strip()[:18],
                "category": "word",
            },
            {
                "label": "Word card",
                "text": fallback["picture_clue"] or "Read it",
                "category": "example",
            },
        ]
    if subject == "Science" and "life cycle" in signals:
        required_kind = "cycle"
    elif subject == "Social Studies" and "maps" in signals:
        required_kind = "map_path"
    else:
        required_kind = None
    if (
        not isinstance(visual_data, dict)
        or visual_data.get("kind") not in VISUAL_DATA_KINDS.get(subject, set())
        or (
            required_kind is not None
            and visual_data.get("kind") != required_kind
        )
        or not isinstance(visual_data.get("items"), list)
    ):
        return fallback

    allowed_categories = VISUAL_DATA_CATEGORIES.get(visual_data["kind"], set())
    answer_tokens = [
        token
        for token in re.findall(r"[a-z0-9]+", answer_text.casefold())
        if token not in {"a", "an", "and", "for", "in", "of", "on", "the", "to"}
    ]
    items = []
    for item in visual_data["items"][:5]:
        if not isinstance(item, dict):
            continue
        label = item.get("label")
        item_text = item.get("text")
        category = item.get("category")
        if (
            not isinstance(label, str)
            or not isinstance(item_text, str)
            or not isinstance(category, str)
            or not label.strip()
            or not item_text.strip()
            or len(label) > 24
            or len(item_text) > 36
            or category not in allowed_categories
            or re.search(r"[<>]", label + item_text)
        ):
            continue
        key_tokens = [
            token
            for token in re.findall(r"[a-z0-9]+", item_text.casefold())
            if len(token) > 2
        ]
        item_answer_tokens = [
            token
            for token in re.findall(r"[a-z0-9]+", item_text.casefold())
            if token not in {"a", "an", "and", "for", "in", "of", "on", "the", "to"}
        ]
        if answer_tokens and item_answer_tokens:
            if (
                item_answer_tokens == answer_tokens
                or (
                    len(answer_tokens) > 1
                    and all(token in item_answer_tokens for token in answer_tokens)
                )
            ):
                continue
        if key_tokens and not any(
            re.search(rf"(?<!\w){re.escape(token.rstrip('s'))}s?(?!\w)", grounding)
            for token in key_tokens
        ):
            continue
        items.append(
            {
                "label": label.strip(),
                "text": item_text.strip(),
                "category": category,
            }
        )

    picture_clue = visual_data.get("picture_clue", "")
    if (
        not isinstance(picture_clue, str)
        or len(picture_clue) > 24
        or re.search(r"[^A-Za-z0-9' -]", picture_clue)
        or (
            picture_clue
            and not re.search(
                rf"(?<!\w){re.escape(picture_clue.casefold())}(?!\w)",
                picture_grounding,
            )
            and picture_clue != fallback["picture_clue"]
        )
    ):
        picture_clue = ""
    if not picture_clue:
        picture_clue = fallback["picture_clue"]

    if len(items) < 2:
        return fallback
    return {
        "kind": visual_data["kind"],
        "picture_clue": picture_clue,
        "items": items,
    }


def add_picture_clue_icon(root, concept, x, y, size, palette):
    concept = (concept or "picture").casefold().strip()
    cx = x + size / 2
    cy = y + size / 2
    scale = size / 64
    color = palette[2]
    accent = palette[3]
    outline = "#0F172A"

    def circle(px, py, radius, fill, stroke=outline, width=2):
        ET.SubElement(
            root,
            "circle",
            {
                "cx": f"{px:.1f}",
                "cy": f"{py:.1f}",
                "r": f"{radius:.1f}",
                "fill": fill,
                "stroke": stroke,
                "stroke-width": str(width),
            },
        )

    def ellipse(px, py, rx, ry, fill, stroke=outline, width=2):
        ET.SubElement(
            root,
            "ellipse",
            {
                "cx": f"{px:.1f}",
                "cy": f"{py:.1f}",
                "rx": f"{rx:.1f}",
                "ry": f"{ry:.1f}",
                "fill": fill,
                "stroke": stroke,
                "stroke-width": str(width),
            },
        )

    def polygon(points, fill):
        ET.SubElement(
            root,
            "polygon",
            {
                "points": " ".join(
                    f"{x + px * scale:.1f},{y + py * scale:.1f}"
                    for px, py in points
                ),
                "fill": fill,
                "stroke": outline,
                "stroke-width": "2",
                "stroke-linejoin": "round",
            },
        )

    def line(x1, y1, x2, y2, stroke=outline, width=2):
        ET.SubElement(
            root,
            "line",
            {
                "x1": f"{x + x1 * scale:.1f}",
                "y1": f"{y + y1 * scale:.1f}",
                "x2": f"{x + x2 * scale:.1f}",
                "y2": f"{y + y2 * scale:.1f}",
                "stroke": stroke,
                "stroke-width": str(width),
                "stroke-linecap": "round",
            },
        )

    circle(cx, cy, size * 0.47, palette[0], "#0284C7", 2)
    if concept in {"cat", "dog", "rabbit", "bunny"}:
        if concept == "cat":
            polygon([(14, 25), (18, 8), (31, 18)], color)
            polygon([(34, 18), (48, 8), (51, 26)], color)
        elif concept in {"rabbit", "bunny"}:
            ellipse(x + 25 * scale, y + 15 * scale, 7 * scale, 18 * scale, color)
            ellipse(x + 40 * scale, y + 15 * scale, 7 * scale, 18 * scale, color)
        else:
            ellipse(x + 15 * scale, y + 27 * scale, 8 * scale, 17 * scale, color)
            ellipse(x + 49 * scale, y + 27 * scale, 8 * scale, 17 * scale, color)
        ellipse(cx, y + 37 * scale, 19 * scale, 17 * scale, color)
        circle(x + 26 * scale, y + 36 * scale, 1.8 * scale, outline, outline, 1)
        circle(x + 38 * scale, y + 36 * scale, 1.8 * scale, outline, outline, 1)
        polygon([(29, 42), (35, 42), (32, 46)], "#FB7185")
        line(18, 42, 27, 44)
        line(37, 44, 46, 42)
    elif concept in {"bird", "fish", "bee", "bug", "butterfly"}:
        if concept == "fish":
            ellipse(cx, cy, 18 * scale, 12 * scale, color)
            polygon([(14, 32), (3, 21), (3, 43)], accent)
            circle(x + 46 * scale, y + 29 * scale, 2 * scale, outline, outline, 1)
        elif concept == "bird":
            ellipse(cx, cy + 2 * scale, 17 * scale, 13 * scale, color)
            polygon([(47, 29), (59, 34), (47, 39)], "#F97316")
            ellipse(x + 27 * scale, y + 35 * scale, 9 * scale, 6 * scale, accent, outline, 1)
            circle(x + 43 * scale, y + 28 * scale, 2 * scale, outline, outline, 1)
        elif concept == "butterfly":
            ellipse(x + 20 * scale, y + 26 * scale, 12 * scale, 10 * scale, color)
            ellipse(x + 44 * scale, y + 26 * scale, 12 * scale, 10 * scale, accent)
            ellipse(x + 20 * scale, y + 41 * scale, 9 * scale, 7 * scale, accent)
            ellipse(x + 44 * scale, y + 41 * scale, 9 * scale, 7 * scale, color)
            ellipse(cx, cy, 3 * scale, "#7C3AED")
            line(30, 18, 26, 10, "#7C3AED")
            line(34, 18, 39, 10, "#7C3AED")
        else:
            ellipse(cx, cy, 14 * scale, 17 * scale, color)
            circle(x + 22 * scale, y + 18 * scale, 8 * scale, accent)
            circle(x + 42 * scale, y + 18 * scale, 8 * scale, accent)
            for px in (20, 44):
                line(px, 40, px - 8, 50)
                line(px, 40, px + 8, 50)
            circle(x + 27 * scale, y + 25 * scale, 1.6 * scale, outline, outline, 1)
            circle(x + 37 * scale, y + 25 * scale, 1.6 * scale, outline, outline, 1)
    elif concept in {"sun", "moon", "star"}:
        if concept == "sun":
            for angle in range(0, 360, 45):
                radians = math.radians(angle)
                line(
                    32 + 22 * math.cos(radians),
                    32 + 22 * math.sin(radians),
                    32 + 28 * math.cos(radians),
                    32 + 28 * math.sin(radians),
                    "#F59E0B",
                    3,
                )
            circle(cx, cy, 17 * scale, "#FDE047", "#B45309", 2)
        elif concept == "star":
            polygon([(32, 6), (38, 25), (58, 25), (42, 37), (48, 57), (32, 45), (16, 57), (22, 37), (6, 25), (26, 25)], "#FDE047")
        else:
            circle(cx, cy, 21 * scale, "#FDE68A", "#B45309", 2)
            circle(x + 43 * scale, y + 23 * scale, 19 * scale, palette[0], palette[0], 0)
    elif concept in {"apple", "flower", "tree", "plant", "seed"}:
        if concept == "apple":
            circle(cx, cy + 4 * scale, 18 * scale, "#FB7185")
            line(32, 18, 34, 10, "#166534", 3)
            ellipse(x + 40 * scale, y + 15 * scale, 8 * scale, 4 * scale, "#4ADE80")
        elif concept == "flower":
            for px, py in ((32, 16), (45, 28), (40, 43), (24, 43), (19, 28)):
                circle(x + px * scale, y + py * scale, 8 * scale, "#F9A8D4")
            circle(cx, y + 31 * scale, 8 * scale, "#FDE047")
            line(32, 39, 32, 56, "#15803D", 3)
            ellipse(x + 24 * scale, y + 49 * scale, 7 * scale, 3 * scale, "#4ADE80")
        elif concept in {"tree", "plant"}:
            ET.SubElement(root, "rect", {"x": f"{x + 27 * scale:.1f}", "y": f"{y + 34 * scale:.1f}", "width": f"{10 * scale:.1f}", "height": f"{21 * scale:.1f}", "rx": "2", "fill": "#92400E"})
            for px, py in ((23, 30), (39, 30), (31, 20)):
                circle(x + px * scale, y + py * scale, 12 * scale, "#4ADE80")
        else:
            ellipse(cx, cy, 12 * scale, 18 * scale, "#FDE68A")
            line(23, 27, 41, 37, "#F59E0B", 2)
    elif concept in {"house", "bridge", "boat", "ship"}:
        if concept == "house":
            ET.SubElement(root, "rect", {"x": f"{x + 15 * scale:.1f}", "y": f"{y + 29 * scale:.1f}", "width": f"{34 * scale:.1f}", "height": f"{25 * scale:.1f}", "rx": "2", "fill": "#FDE68A", "stroke": outline, "stroke-width": "2"})
            polygon([(12, 31), (32, 12), (53, 31)], "#FB7185")
            ET.SubElement(root, "rect", {"x": f"{x + 28 * scale:.1f}", "y": f"{y + 40 * scale:.1f}", "width": f"{9 * scale:.1f}", "height": f"{14 * scale:.1f}", "fill": "#7C3AED", "stroke": outline, "stroke-width": "1"})
        elif concept == "boat" or concept == "ship":
            polygon([(10, 40), (54, 40), (46, 52), (20, 52)], "#38BDF8")
            polygon([(28, 12), (28, 38), (12, 38)], "#FDE68A")
            line(30, 12, 30, 40, outline, 2)
        else:
            line(9, 40, 55, 40, "#92400E", 4)
            for px in (18, 32, 46):
                line(px, 40, px, 50, "#92400E", 3)
            line(13, 51, 51, 51, "#38BDF8", 3)
    elif concept in {"map", "book", "hat"}:
        if concept == "hat":
            ET.SubElement(root, "rect", {"x": f"{x + 16 * scale:.1f}", "y": f"{y + 27 * scale:.1f}", "width": f"{32 * scale:.1f}", "height": f"{22 * scale:.1f}", "rx": "5", "fill": "#A78BFA", "stroke": outline, "stroke-width": "2"})
            ET.SubElement(root, "rect", {"x": f"{x + 9 * scale:.1f}", "y": f"{y + 45 * scale:.1f}", "width": f"{46 * scale:.1f}", "height": f"{7 * scale:.1f}", "rx": "3", "fill": "#8B5CF6", "stroke": outline, "stroke-width": "2"})
        elif concept == "map":
            ET.SubElement(root, "rect", {"x": f"{x + 12 * scale:.1f}", "y": f"{y + 15 * scale:.1f}", "width": f"{40 * scale:.1f}", "height": f"{36 * scale:.1f}", "rx": "3", "fill": "#FEF3C7", "stroke": outline, "stroke-width": "2"})
            line(25, 16, 25, 50, "#0EA5E9", 2)
            line(40, 16, 40, 50, "#0EA5E9", 2)
            circle(x + 33 * scale, y + 31 * scale, 4 * scale, "#EF4444")
        else:
            ET.SubElement(root, "rect", {"x": f"{x + 13 * scale:.1f}", "y": f"{y + 15 * scale:.1f}", "width": f"{38 * scale:.1f}", "height": f"{36 * scale:.1f}", "rx": "3", "fill": "#FDE68A", "stroke": outline, "stroke-width": "2"})
            line(32, 16, 32, 50, "#7C3AED", 2)
            line(18, 27, 27, 27, "#0284C7", 2)
            line(37, 27, 47, 27, "#0284C7", 2)
    elif concept in {"said", "say"}:
        ET.SubElement(
            root,
            "rect",
            {
                "x": f"{x + 10 * scale:.1f}",
                "y": f"{y + 13 * scale:.1f}",
                "width": f"{44 * scale:.1f}",
                "height": f"{31 * scale:.1f}",
                "rx": "10",
                "fill": "#FFFFFF",
                "stroke": outline,
                "stroke-width": "2",
            },
        )
        polygon([(21, 43), (18, 54), (32, 43)], "#FFFFFF")
        for px in (24, 32, 40):
            circle(x + px * scale, y + 29 * scale, 2 * scale, "#7C3AED", "#7C3AED", 1)
    elif concept in {"egg", "water", "rain"}:
        if concept == "egg":
            ellipse(cx, cy, 15 * scale, 22 * scale, "#FEF3C7")
            line(19, 33, 45, 33, "#F59E0B", 3)
        else:
            for px, py in ((22, 25), (35, 18), (43, 35)):
                ellipse(x + px * scale, y + py * scale, 5 * scale, 8 * scale, "#38BDF8")
    else:
        # A labeled picture tile avoids substituting an unrelated object.
        ET.SubElement(root, "rect", {"x": f"{x + 11 * scale:.1f}", "y": f"{y + 12 * scale:.1f}", "width": f"{42 * scale:.1f}", "height": f"{40 * scale:.1f}", "rx": "8", "fill": palette[2], "stroke": outline, "stroke-width": "2"})


def make_subject_specific_svg(
    subject,
    question_text,
    skill_profile,
    topic="",
    variation=0,
    visual_data=None,
    grade="",
    grounding_text="",
):
    question_text = question_text if isinstance(question_text, str) else ""
    topic = topic if isinstance(topic, str) else ""
    combined = f"{topic} {question_text}".casefold()
    topic_label = " ".join(
        re.findall(r"[A-Za-z0-9'-]+", topic or skill_profile.get("topic_anchor", ""))
    )[:24]
    if not topic_label:
        topic_label = subject
    subject_label = {
        "Reading & Comprehension": "Reading",
        "Grammar & Writing": "Grammar",
        "Spelling, Phonics & Vocabulary": "Phonics",
        "Social Studies": "History",
    }.get(subject, subject)

    if subject == "Math":
        if skill_profile.get("kind") == "place_value_offset":
            place_value = parse_place_value_prompt(question_text)
            if place_value:
                step, direction, base = place_value
                return make_place_value_number_line_svg(step, base, direction)
            digit_count = skill_profile.get("digit_count")
            bases = [
                value
                for value, _, _ in extract_math_number_mentions(question_text)
                if value not in skill_profile.get("offsets", set())
                and (
                    digit_count is None
                    or len(str(value)) == digit_count
                )
            ]
            if bases:
                step = min(skill_profile.get("offsets", {10}))
                direction = (
                    "more"
                    if "more" in skill_profile.get("directions", set())
                    else "less"
                )
                return make_place_value_number_line_svg(
                    step,
                    bases[0],
                    direction,
                )
        if skill_profile.get("kind") != "place_value_offset":
            exact_math_svg = make_grouped_dot_math_svg(question_text)
            if exact_math_svg:
                return exact_math_svg

    root = ET.Element(
        "svg",
        {"viewBox": "0 0 320 180", "width": "320", "height": "180"},
    )
    palette = (
        ("#E0F2FE", "#BAE6FD", "#FDE68A", "#BBF7D0")
        if variation % 2 == 0
        else ("#FFF1F2", "#FBCFE8", "#C4B5FD", "#A7F3D0")
    )
    ET.SubElement(root, "title").text = f"{subject_label}: {topic_label}"
    ET.SubElement(
        root,
        "rect",
        {
            "x": "3",
            "y": "3",
            "width": "314",
            "height": "174",
            "rx": "20",
            "fill": palette[0],
            "stroke": "#0284C7",
            "stroke-width": "3",
        },
    )

    def add_text(x, y, text, size=14, anchor="middle", weight="bold"):
        element = ET.SubElement(
            root,
            "text",
            {
                "x": str(x),
                "y": str(y),
                "text-anchor": anchor,
                "fill": "#0F172A",
                "font-size": str(size),
                "font-weight": weight,
            },
        )
        element.text = text[:28]

    def add_card(x, y, width, height, label, fill):
        ET.SubElement(
            root,
            "rect",
            {
                "x": str(x),
                "y": str(y),
                "width": str(width),
                "height": str(height),
                "rx": "12",
                "fill": fill,
                "stroke": "#0F172A",
                "stroke-width": "2",
            },
        )
        add_text(x + width / 2, y + height / 2 + 5, label, 13)

    if not isinstance(visual_data, dict) or not isinstance(
        visual_data.get("items"), list
    ):
        visual_data = normalize_visual_data(
            visual_data,
            subject,
            question_text,
            skill_profile,
            topic,
            grade,
            grounding_text,
            picture_context=f"{topic} {question_text}",
        )
    visual_items = visual_data["items"]

    def add_visual_card(x, y, width, height, item, fill):
        ET.SubElement(
            root,
            "rect",
            {
                "x": str(x),
                "y": str(y),
                "width": str(width),
                "height": str(height),
                "rx": "10",
                "fill": fill,
                "stroke": "#0F172A",
                "stroke-width": "2",
            },
        )
        label = item["label"][:16]
        content = item["text"][:20]
        add_text(x + width / 2, y + 15, label, 9)
        add_text(x + width / 2, y + 36, content, 12)

    def add_circle(cx, cy, radius, fill, stroke="#0F172A", width=2):
        ET.SubElement(
            root,
            "circle",
            {
                "cx": str(cx),
                "cy": str(cy),
                "r": str(radius),
                "fill": fill,
                "stroke": stroke,
                "stroke-width": str(width),
            },
        )

    def add_arrow(x1, y1, x2, y2, color="#7C3AED"):
        ET.SubElement(
            root,
            "line",
            {
                "x1": str(x1),
                "y1": str(y1),
                "x2": str(x2),
                "y2": str(y2),
                "stroke": color,
                "stroke-width": "3",
                "stroke-linecap": "round",
            },
        )
        angle = math.atan2(y2 - y1, x2 - x1)
        base_x = x2 - 9 * math.cos(angle)
        base_y = y2 - 9 * math.sin(angle)
        side_x = 5 * math.sin(angle)
        side_y = 5 * math.cos(angle)
        polygon_points = (
            f"{x2},{y2} {base_x + side_x},{base_y - side_y} "
            f"{base_x - side_x},{base_y + side_y}"
        )
        ET.SubElement(
            root,
            "polygon",
            {
                "points": polygon_points,
                "fill": color,
                "stroke": color,
                "stroke-width": "1",
            },
        )

    add_text(160, 30, topic_label, 16)

    if subject == "Math":
        if skill_profile.get("kind") == "place_value_offset":
            for index, label in enumerate(("HUNDREDS", "TENS", "ONES")):
                add_card(18 + index * 98, 70, 88, 52, label, palette[index + 1])
            offsets = sorted(skill_profile.get("offsets", {10}))
            directions = skill_profile.get("directions", {"more", "less"})
            direction_label = "/".join(
                label for label in ("more", "less") if label in directions
            )
            add_text(
                160,
                151,
                f"{'/'.join(map(str, offsets))} {direction_label}",
                12,
                weight="normal",
            )
        else:
            numbers = [
                value
                for value, _, _ in extract_math_number_mentions(question_text)
            ][:3]
        if skill_profile.get("kind") != "place_value_offset" and numbers:
            for index, value in enumerate(numbers):
                add_card(20 + index * 98, 70, 82, 55, str(value), palette[index + 1])
            add_text(160, 151, "Use the numbers in the problem", 12, weight="normal")
        elif skill_profile.get("kind") != "place_value_offset":
            add_card(32, 72, 256, 52, topic_label, palette[1])
            add_text(160, 151, "Math idea", 13, weight="normal")
    elif subject == "Spelling, Phonics & Vocabulary":
        signals = {name for name, _ in skill_profile.get("signals", [])}
        early_reader = grade in ("Kindergarten", "1st Grade")
        picture_clue = visual_data.get("picture_clue", "")
        is_sight_word = "sight word" in signals
        if early_reader and picture_clue:
            add_picture_clue_icon(root, picture_clue, 20, 72, 58, palette)

        if is_sight_word:
            card_x = 96 if early_reader else 44
            add_picture_clue_icon(root, "book", 20, 72, 58, palette)
            add_visual_card(
                card_x,
                72,
                205,
                58,
                {
                    "label": "Sight-word clue",
                    "text": "Read each choice",
                    "category": "word",
                },
                palette[2],
            )
            add_text(card_x + 102, 151, "Sight-word picture card", 12, weight="normal")
        else:
            blank_word = re.search(r"\b[a-z]{1,}(?:_[a-z]*)+\b", combined)
            if blank_word:
                tiles = [
                    "?" if character == "_" else character
                    for character in blank_word.group()
                ][:6]
            else:
                tiles = [
                    item["text"][:8]
                    for item in visual_items
                    if item["category"] in {"letter", "vowel", "consonant", "blend"}
                ][:6]
            if not tiles and any(name == "silent e" for name in signals):
                tiles = ["V", "C", "V", "E"]
            if not tiles:
                tiles = ["SOUND", "SOUND", "SOUND"]
            left = 104 if early_reader and picture_clue else 20
            available_width = 300 - left
            gap = 5
            tile_width = min(54, (available_width - gap * (len(tiles) - 1)) / len(tiles))
            start_x = left + (available_width - (tile_width * len(tiles) + gap * (len(tiles) - 1))) / 2
            tile_text = ET.SubElement(
                root,
                "text",
                {
                    "y": "105",
                    "text-anchor": "middle",
                    "fill": "#0F172A",
                    "font-size": "13",
                    "font-weight": "bold",
                },
            )
            for index, tile in enumerate(tiles):
                x = start_x + index * (tile_width + gap)
                fill = palette[2] if tile.lower() in {"a", "e", "i", "o", "u", "v"} else palette[1]
                ET.SubElement(
                    root,
                    "rect",
                    {
                        "x": f"{x:.1f}",
                        "y": "73",
                        "width": f"{tile_width:.1f}",
                        "height": "55",
                        "rx": "8",
                        "fill": fill,
                        "stroke": "#0F172A",
                        "stroke-width": "2",
                    },
                )
                ET.SubElement(
                    tile_text,
                    "tspan",
                    {"x": f"{x + tile_width / 2:.1f}"},
                ).text = tile[:8]
            add_text(160, 153, "Sound-box letter tiles", 12, weight="normal")
    elif subject == "Grammar & Writing":
        defaults = [
            {"label": "Noun", "text": "who or what", "category": "noun"},
            {"label": "Verb", "text": "action", "category": "verb"},
            {"label": "Punctuation", "text": ".", "category": "punctuation"},
        ]
        cards_by_category = {
            item["category"]: item for item in visual_items
        }
        items = [
            cards_by_category.get(item["category"], item)
            for item in defaults
        ]
        items.extend(
            item for item in visual_items
            if item["category"] == "adjective"
        )
        fills = {
            "noun": "#BFDBFE",
            "verb": "#BBF7D0",
            "adjective": "#FBCFE8",
            "punctuation": "#FDE68A",
            "other": "#DDD6FE",
        }
        card_width = 70
        gap = 6
        start_x = (320 - (card_width * len(items) + gap * (len(items) - 1))) / 2
        for index, item in enumerate(items):
            add_visual_card(
                start_x + index * (card_width + gap),
                72,
                card_width,
                58,
                item,
                fills.get(item["category"], "#E0F2FE"),
            )
        add_text(160, 153, "Build the sentence one part at a time", 11, weight="normal")
    elif subject == "Reading & Comprehension":
        early_reader = grade in ("Kindergarten", "1st Grade")
        picture_clue = visual_data.get("picture_clue", "")
        card_x = 102 if early_reader and picture_clue else 18
        if early_reader and picture_clue:
            add_picture_clue_icon(root, picture_clue, 20, 72, 58, palette)
            add_text(49, 151, picture_clue[:12].title(), 11)
        clue_items = [
            item for item in visual_items
            if item["category"] in {"clue", "detail"}
        ][:3]
        if len(clue_items) < 2:
            clue_items = [
                {"label": "Text clue", "text": "Find a clue", "category": "clue"},
                {"label": "Story detail", "text": topic_label, "category": "detail"},
            ]
        card_width = (302 - card_x) / min(3, len(clue_items)) - 6
        for index, item in enumerate(clue_items):
            add_visual_card(
                card_x + index * (card_width + 6),
                76,
                card_width,
                56,
                item,
                (palette[2], palette[1], palette[3])[index % 3],
            )
        add_text(160, 153, "Picture clue + proof from the text", 11, weight="normal")
    elif subject == "Science":
        science_items = visual_items[:4]
        fills = (palette[2], palette[1], palette[3], "#C4B5FD")
        if visual_data["kind"] == "cycle":
            positions = (
                ((155, 65), (245, 112), (65, 112), (155, 145))
                if len(science_items) > 3
                else ((160, 66), (250, 122), (70, 122), (160, 145))
            )
            centers = positions[:len(science_items)]
            for index, (cx, cy) in enumerate(centers):
                nx, ny = centers[(index + 1) % len(centers)]
                add_arrow(cx, cy, nx, ny, "#7C3AED")
            for index, (cx, cy) in enumerate(centers):
                item = science_items[index]
                add_circle(cx, cy, 27, fills[index % len(fills)])
                add_text(cx, cy - 3, item["label"][:10], 8)
                add_text(cx, cy + 10, item["text"][:12], 8)
        else:
            card_width = 84
            gap = 15
            start_x = (320 - (card_width * len(science_items) + gap * (len(science_items) - 1))) / 2
            for index, item in enumerate(science_items):
                x = start_x + index * (card_width + gap)
                if index:
                    add_arrow(x - 14, 103, x - 3, 103)
                add_visual_card(x, 76, card_width, 55, item, fills[index % len(fills)])
        add_text(160, 159, topic_label, 11, weight="normal")
    elif subject == "Social Studies":
        history_items = visual_items[:4]
        fills = (palette[1], palette[2], palette[3], "#C4B5FD")
        if visual_data["kind"] == "map_path":
            ET.SubElement(
                root,
                "rect",
                {"x": "15", "y": "54", "width": "290", "height": "105", "rx": "18", "fill": "#DCFCE7", "stroke": "#15803D", "stroke-width": "2"},
            )
            ET.SubElement(
                root,
                "polyline",
                {"points": "40,130 95,85 155,120 220,78 280,115", "fill": "none", "stroke": "#7C3AED", "stroke-width": "5", "stroke-dasharray": "7 5", "stroke-linecap": "round"},
            )
            for index, item in enumerate(history_items):
                x, y = ((40, 130), (95, 85), (155, 120), (220, 78))[
                    index % 4
                ]
                add_circle(x, y, 7, fills[index % len(fills)])
                add_text(x, y - 11, item["text"][:12], 8)
            add_text(268, 139, history_items[-1]["text"][:10], 8)
        else:
            start_x = 38
            gap = 7
            card_width = (244 - gap * (len(history_items) - 1)) / len(history_items)
            for index, item in enumerate(history_items):
                x = start_x + index * (card_width + gap)
                if index:
                    add_arrow(x - 7, 104, x - 1, 104)
                add_visual_card(
                    x,
                    77,
                    card_width,
                    56,
                    item,
                    fills[index % len(fills)],
                )
        add_text(160, 159, "Follow the places or events", 11, weight="normal")
    else:
        add_card(32, 72, 256, 52, topic_label, palette[1])

    return sanitize_svg(
        ET.tostring(root, encoding="unicode", short_empty_elements=True)
    )


def demo_question_guidance(question, grade, interest, subject):
    theme = demo_interest_word(interest)
    question_text = question["question"].casefold()
    spelling_subject = subject == "Spelling, Phonics & Vocabulary"
    vocabulary_question = spelling_subject and any(
        word in question_text
        for word in ("brave", "synonym", "meaning", "definition")
    )
    early_reader = grade in ("Kindergarten", "1st Grade")
    if early_reader:
        hint_two = {
            "Math": (
                f"Picture {theme} toys in your mind. "
                "Count them slowly, one by one."
            ),
            "Reading & Comprehension": (
                f"Picture a {theme} tale in your mind. "
                "Find one clue from the story."
            ),
            "Grammar & Writing": (
                f"Build a short {theme} sentence. "
                "Find what the subject does."
            ),
            "Spelling, Phonics & Vocabulary": (
                (
                    f"Think about a brave {theme} hero. "
                    "Find a word with like meaning."
                )
                if vocabulary_question
                else (
                    f"Tap each sound like {theme} steps. "
                    "Say the sounds, one by one."
                )
            ),
            "Science": (
                f"Picture a {theme} test in your mind. "
                "Notice what changes after the test."
            ),
            "Social Studies": (
                f"Put events on a {theme} timeline. "
                "Find the event that comes first."
            ),
        }
        hint_three_steps = {
            "Math": (
                "Read both numbers very carefully.",
                "Start with the first number.",
                "Follow each counting clue slowly.",
                "Compare your count to each choice.",
            ),
            "Reading & Comprehension": (
                "Read the question once more.",
                "Find a clue from the story.",
                "Match it to one story detail.",
                "Pick the detail that best fits.",
            ),
            "Grammar & Writing": (
                "Read the whole sentence aloud.",
                "Find what the question asks.",
                "Use sentence clues to spot the word.",
                "Compare the choices and choose.",
            ),
            "Spelling & Vocabulary": (
                (
                    "Read the sentence around the word.",
                    "Think about what the word means.",
                    "Find a word with the same meaning.",
                    "Choose the best fitting word.",
                )
                if vocabulary_question
                else (
                    "Say each sound in the word.",
                    "Tap each sound you hear.",
                    "Match sounds to the letters.",
                    "Choose the spelling that fits.",
                )
            ),
            "Science": (
                "Name what happened at the start.",
                "Notice what changed right afterward.",
                "Match the cause to its effect.",
                "Choose the result the test shows.",
            ),
            "Social Studies": (
                "Find the event that came first.",
                "Place each later event in order.",
                "Compare the timeline with each choice.",
                "Choose the event that fits best.",
            ),
        }
        another_way = {
            "Math": (
                f"Draw {theme} stars for both numbers. "
                "Count every star one by one."
            ),
            "Reading & Comprehension": (
                f"Picture a {theme} story in your mind. "
                "Find one clue from the story. "
                "Match it to a helpful detail."
            ),
            "Grammar & Writing": (
                f"Make a sentence about a {theme} friend. "
                "Find who or what acts. "
                "Then find the action word."
            ),
            "Spelling & Vocabulary": (
                (
                    f"Picture a brave {theme} hero. "
                    "Find a word that means brave."
                )
                if vocabulary_question
                else (
                    f"Use some {theme} letter tiles. "
                    "Say every sound you hear. "
                    "Put the tiles in sound order."
                )
            ),
            "Science": (
                f"Picture a {theme} test in your mind. "
                "Watch what happens at the start. "
                "Name the change you can see."
            ),
            "Social Studies": (
                f"Picture a {theme} timeline in your mind. "
                "Find the event that happens first. "
                "Put the next event after it."
            ),
        }
        opening_hint = f"Your hard work helps you learn. Think of a {theme} clue."
    else:
        hint_two = {
            "Math": (
                f"Imagine {theme} toys as counters. "
                "Count them one by one."
            ),
            "Reading & Comprehension": (
                f"Use a {theme} story clue. Match it to a detail."
            ),
            "Grammar & Writing": (
                f"Build a {theme} sentence. Find its action."
            ),
            "Spelling, Phonics & Vocabulary": (
                (
                    f"Picture a {theme} hero. Find a synonym."
                )
                if vocabulary_question
                else f"Tap each sound like {theme} steps."
            ),
            "Science": (
                f"Picture a {theme} test. Notice what changes."
            ),
            "Social Studies": (
                f"Place events on a {theme} timeline. Find what comes first."
            ),
        }
        hint_three_steps = {
            "Math": (
                "Read both numbers carefully.",
                "Start with the first number.",
                "Follow the counting clue slowly.",
                "Compare your count with each choice.",
            ),
            "Reading & Comprehension": (
                "Read the question once more.",
                "Find a clue in the story.",
                "Match that clue to a story detail.",
                "Choose the detail that best fits.",
            ),
            "Grammar & Writing": (
                "Read the whole sentence aloud.",
                "Find what the question asks.",
                "Use sentence clues to spot the word.",
                "Compare choices and pick the best fit.",
            ),
            "Spelling & Vocabulary": (
                (
                    "Read the sentence around the word.",
                    "Think about what the word means.",
                    "Find a word with similar meaning.",
                    "Choose the meaning that fits best.",
                )
                if vocabulary_question
                else (
                    "Say the word slowly.",
                    "Tap each sound you hear.",
                    "Match each sound to its letter.",
                    "Choose the spelling that fits.",
                )
            ),
            "Science": (
                "Name what happened at the start.",
                "Notice what changed afterward.",
                "Match the cause to its effect.",
                "Choose the result the test shows.",
            ),
            "Social Studies": (
                "Find the earliest event.",
                "Put later events in order.",
                "Compare the timeline with each choice.",
                "Choose the event that fits.",
            ),
        }
        another_way = {
            "Math": (
                f"Draw {theme} stars for both numbers. "
                "Count the stars one by one."
            ),
            "Reading & Comprehension": (
                f"Picture a {theme} story in your mind. "
                "Find one clue in the story. "
                "Match it to a helpful detail."
            ),
            "Grammar & Writing": (
                f"Make a sentence about {theme}. "
                "Find who or what acts. "
                "Then find the action word."
            ),
            "Spelling & Vocabulary": (
                f"Picture a {theme} hero in trouble. "
                "Find a word with a similar meaning."
                if vocabulary_question
                else (
                    f"Use {theme} letter tiles. "
                    "Say every sound you hear. "
                    "Put the tiles in order."
                )
            ),
            "Science": (
                f"Picture a {theme} test in your mind. "
                "Watch what happens at the start. "
                "Then name the change you see."
            ),
            "Social Studies": (
                f"Picture a {theme} timeline in your mind. "
                "Find the event that happens first. "
                "Then place the next event after."
            ),
        }
        opening_hint = f"Nice try! Look for a {theme} clue."

    guidance_key = "Spelling & Vocabulary" if spelling_subject else subject
    hint_two = hint_two[subject]
    hint_three = "\n".join(
        [
            f"1. Picture a {theme} scene in your mind.",
            *(
                f"{step_number}. {step}"
                for step_number, step in enumerate(hint_three_steps[guidance_key], 2)
            ),
        ]
    )
    another_way_key = "Spelling & Vocabulary" if spelling_subject else subject
    wrong_index = next(
        option_index
        for option_index in range(len(question["options"]))
        if option_index != question["correct_index"]
    )
    return {
        **question,
        "hints": [
            {
                "text": opening_hint,
                "eliminate_option_index": wrong_index,
            },
            {"text": hint_two},
            {"text": hint_three},
        ],
        "another_way": another_way[another_way_key],
    }


def demo_lesson_for_subject(subject, grade, interest):
    actual_subject = "Math" if subject == "Auto-Detect" else subject
    if actual_subject == "Math":
        sample_interest = interest or "dinosaurs"
        questions = [
            {
                **question,
                "question": question["question"].replace("{interest}", sample_interest),
            }
            for question in DEMO_LESSON["questions"]
        ]
        worksheet_problems = [
            {
                **problem,
                "question": problem["question"].replace("{interest}", sample_interest),
            }
            for problem in DEMO_LESSON["worksheet_problems"]
        ]
        visual_diagram = {
            "kind": "number_line",
            "title": "Count on from eight",
            "items": [
                {"label": "Start", "text": "8", "category": "number"},
                {"label": "Jump +2", "text": "10", "category": "number"},
                {"label": "Jump +3", "text": "?", "category": "unknown"},
            ],
        }
        home_activity = ""
    else:
        demo_subject = (
            demo_spelling_data_for_grade(grade)
            if actual_subject == "Spelling, Phonics & Vocabulary"
            else DEMO_SUBJECT_DATA[actual_subject]
        )
        questions = [dict(question) for question in demo_subject["questions"]]
        worksheet_problems = [
            dict(problem) for problem in demo_subject["worksheet_problems"]
        ]
        visual_diagram = {
            **demo_subject["visual_diagram"],
            "items": [
                dict(item) for item in demo_subject["visual_diagram"]["items"]
            ],
        }
        home_activity = demo_subject["home_activity"]

    demo_topics = {
        "Math": ("Counting on with addition", "single-digit addition"),
        "Reading & Comprehension": ("Rabbit story clues", "sequence and text details"),
        "Grammar & Writing": ("Word jobs in a sentence", "noun verb adjective identification"),
        "Spelling, Phonics & Vocabulary": ("Letter sounds and word patterns", "phonics and sight words"),
        "Science": ("Cause and effect in a home test", "cause and effect"),
        "Social Studies": ("Events on a community timeline", "timeline sequence"),
    }
    demo_topic, demo_skill = demo_topics[actual_subject]
    demo_analysis = {
        "topic": demo_topic,
        "core_skill": demo_skill,
        "difficulty_level": grade,
        "format": "concept",
    }
    demo_profile = infer_homework_skill_profile(
        "",
        demo_analysis,
        actual_subject,
    )
    questions = [
        demo_question_guidance(question, grade, interest, actual_subject)
        for question in questions
    ]
    visual_context = " ".join(
        [visual_diagram["title"]]
        + [
            item["text"]
            for item in visual_diagram["items"]
            if isinstance(item, dict) and isinstance(item.get("text"), str)
        ]
    )
    picture_source_context = (
        f"{demo_topic} {demo_explanation_for_subject(grade, actual_subject)} "
        f"{visual_context}"
    )
    visual_diagram["visual_data"] = normalize_visual_data(
        visual_diagram,
        actual_subject,
        visual_context,
        demo_profile,
        demo_topic,
        grade,
        demo_explanation_for_subject(grade, actual_subject),
        picture_context=picture_source_context,
    )
    visual_diagram["illustration_svg"] = make_subject_specific_svg(
        actual_subject,
        visual_context,
        demo_profile,
        demo_topic,
        visual_data=visual_diagram["visual_data"],
        grade=grade,
        grounding_text=demo_explanation_for_subject(grade, actual_subject),
    )
    for index, question in enumerate(questions):
        question_context = " ".join(
            [question["question"]]
            + [option for option in question.get("options", []) if isinstance(option, str)]
        )
        svg_question_context = question["question"]
        answer_index = question.get("correct_index", -1)
        if isinstance(answer_index, int) and 0 <= answer_index < len(
            question.get("options", [])
        ):
            visual_grounding = (
                f"{demo_topic} {question_context} "
                f"{question['options'][answer_index]}"
            )
        else:
            visual_grounding = f"{demo_topic} {question_context}"
        question["visual_data"] = normalize_visual_data(
            question.get("visual_data"),
            actual_subject,
            svg_question_context,
            demo_profile,
            demo_topic,
            grade,
            visual_grounding,
            question["options"][answer_index]
            if isinstance(answer_index, int)
            and 0 <= answer_index < len(question.get("options", []))
            else "",
            picture_context=(
                f"{picture_source_context} {question['question']}"
            ),
        )
        question["illustration_svg"] = make_subject_specific_svg(
            actual_subject,
            svg_question_context,
            demo_profile,
            demo_topic,
            index + 1,
            visual_data=question["visual_data"],
            grade=grade,
            grounding_text=visual_grounding,
        )
    for index, problem in enumerate(worksheet_problems):
        worksheet_grounding = (
            f"{demo_topic} {problem['question']} {problem['answer']}"
        )
        problem["visual_data"] = normalize_visual_data(
            problem.get("visual_data"),
            actual_subject,
            problem["question"],
            demo_profile,
            demo_topic,
            grade,
            worksheet_grounding,
            problem["answer"],
            picture_context=(
                f"{picture_source_context} {problem['question']}"
            ),
        )
        problem["illustration_svg"] = make_subject_specific_svg(
            actual_subject,
            problem["question"],
            demo_profile,
            demo_topic,
            index + 4,
            visual_data=problem["visual_data"],
            grade=grade,
            grounding_text=worksheet_grounding,
        )

    return {
        "subject": actual_subject,
        "explanation": demo_explanation_for_subject(grade, actual_subject),
        "visual_diagram": visual_diagram,
        "home_activity": home_activity,
        "parent_cheat_sheet": dict(DEMO_PARENT_CHEAT_SHEETS[actual_subject]),
        "questions": questions,
        "worksheet_problems": worksheet_problems,
        "celebration_emojis": demo_celebration_emojis(interest),
    }


def make_celebration_burst(celebration_emojis):
    emoji_particles = []
    for index, (x, y) in enumerate(EMOJI_BURST_POSITIONS):
        icon = html.escape(celebration_emojis[index % len(celebration_emojis)])
        emoji_particles.append(
            f'<span class="burst-emoji" style="--x:{x}vw;--y:{y}vh;'
            f'--delay:{(index % 4) * 0.035}s;--turn:{(index * 47) % 360}deg">'
            f"{icon}</span>"
        )

    confetti_colors = ("#ff6b6b", "#ffd93d", "#6bcB77", "#4d96ff", "#c77dff")
    confetti_particles = []
    for index in range(32):
        left = (index * 37) % 100
        drift = ((index % 9) - 4) * 2
        color = confetti_colors[index % len(confetti_colors)]
        confetti_particles.append(
            f'<span class="burst-confetti" style="--left:{left}%;--drift:{drift}vw;'
            f'--color:{color};--delay:{(index % 8) * 0.035}s"></span>'
        )

    return (
        '<div class="celebration-burst" aria-hidden="true">'
        + "".join(confetti_particles)
        + "".join(emoji_particles)
        + "</div>"
    )


def make_retry_feedback(hint, attempt_number, eliminated_option=None):
    eliminated_choice = ""
    if eliminated_option:
        eliminated_choice = (
            '<p class="eliminated-choice"><strong>Cross off this choice:</strong> '
            f"{html.escape(eliminated_option)}</p>"
        )
    return (
        '<div class="retry-card">'
        f"<strong>Helpful Hint {attempt_number} of 3</strong>"
        f'<p class="hint-copy">{html.escape(hint)}</p>'
        f"{eliminated_choice}"
        "</div>"
    )


def make_worksheet(
    worksheet_problems,
    grade,
    interest,
    child_name="",
    subject="Math",
    homework_analysis=None,
    parent_cheat_sheet=None,
    print_version=KID_ONLY_PRINT_VERSION,
    main_illustration_svg=None,
):
    if print_version not in PRINT_VERSION_OPTIONS:
        raise ValueError("Choose a supported printable worksheet version.")

    problem_items = []
    for problem in worksheet_problems:
        question_class = (
            "problem-prompt math-equation"
            if "equation" in problem["format"].casefold()
            else "problem-prompt"
        )
        problem_illustration_svg = (
            make_grouped_dot_math_svg(problem["question"])
            if subject == "Math"
            else None
        ) or problem["illustration_svg"]
        problem_items.append(
            "<li class='worksheet-problem'>"
            f"<div class='problem-art'>{sanitize_svg(problem_illustration_svg)}</div>"
            "<div class='problem-content'>"
            f"<div class='{question_class}'>{html.escape(problem['question'])}</div>"
            "<div class='answer-box'><strong>Show your thinking</strong>"
            "<span class='work-space'></span></div>"
            "</div></li>"
        )
    problem_items = "\n".join(problem_items)
    safe_grade = html.escape(grade)
    safe_interest = html.escape(interest or "Everyday Adventures")
    safe_child_name = html.escape(child_name.strip())
    safe_subject = html.escape(subject)
    if main_illustration_svg is None:
        main_illustration_svg = demo_illustration_svg(subject, interest, subject)
    main_illustration_svg = sanitize_svg(main_illustration_svg)
    parent_page = ""
    parent_page_styles = ""
    if print_version == PARENT_PRINT_VERSION:
        if not isinstance(parent_cheat_sheet, dict):
            raise ValueError("The parent version needs a validated parent cheat sheet.")
        answer_items = "\n".join(
            f"<li>{html.escape(problem['answer'])}</li>"
            for problem in worksheet_problems
        )
        common_mistakes = "\n".join(
            f"<li>{html.escape(mistake)}</li>"
            for mistake in parent_cheat_sheet["common_mistakes_to_watch_for"]
        )
        analysis_summary = (
            '<p class="details"><strong>Subject:</strong> '
            f'{html.escape(subject)} &nbsp; | &nbsp; <strong>Practice theme:</strong> '
            f'{safe_interest}</p>'
        )
        if homework_analysis:
            analysis_summary += (
                '<p class="details"><strong>Practice focus:</strong> '
                f'{html.escape(homework_analysis["core_skill"])}'
                f' &nbsp; | &nbsp; <strong>Difficulty:</strong> '
                f'{html.escape(homework_analysis["difficulty_level"])}'
                f' &nbsp; | &nbsp; <strong>Format:</strong> '
                f'{html.escape(homework_analysis["format"])}</p>'
            )
        parent_page = f"""
  <section class="parent-page">
    <h2>Parent Answer Key</h2>
    <ol>
      {answer_items}
    </ol>
    <section class="parent-cheat-sheet">
      <h2>Parent Cheat Sheet</h2>
      {analysis_summary}
      <h3>How Schools Teach This</h3>
      <p>{html.escape(parent_cheat_sheet["how_schools_teach_this"])}</p>
      <h3>Common Mistakes to Watch For</h3>
      <ul>
        {common_mistakes}
      </ul>
    </section>
  </section>"""
        parent_page_styles = """
    .parent-page { page-break-before: always; break-before: page; }
    @media print {
      .parent-page { page-break-before: always; break-before: page; }
    }
"""
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>StudyPal Worksheet</title>
  <style>
    @page {{ margin: 0.7in; }}
    * {{ box-sizing: border-box; }}
    body {{ color: #0F172A; font: 16px/1.5 Arial, sans-serif; margin: 2rem auto; max-width: 760px; }}
    h1 {{ color: #0F172A; margin: 0 0 0.2rem; }}
    h2 {{ color: #0F172A; margin-top: 2rem; }}
    h3 {{ color: #0F172A; margin-bottom: 0.25rem; }}
    .details {{ color: #0F172A; }}
    .worksheet-banner {{
      align-items: center;
      background: linear-gradient(115deg, #fde68a, #fbcfe8 52%, #bfdbfe);
      border: 3px solid #7c3aed;
      border-radius: 22px;
      display: grid;
      gap: 1rem;
      grid-template-columns: 1.2fr 0.8fr;
      margin: 1rem 0;
      padding: 1rem 1.25rem;
    }}
    .workbook-kicker {{ font-size: 0.78rem; font-weight: 900; letter-spacing: 0.11em; text-transform: uppercase; }}
    .subject-pill {{ background: #ffffff; border: 2px solid #0F172A; border-radius: 999px; display: inline-block; font-weight: 800; margin-top: 0.35rem; padding: 0.2rem 0.7rem; }}
    .banner-art {{ background: rgba(255,255,255,0.65); border: 2px solid #ffffff; border-radius: 16px; padding: 0.25rem; }}
    .worksheet-header {{ background: #fffdf6; border: 2px solid #f59e0b; border-radius: 16px; margin: 1.25rem 0; padding: 1rem; }}
    .header-grid {{ display: grid; gap: 0.75rem 1rem; grid-template-columns: 2fr 1fr; }}
    .header-field {{ border-bottom: 2px solid #94a3b8; min-height: 1.8rem; }}
    .score-box {{ background: #fef3c7; border: 2px solid #d97706; border-radius: 10px; font-weight: 800; min-height: 2rem; padding: 0.45rem; }}
    .worksheet-problems {{ list-style-position: outside; padding-left: 1.6rem; }}
    .worksheet-problem {{
      align-items: start;
      background: #ffffff;
      border: 2px solid #c4b5fd;
      border-left: 8px solid #8b5cf6;
      border-radius: 16px;
      display: grid;
      gap: 0.85rem;
      grid-template-columns: minmax(100px, 0.32fr) 1fr;
      margin: 0.8rem 0;
      padding: 0.8rem;
      page-break-inside: avoid;
      break-inside: avoid;
    }}
    .worksheet-problem:nth-child(even) {{ border-left-color: #0ea5e9; }}
    .problem-art {{ background: #eff6ff; border: 1px solid #bfdbfe; border-radius: 12px; padding: 0.2rem; }}
    .problem-prompt {{ color: #0F172A; font-weight: 700; }}
    .math-equation {{ display: block; font: 900 1.55rem/1.35 "Cambria Math", "STIX Two Math", serif; }}
    .answer-box {{ background: #fffdf6; border: 2px dashed #f59e0b; border-radius: 12px; margin-top: 0.6rem; padding: 0.5rem 0.7rem; }}
    .work-space {{
      background: repeating-linear-gradient(to bottom, transparent 0, transparent calc(0.28in - 1px), #94a3b8 calc(0.28in - 1px), #94a3b8 0.28in);
      display: block;
      height: 0.84in;
      margin-top: 0.35rem;
    }}
    .parent-cheat-sheet {{ border-top: 3px dashed #8b5cf6; margin-top: 2rem; padding-top: 0.5rem; }}
    @media (max-width: 600px) {{
      .worksheet-banner {{ grid-template-columns: 1fr; }}
      .worksheet-problem {{ grid-template-columns: 1fr; }}
    }}
    @media print {{
      body {{ margin: 0; max-width: none; }}
      * {{ -webkit-print-color-adjust: exact !important; print-color-adjust: exact !important; }}
    }}
    {parent_page_styles}
  </style>
</head>
<body>
  <div class="worksheet-banner">
    <div>
      <div class="workbook-kicker">StudyPal illustrated workbook</div>
      <h1>Let's practice together!</h1>
      <span class="subject-pill">{safe_subject}</span>
    </div>
    <div class="banner-art">{main_illustration_svg}</div>
  </div>
  <div class="worksheet-header">
    <h2>StudyPal Worksheet</h2>
    <div class="header-grid">
      <div class="header-field"><strong>Name:</strong> {safe_child_name or "______________________________"}</div>
      <div class="header-field"><strong>Date:</strong> __________________</div>
      <div class="header-field"><strong>Grade:</strong> {safe_grade}</div>
      <div class="score-box">Score / Stars: ______ / ______</div>
    </div>
  </div>
  <ol class="worksheet-problems">
    {problem_items}
  </ol>
  {parent_page}
</body>
</html>"""


st.set_page_config(page_title="StudyPal", page_icon="")
try:
    configured_api_key = st.secrets.get("GEMINI_API_KEY", "")
except StreamlitSecretNotFoundError as exc:
    if exc.error_id != "no-secrets-found":
        raise
    configured_api_key = ""

session_defaults = {
    "lesson": None,
    "quiz_feedback": {},
    "attempts": {},
    "alternate_explanations": {},
    "worksheet_html": None,
    "worksheet_print_version": KID_ONLY_PRINT_VERSION,
    "child_profiles": {},
    "homework_history": [],
    "subjects_practiced": [],
    "problems_completed": 0,
    "pending_homework_history_id": None,
    "active_profile": None,
    "child_name": "",
    "child_grade": "Kindergarten",
    "child_interest": "",
    "demo_mode": False,
    "api_key": configured_api_key or "",
}
for key, default in session_defaults.items():
    if key not in st.session_state:
        st.session_state[key] = default

today = date.today().isoformat()
if st.session_state.get("stars_earned_date") != today:
    st.session_state.stars_earned_date = today
    st.session_state.stars_earned_today = 0
elif "stars_earned_today" not in st.session_state:
    st.session_state.stars_earned_today = 0
if st.session_state.get("study_snapshot_date") != today:
    st.session_state.study_snapshot_date = today
    st.session_state.problems_completed = 0
    st.session_state.subjects_practiced = []

pending_history_id = st.session_state.pop("pending_homework_history_id", None)
if pending_history_id:
    history_entry = next(
        (
            entry
            for entry in st.session_state.homework_history
            if entry["id"] == pending_history_id
        ),
        None,
    )
    if history_entry is not None:
        st.session_state.lesson = history_entry["lesson"]
        st.session_state.child_name = history_entry["child_name"]
        st.session_state.child_grade = history_entry["grade"]
        st.session_state.child_interest = history_entry["interest"]
        st.session_state.lesson_subject = history_entry["selected_subject"]
        profile_key = history_entry["child_name"].casefold()
        st.session_state.active_profile = (
            profile_key if profile_key in st.session_state.child_profiles else None
        )
        st.session_state.quiz_feedback = {}
        st.session_state.attempts = {}
        st.session_state.alternate_explanations = {}
        st.session_state.worksheet_html = None
        for question_number in range(1, 4):
            st.session_state.pop(f"quiz_choice_{question_number}", None)


def record_homework_history(lesson, selected_subject, grade, interest, child_name):
    homework_analysis = lesson.get("homework_analysis", {})
    if not isinstance(homework_analysis, dict):
        homework_analysis = {}
    core_skill = homework_analysis.get("core_skill")
    if not isinstance(core_skill, str) or not core_skill.strip():
        core_skill = "Practice lesson"
    entry = {
        "id": str(time.time_ns()),
        "lesson": lesson,
        "subject": lesson["subject"],
        "core_skill": core_skill.strip(),
        "grade": grade,
        "interest": sanitize_personal_information(interest.strip()),
        "child_name": child_name.strip(),
        "selected_subject": selected_subject,
        "created_at": time.strftime("%b %d, %I:%M %p"),
    }
    st.session_state.homework_history = [
        entry,
        *st.session_state.homework_history,
    ][:5]
    st.session_state.problems_completed += 1
    subjects_practiced = list(st.session_state.subjects_practiced)
    if entry["subject"] not in subjects_practiced:
        subjects_practiced.append(entry["subject"])
    st.session_state.subjects_practiced = subjects_practiced

st.markdown(
    """
    <style>
      @keyframes happy-bounce {
        0%, 100% { transform: translateY(0) rotate(-1deg); }
        50% { transform: translateY(-7px) rotate(1deg); }
      }
      @keyframes emoji-burst {
        0% {
          opacity: 0;
          transform: translate(-50%, -50%) scale(0.25) rotate(0deg);
        }
        12% { opacity: 1; }
        100% {
          opacity: 0;
          transform: translate(calc(-50% + var(--x)), calc(-50% + var(--y)))
            scale(1.25) rotate(var(--turn));
        }
      }
      @keyframes confetti-fall {
        0% { opacity: 0; transform: translate3d(0, -8vh, 0) rotate(0deg); }
        8% { opacity: 1; }
        100% {
          opacity: 0;
          transform: translate3d(var(--drift), 110vh, 0) rotate(720deg);
        }
      }
      html, body {
        background-color: #f8fafc !important;
        color: #0f172a !important;
        color-scheme: light !important;
      }
      .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
        background-color: #f8fafc !important;
        background-image: linear-gradient(145deg, #fff8df 0%, #fff1f6 52%, #eaf8ff 100%) !important;
        color: #0f172a !important;
        color-scheme: light !important;
      }
      [data-testid="stHeader"] {
        background-color: rgba(248, 250, 252, 0.96) !important;
      }
      [data-testid="stAppViewContainer"] {
        color-scheme: light !important;
      }
      [data-testid="stSidebar"] {
        background: #fffaf0 !important;
        color: #0f172a !important;
        color-scheme: light !important;
      }
      [data-testid="stExpander"] details > summary {
        background: linear-gradient(100deg, #e0f2fe, #fce7f3) !important;
        border: 2px solid #0284c7 !important;
        border-radius: 14px !important;
        color: #0f172a !important;
      }
      [data-testid="stExpander"] details > summary *,
      [data-testid="stExpander"] [data-testid="stExpanderDetails"] * {
        color: #0f172a !important;
        -webkit-text-fill-color: #0f172a !important;
      }
      [data-testid="stExpander"] [data-testid="stExpanderDetails"] {
        background: #ffffff !important;
        border: 1px solid #bfdbfe;
        border-radius: 0 0 14px 14px;
      }
      .stApp, .stApp button, .stApp input, .stApp textarea {
        font-family: "Comic Sans MS", "Trebuchet MS", sans-serif;
      }
      .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp h6,
      .stApp p, .stApp li, .stApp label,
      .stApp [data-testid="stWidgetLabel"],
      .stApp [data-testid="stWidgetLabel"] *,
      .stApp [data-testid="stMarkdownContainer"],
      .stApp [data-testid="stMarkdownContainer"] *,
      .stApp [data-testid="stText"],
      [data-testid="stVerticalBlockBorderWrapper"] {
        color: #0f172a !important;
      }
      .stApp h1, [data-testid="stAppViewContainer"] h1,
      .stApp [data-testid="stHeading"],
      .stApp [data-testid="stHeading"] * {
        color: #0f172a !important;
        font-weight: 900 !important;
        -webkit-text-fill-color: #0f172a !important;
      }
      .app-title {
        color: #0f172a !important;
        font-size: clamp(2.4rem, 6vw, 4rem) !important;
        font-weight: 900 !important;
        letter-spacing: -0.035em;
        -webkit-text-fill-color: #0f172a !important;
      }
      .app-tagline {
        color: #0f172a !important;
        font-size: 1.05rem;
        font-weight: 700;
        margin-top: -0.65rem;
      }
      .workbook-hero {
        align-items: center;
        background: linear-gradient(115deg, #fde68a, #fbcfe8 52%, #bfdbfe);
        border: 3px solid #7c3aed;
        border-radius: 26px;
        box-shadow: 0 10px 24px rgba(67, 55, 126, 0.13);
        color: #0f172a !important;
        display: grid;
        gap: 1rem;
        grid-template-columns: minmax(0, 1fr) minmax(180px, 0.72fr);
        margin: 0.5rem 0 1rem;
        padding: 1rem 1.25rem;
      }
      .workbook-hero-copy { color: #0f172a !important; }
      .workbook-hero-copy strong {
        color: #0f172a !important;
        display: block;
        font-size: clamp(1.25rem, 2.8vw, 1.8rem);
        line-height: 1.2;
      }
      .hero-kicker {
        background: #ffffff;
        border: 2px solid #0f172a;
        border-radius: 999px;
        color: #0f172a !important;
        display: inline-block;
        font-size: 0.8rem;
        font-weight: 900;
        margin-bottom: 0.55rem;
        padding: 0.2rem 0.7rem;
      }
      .hero-art {
        background: rgba(255,255,255,0.68);
        border: 2px solid #ffffff;
        border-radius: 18px;
        margin: 0;
        padding: 0.25rem;
      }
      .hero-art svg, .illustration-card svg, .illustration-frame svg,
      .banner-art svg {
        display: block;
        height: auto;
        max-height: 230px;
        width: 100%;
      }
      .workbook-section-banner {
        align-items: center;
        border: 2px solid #0f172a;
        border-radius: 18px;
        color: #0f172a !important;
        display: flex;
        gap: 0.85rem;
        margin: 1.1rem 0 0.6rem;
        padding: 0.7rem 1rem;
      }
      .lesson-section-banner { background: linear-gradient(100deg, #dbeafe, #ede9fe, #fce7f3); }
      .practice-section-banner { background: linear-gradient(100deg, #dcfce7, #fef3c7, #ffedd5); }
      .worksheet-section-banner { background: linear-gradient(100deg, #fbcfe8, #e0f2fe, #dcfce7); }
      .section-banner-icon { font-size: 2rem; line-height: 1; }
      .section-banner-copy { display: flex; flex-direction: column; }
      .section-banner-kicker {
        color: #0f172a !important;
        font-size: 0.72rem;
        font-weight: 900;
        letter-spacing: 0.1em;
        text-transform: uppercase;
      }
      .section-banner-copy strong {
        color: #0f172a !important;
        font-size: 1.25rem;
        line-height: 1.2;
      }
      .lesson-badges { display: flex; flex-wrap: wrap; gap: 0.55rem; margin: 0.4rem 0 0.8rem; }
      .lesson-badge {
        border: 2px solid #0f172a;
        border-radius: 999px;
        color: #0f172a !important;
        font-size: 0.88rem;
        font-weight: 900;
        padding: 0.3rem 0.8rem;
      }
      .subject-badge { background: #fef3c7; }
      .grade-badge { background: #dbeafe; }
      .illustration-card {
        border: 2px solid #93c5fd;
        border-radius: 16px;
        margin: 0;
        padding: 0.25rem;
      }
      .practice-art { background: linear-gradient(135deg, #fff7ed, #eff6ff); }
      .illustration-frame {
        background: linear-gradient(125deg, #ffffff, #f8fafc);
        border: 2px solid #bfdbfe;
        border-radius: 18px;
        margin: 0.75rem 0;
        padding: 0.45rem;
      }
      .stApp input:not([type="checkbox"]):not([type="radio"]),
      .stApp textarea,
      .stApp [role="combobox"],
      .stApp [data-baseweb="select"] {
        background-color: #ffffff !important;
        border-color: #cbd5e1 !important;
        color: #0f172a !important;
        color-scheme: light !important;
        -webkit-text-fill-color: #0f172a !important;
      }
      .stApp input::placeholder, .stApp textarea::placeholder {
        color: #475569 !important;
        opacity: 1 !important;
        -webkit-text-fill-color: #475569 !important;
      }
      .stApp input[type="checkbox"], .stApp input[type="radio"] {
        accent-color: #4f46e5;
        color-scheme: light !important;
      }
      [data-testid="stFileUploaderDropzone"] {
        background-color: #E0F2FE !important;
        border: 2px dashed #0284C7 !important;
        border-radius: 12px !important;
        color: #0F172A !important;
        min-height: 0 !important;
        padding: 0.35rem 0.6rem !important;
      }
      [data-testid="stFileUploaderDropzone"] * {
        color: #0F172A !important;
        -webkit-text-fill-color: #0F172A !important;
      }
      [data-testid="stFileUploader"] button {
        background: linear-gradient(100deg, #4f46e5, #9333ea) !important;
        border: 0 !important;
        border-radius: 999px !important;
        color: #ffffff !important;
        font-weight: 800 !important;
        -webkit-text-fill-color: #ffffff !important;
      }
      [data-testid="stFileUploader"] button * {
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
      }
      [data-testid="stFileUploader"] button:hover {
        background: linear-gradient(100deg, #4338ca, #7e22ce) !important;
      }
      [data-testid="stDownloadButton"] button {
        background: #6c5ce7 !important;
        border: 0 !important;
        border-radius: 999px !important;
        color: #ffffff !important;
        font-weight: 800 !important;
        -webkit-text-fill-color: #ffffff !important;
      }
      [data-testid="stDownloadButton"] button * {
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
      }
      [data-testid="stDownloadButton"] button:hover {
        background: #5848d6 !important;
      }
      [data-testid="stAlert"],
      [data-testid="stAlertContainer"] {
        background: #FEF2F2 !important;
        border: 2px solid #FDA4AF !important;
        border-radius: 14px !important;
        color: #0F172A !important;
        font-weight: 700 !important;
      }
      [data-testid="stAlert"] *,
      [data-testid="stAlertContainer"] * {
        color: #0F172A !important;
        font-weight: 700 !important;
        -webkit-text-fill-color: #0F172A !important;
      }
      [data-testid="stAlert"] svg,
      [data-testid="stAlertContainer"] svg {
        color: #0F172A !important;
        fill: #0F172A !important;
      }
      .privacy-tip-card {
        background: #E0F2FE !important;
        border: 1px solid #0284C7;
        border-radius: 12px;
        color: #0F172A !important;
        font-size: 0.9rem;
        font-weight: 600;
        line-height: 1.35;
        margin: 0 0 0.4rem;
        padding: 0.4rem 0.65rem;
      }
      .privacy-tip-card, .privacy-tip-card * {
        color: #0F172A !important;
        -webkit-text-fill-color: #0F172A !important;
      }
      .sidebar-snapshot,
      .sidebar-privacy-card,
      .sidebar-about-card {
        border: 2px solid #0284c7;
        border-radius: 14px;
        color: #0f172a !important;
        margin: 0.4rem 0 0.75rem;
        padding: 0.65rem;
      }
      .sidebar-snapshot {
        background: linear-gradient(130deg, #fff4bf, #e0f2fe);
      }
      .sidebar-snapshot-title {
        font-size: 1rem;
        font-weight: 900;
        margin: 0 0 0.5rem;
      }
      .sidebar-snapshot-grid {
        display: grid;
        gap: 0.4rem;
        grid-template-columns: 1fr 1fr;
      }
      .sidebar-snapshot-stat,
      .sidebar-snapshot-subjects {
        background: #ffffff;
        border: 1px solid #bfdbfe;
        border-radius: 10px;
        padding: 0.45rem;
      }
      .sidebar-snapshot-stat span {
        display: block;
        font-size: 0.75rem;
        font-weight: 700;
        line-height: 1.2;
      }
      .sidebar-snapshot-stat strong {
        display: block;
        font-size: 1.35rem;
        line-height: 1.1;
      }
      .sidebar-snapshot-subjects {
        grid-column: 1 / -1;
        font-size: 0.82rem;
        line-height: 1.3;
      }
      .sidebar-snapshot,
      .sidebar-snapshot *,
      .sidebar-privacy-card,
      .sidebar-privacy-card *,
      .sidebar-about-card,
      .sidebar-about-card * {
        color: #0f172a !important;
        -webkit-text-fill-color: #0f172a !important;
      }
      .sidebar-privacy-card {
        background: #e0f2fe;
        font-size: 0.82rem;
        line-height: 1.35;
      }
      .sidebar-privacy-card p {
        margin: 0.25rem 0 0;
      }
      .sidebar-about-card {
        background: #ffffff;
        border-color: #c4b5fd;
        font-size: 0.82rem;
        line-height: 1.35;
        margin-bottom: 0;
      }
      .score-summary {
        background: linear-gradient(110deg, #fff4bf, #ffebf2, #e6f7ff);
        border: 2px solid #f1c84b;
        border-radius: 18px;
        color: #0f172a !important;
        font-size: 1.15rem;
        font-weight: 800;
        margin: 0.4rem 0 0.7rem;
        padding: 0.8rem 1rem;
      }
      .champion-banner {
        background: linear-gradient(100deg, #fff0a8, #c8f7dc, #bff4ef);
        border: 3px dashed #e2a900;
        border-radius: 18px;
        color: #0f172a !important;
        font-size: 1.45rem;
        font-weight: 900;
        margin: 0.6rem 0;
        padding: 0.8rem;
        text-align: center;
      }
      [data-testid="stVerticalBlockBorderWrapper"] {
        background: linear-gradient(145deg, #ffffff, #fff7ed) !important;
        border: 2px solid #c4b5fd;
        border-radius: 22px;
        box-shadow: 0 8px 22px rgba(67, 55, 126, 0.08);
        padding: 0.35rem 0.55rem;
      }
      .stButton > button, [data-testid="stFormSubmitButton"] > button {
        background: linear-gradient(100deg, #ff7b78, #ffae46);
        border: 0;
        border-radius: 999px;
        color: white !important;
        font-weight: 800;
        padding: 0.6rem 1.25rem;
        transition: transform 120ms ease, box-shadow 120ms ease;
      }
      .stButton > button:hover, [data-testid="stFormSubmitButton"] > button:hover {
        box-shadow: 0 5px 14px rgba(230, 105, 99, 0.3);
        color: white !important;
        transform: translateY(-2px);
      }
      .celebration {
        animation: happy-bounce 1.1s ease-in-out infinite;
        background: linear-gradient(100deg, #fff0a8, #ffc5e2, #bff4ef);
        border: 3px dashed #ff8e52;
        border-radius: 24px;
        color: #0f172a !important;
        font-size: clamp(1.7rem, 5vw, 2.7rem);
        font-weight: 900;
        margin: 1rem 0;
        padding: 1.1rem;
        text-align: center;
        text-shadow: 1px 2px 0 white;
      }
      .retry-card {
        background: linear-gradient(120deg, #fff1f2, #fff7ed, #eff6ff);
        border: 2px solid #fb923c;
        border-radius: 18px;
        box-shadow: 0 5px 16px rgba(30, 41, 59, 0.1);
        color: #0f172a !important;
        margin-top: 0.9rem;
        padding: 1rem 1.15rem;
      }
      .retry-card strong, .retry-card p {
        color: #0f172a !important;
      }
      .retry-card strong { font-size: 1.12rem; }
      .retry-card p { margin: 0.45rem 0 0; }
      .retry-card .hint-copy { white-space: pre-line; }
      .retry-card .eliminated-choice {
        background: #ffffff;
        border: 1px solid #fb923c;
        border-radius: 10px;
        padding: 0.55rem 0.7rem;
      }
      .alternate-explanation {
        background: #e0f2fe;
        border: 2px solid #0284c7;
        border-radius: 16px;
        color: #0f172a !important;
        margin-top: 0.75rem;
        padding: 0.85rem 1rem;
        white-space: pre-line;
      }
      .st-key-kid_explanation [data-testid="stMarkdownContainer"] {
        font-size: clamp(1.25rem, 2.2vw, 1.6rem) !important;
        line-height: 1.8 !important;
      }
      .math-equation {
        color: #0f172a !important;
        font-family: "Cambria Math", "STIX Two Math", serif;
        font-size: clamp(2rem, 4vw, 2.8rem);
        font-weight: 900;
        letter-spacing: 0.04em;
        line-height: 1.35;
        margin: 0.55rem 0 1rem;
      }
      .visual-diagram, .home-activity {
        background: linear-gradient(135deg, #ffffff, #f3f7ff, #fff7ed) !important;
        border: 2px solid #8b5cf6;
        border-radius: 20px;
        color: #0f172a !important;
        margin: 0.75rem 0 1.25rem;
        padding: 1rem;
      }
      .visual-title {
        color: #0f172a !important;
        display: block;
        font-size: 1.12rem;
        margin-bottom: 0.75rem;
      }
      .visual-items {
        align-items: center;
        display: flex;
        flex-wrap: wrap;
        gap: 0.65rem;
      }
      .visual-item {
        background: #f1f5f9;
        border: 2px solid #cbd5e1;
        border-radius: 14px;
        color: #0f172a !important;
        display: flex;
        flex: 1 1 120px;
        flex-direction: column;
        gap: 0.25rem;
        min-height: 3.8rem;
        padding: 0.65rem 0.8rem;
      }
      .visual-item strong, .visual-label { color: #0f172a !important; }
      .visual-label { font-size: 0.8rem; font-weight: 800; }
      .visual-item.number { background: #e0f2fe; border-color: #38bdf8; }
      .visual-item.unknown { background: #fef3c7; border-color: #f59e0b; }
      .visual-item.clue { background: #fef3c7; border-color: #f59e0b; }
      .visual-item.detail { background: #e0f2fe; border-color: #38bdf8; }
      .visual-item.noun { background: #dbeafe; border-color: #3b82f6; }
      .visual-item.verb { background: #dcfce7; border-color: #22c55e; }
      .visual-item.adjective { background: #fce7f3; border-color: #ec4899; }
      .visual-item.cause { background: #ffedd5; border-color: #f97316; }
      .visual-item.effect { background: #dcfce7; border-color: #22c55e; }
      .visual-item.test { background: #e0f2fe; border-color: #38bdf8; }
      .visual-item.event { background: #ede9fe; border-color: #8b5cf6; }
      .visual-item.letter, .visual-item.vowel { background: #fef3c7; border-color: #f59e0b; }
      .visual-item.consonant { background: #dbeafe; border-color: #3b82f6; }
      .visual-item.blend { background: #ede9fe; border-color: #8b5cf6; }
      .visual-item.syllable { background: #dcfce7; border-color: #22c55e; }
      .visual-item.word { background: #fef3c7; border-color: #f59e0b; }
      .visual-item.meaning { background: #dbeafe; border-color: #3b82f6; }
      .visual-item.example { background: #dcfce7; border-color: #22c55e; }
      .visual-arrow { color: #6d28d9 !important; font-size: 1.6rem; font-weight: 900; }
      .visual-items.sentence_parts .visual-item { flex: 0 1 auto; }
      .visual-items.word-tiles { align-items: stretch; gap: 0.6rem; }
      .visual-items.word-tiles .visual-item {
        flex: 0 0 4.5rem;
        min-width: 4.5rem;
        min-height: 5rem;
        text-align: center;
      }
      .visual-items.word-tiles .visual-item strong {
        font-family: "Trebuchet MS", Arial, sans-serif;
        font-size: 1.7rem;
      }
      .visual-items.word-chain .visual-item { flex: 1 1 9rem; }
      .home-activity {
        background: #f0fdf4 !important;
        border-color: #22c55e;
      }
      .home-activity strong { color: #14532d !important; }
      .st-key-kid_explanation blockquote {
        background: #fef3c7 !important;
        border-left: 5px solid #f59e0b;
        border-radius: 12px;
        margin: 1rem 0;
        padding: 0.7rem 1rem;
      }
      .st-key-kid_explanation blockquote p {
        color: #0f172a !important;
        margin: 0;
      }
      .celebration-icons { font-size: 1.15em; letter-spacing: 0.12em; }
      .celebration-burst {
        inset: 0;
        overflow: hidden;
        pointer-events: none;
        position: fixed;
        z-index: 99999;
      }
      .burst-emoji {
        animation: emoji-burst 1.9s cubic-bezier(0.16, 0.7, 0.25, 1) both;
        animation-delay: var(--delay);
        font-size: clamp(2rem, 4vw, 3.8rem);
        left: 50%;
        position: absolute;
        top: 50%;
      }
      .burst-confetti {
        animation: confetti-fall 2s ease-out both;
        animation-delay: var(--delay);
        background: var(--color);
        border-radius: 3px;
        height: 15px;
        left: var(--left);
        position: absolute;
        top: -3vh;
        width: 9px;
      }
      @media (max-width: 700px) {
        .workbook-hero { grid-template-columns: 1fr; }
        .hero-art { max-width: 280px; }
        .workbook-section-banner { padding: 0.65rem 0.8rem; }
        .section-banner-copy strong { font-size: 1.08rem; }
      }
    </style>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("### 👋 Parent Corner")
    with st.expander("Settings", expanded=False):
        demo_mode = st.checkbox(
            "Demo Mode",
            key="demo_mode",
            help="Try a sample explanation, practice quiz, and worksheet without an API key.",
        )
        api_key = st.text_input(
            "Google Gemini API Key",
            key="api_key",
            type="password",
            help="Uses GEMINI_API_KEY from Streamlit secrets when available.",
        )

    st.markdown("#### Child profiles")
    if st.sidebar.button(
        "＋ Save current profile",
        key="save_child_profile",
        use_container_width=True,
    ):
        profile_name = st.session_state.child_name.strip()
        if not profile_name:
            st.sidebar.warning("Add a first name before saving this profile.")
        else:
            profile_key = profile_name.casefold()
            st.session_state.child_profiles[profile_key] = {
                "name": profile_name,
                "grade": st.session_state.child_grade,
                "interest": st.session_state.child_interest.strip(),
            }
            st.session_state.active_profile = profile_key
            st.sidebar.success(f"Saved {profile_name}'s profile.")

    if st.session_state.child_profiles:
        for profile_index, profile_key in enumerate(
            sorted(st.session_state.child_profiles)
        ):
            profile = st.session_state.child_profiles[profile_key]
            if st.sidebar.button(
                f"Use {profile['name']}",
                key=f"use_child_profile_{profile_index}",
                use_container_width=True,
            ):
                st.session_state.child_name = profile["name"]
                st.session_state.child_grade = profile["grade"]
                st.session_state.child_interest = profile["interest"]
                st.session_state.active_profile = profile_key
                st.session_state.lesson = None
                st.session_state.quiz_feedback = {}
                st.session_state.attempts = {}
                st.session_state.alternate_explanations = {}
                st.session_state.worksheet_html = None
                for question_number in range(1, 4):
                    st.session_state.pop(f"quiz_choice_{question_number}", None)
                st.rerun()
    else:
        st.caption("Save a child profile for quick switching.")

st.markdown(
    '<h1 class="app-title">StudyPal</h1>',
    unsafe_allow_html=True,
)
st.markdown(
    '<p class="app-tagline">Your Kid-Friendly Homework &amp; Study Helper</p>',
    unsafe_allow_html=True,
)
hero_art = make_svg_illustration(
    demo_illustration_svg("StudyPal", "space", "StudyPal"),
    "Colorful StudyPal stars and shapes",
    "hero-art",
)
st.markdown(
    '<div class="workbook-hero"><div class="workbook-hero-copy">'
    '<span class="hero-kicker">A little help, a lot of learning.</span>'
    "<strong>Turn homework into an adventure!</strong></div>"
    f"{hero_art}</div>",
    unsafe_allow_html=True,
)
if st.session_state.child_name.strip():
    st.write(f"Hi, {st.session_state.child_name.strip()}! Let's learn together.")
else:
    st.write("Upload or type a homework problem to get started.")

score_slot = st.empty()
progress_slot = st.empty()
champion_slot = st.empty()


def render_scoreboard():
    correct_answers = sum(
        feedback == "correct"
        for feedback in st.session_state.quiz_feedback.values()
    )
    score_slot.markdown(
        f'<div class="score-summary">⭐ Stars Earned Today: '
        f'{st.session_state.stars_earned_today}</div>',
        unsafe_allow_html=True,
    )
    progress_slot.progress(
        min(correct_answers / 3, 1.0),
        text=f"This lesson: {correct_answers}/3 answers correct",
    )
    if correct_answers == 3:
        champion_slot.markdown(
            '<div class="champion-banner">🏆 Homework Champion! 🌟</div>',
            unsafe_allow_html=True,
        )
    else:
        champion_slot.empty()


render_scoreboard()

profile_columns = st.columns([1, 1, 1.35])
with profile_columns[0]:
    child_name = st.text_input(
        "Child's First Name",
        key="child_name",
        placeholder="For example: Maya",
    )
with profile_columns[1]:
    grade = st.selectbox(
        "Grade Level",
        [
            "Kindergarten",
            "1st Grade",
            "2nd Grade",
            "3rd Grade",
            "4th Grade",
            "5th Grade",
        ],
        key="child_grade",
    )
with profile_columns[2]:
    interest = st.text_input(
        "Favorite Interest",
        key="child_interest",
        placeholder="Space, dinosaurs, video games...",
    )

with st.form("explanation_form"):
    st.markdown(
        '<div class="privacy-tip-card"><strong>Privacy tip:</strong> Crop out '
        "names and school details before uploading. Email addresses, phone "
        "numbers, and street addresses are removed from typed homework before "
        "it is sent.</div>",
        unsafe_allow_html=True,
    )
    auto_crop_photo_header = st.checkbox(
        "Auto-crop top 15% header of uploaded photos",
        value=True,
        key="auto_crop_photo_header",
        help="Trims the top 15% of each uploaded photo before sending it to Gemini.",
    )
    uploaded_image = st.file_uploader(
        "Upload a photo of the homework problem (optional)",
        type=["jpg", "jpeg", "png", "webp"],
    )
    selected_subject = st.selectbox(
        "Subject",
        SUBJECTS,
        key="lesson_subject",
    )
    problem = st.text_area(
        "Or type the homework problem",
        placeholder="For example: What is 8 + 5?",
    )
    if demo_mode and selected_subject == "Auto-Detect":
        st.caption("Demo Mode uses a Math sample for Auto-Detect. Select a subject to preview another.")
    submitted = st.form_submit_button("Explain It")

if submitted:
    if not demo_mode and not problem.strip() and uploaded_image is None:
        st.error("Please type a problem or upload a photo to get started.")
    elif (
        not demo_mode
        and problem.strip()
        and not sanitize_personal_information(problem.strip())
        and uploaded_image is None
    ):
        st.error(
            "The typed text contained only private contact details, which were removed. "
            "Please enter the homework without those details or upload a photo."
        )
    elif not demo_mode and not api_key.strip():
        st.error("Add your Gemini API key, or turn on Demo Mode to try the sample.")
    else:
        st.session_state.lesson = None
        st.session_state.quiz_feedback = {}
        st.session_state.attempts = {}
        st.session_state.alternate_explanations = {}
        st.session_state.worksheet_html = None
        for question_number in range(1, 4):
            st.session_state.pop(f"quiz_choice_{question_number}", None)

        child_interest = interest.strip()
        if demo_mode:
            lesson = demo_lesson_for_subject(
                selected_subject,
                grade,
                child_interest,
            )
            st.session_state.lesson = lesson
            record_homework_history(
                lesson,
                selected_subject,
                grade,
                child_interest,
                child_name,
            )
        else:
            safe_problem = sanitize_personal_information(problem.strip())
            child_interest = sanitize_personal_information(child_interest)
            homework_details = safe_problem or (
                "Please read and solve the problem shown in the attached photo."
            )
            prompt = build_lesson_prompt(
                grade,
                child_interest,
                homework_details,
                selected_subject,
            )
            try:
                contents = build_gemini_contents(
                    prompt,
                    uploaded_image,
                    auto_crop_photo_header,
                )
            except ValueError as exc:
                st.error(f"Gemini couldn't prepare the homework content: {exc}")
            else:
                try:
                    client = genai.Client(api_key=api_key.strip())
                    lesson, model_used = generate_parsed_lesson(
                        client,
                        contents,
                        grade,
                        selected_subject,
                        homework_details,
                    )
                except errors.APIError as exc:
                    st.error(f"Gemini couldn't create the lesson: {exc}")
                except ValueError as exc:
                    st.error(
                        f"Gemini couldn't prepare a usable lesson after one retry. Please try again. ({exc})"
                    )
                else:
                    if model_used in FALLBACK_MODEL_NAMES:
                        st.info(
                            f"The main Gemini model was busy or unavailable, so this explanation was created with {model_used}."
                        )
                    st.session_state.lesson = lesson
                    record_homework_history(
                        lesson,
                        selected_subject,
                        grade,
                        child_interest,
                        child_name,
                    )

if st.session_state.lesson:
    lesson = st.session_state.lesson
    st.markdown(
        make_workbook_section_banner(
            "Let's understand this together",
            "Your illustrated lesson",
            SUBJECT_BADGE_ICONS.get(lesson["subject"], "🌟"),
            "lesson",
        ),
        unsafe_allow_html=True,
    )
    st.markdown(
        make_subject_grade_badges(lesson["subject"], grade),
        unsafe_allow_html=True,
    )
    with st.container(border=True, key="kid_explanation"):
        st.markdown(lesson["explanation"])
        st.markdown(
            make_visual_diagram(lesson["visual_diagram"]),
            unsafe_allow_html=True,
        )
    if lesson["home_activity"]:
        st.markdown(
            '<div class="home-activity"><strong>Try a safe home observation:</strong><br>'
            f'{html.escape(lesson["home_activity"])}</div>',
            unsafe_allow_html=True,
        )
    st.iframe(
        read_aloud_component(lesson["explanation"], interest),
        height=64,
        alt="Read the explanation aloud",
    )
    with st.expander(
        "![👨‍👩‍👧](https://fonts.gstatic.com/s/e/notoemoji/17.0/1f468_200d_1f469_200d_1f467/32.png) Parent Assist Tip",
        expanded=False,
    ):
        st.markdown(
            "1. Ask, “What do you notice first?” Then give your child time to think.\n"
            "2. If they get stuck, ask, “What could you try next?” instead of giving the answer."
        )

    st.markdown(
        make_workbook_section_banner(
            "Quick Practice",
            "Look, think, and try",
            "🎨",
            "practice",
        ),
        unsafe_allow_html=True,
    )
    st.write("Pick an answer for each question, then submit it to see how you did.")
    for index, question in enumerate(lesson["questions"], start=1):
        with st.container(border=True):
            st.markdown(
                make_workbook_section_banner(
                    f"Question {index}",
                    f"Practice step {index} of 3",
                    "🌟",
                    "practice",
                ),
                unsafe_allow_html=True,
            )
            st.markdown(
                make_svg_illustration(
                    (
                        make_grouped_dot_math_svg(question["question"])
                        if lesson["subject"] == "Math"
                        else None
                    )
                    or question["illustration_svg"],
                    f"Colorful visual for question {index}",
                ),
                unsafe_allow_html=True,
            )
            if question["format"] == "equation":
                st.markdown(
                    f'<div class="math-equation">{html.escape(question["question"])}</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.write(question["question"])
            with st.form(f"practice_form_{index}"):
                selected_option = st.radio(
                    "Choose one answer:",
                    question["options"],
                    index=None,
                    key=f"quiz_choice_{index}",
                )
                checked = st.form_submit_button("Check My Answer")

            if checked:
                if selected_option is None:
                    st.warning("Choose an answer first, then check it.")
                elif selected_option == question["options"][question["correct_index"]]:
                    if st.session_state.quiz_feedback.get(index) != "correct":
                        st.session_state.quiz_feedback[index] = "correct"
                        st.session_state.stars_earned_today += 1
                        st.balloons()
                        st.markdown(
                            make_celebration_burst(lesson["celebration_emojis"]),
                            unsafe_allow_html=True,
                        )
                else:
                    if st.session_state.quiz_feedback.get(index) != "correct":
                        st.session_state.quiz_feedback[index] = "try_again"
                        attempts = dict(st.session_state.attempts)
                        attempts[index] = attempts.get(index, 0) + 1
                        st.session_state.attempts = attempts

            feedback = st.session_state.quiz_feedback.get(index)
            if feedback == "correct":
                celebration_icons = " ".join(
                    html.escape(emoji) for emoji in lesson["celebration_emojis"]
                )
                st.markdown(
                    f'<div class="celebration"><span class="celebration-icons">'
                    f'{celebration_icons}</span><br>Job Well Done!</div>',
                    unsafe_allow_html=True,
                )
            elif feedback == "try_again":
                attempt_number = min(st.session_state.attempts.get(index, 1), 3)
                hint = question["hints"][attempt_number - 1]
                eliminated_option = (
                    question["options"][hint["eliminate_option_index"]]
                    if attempt_number == 1
                    else None
                )
                st.markdown(
                    make_retry_feedback(
                        hint["text"],
                        attempt_number,
                        eliminated_option,
                    ),
                    unsafe_allow_html=True,
                )
                st.iframe(
                    read_aloud_component(
                        hint["text"],
                        interest.strip(),
                        "Read Hint to Me",
                    ),
                    height=64,
                    alt="Read the current practice hint aloud",
                )
                if st.button(
                    "💡 Explain This Question Another Way",
                    key=f"explain_question_another_way_{index}",
                ):
                    alternate_explanations = dict(
                        st.session_state.alternate_explanations
                    )
                    alternate_explanations[index] = True
                    st.session_state.alternate_explanations = alternate_explanations
                if st.session_state.alternate_explanations.get(index):
                    st.markdown(
                        '<div class="alternate-explanation"><strong>Another way to think about it</strong><br>'
                        f'{html.escape(question["another_way"])}</div>',
                        unsafe_allow_html=True,
                    )

    st.markdown(
        make_workbook_section_banner(
            "Take-home workbook",
            "Colorful practice pages",
            "🖍️",
            "worksheet",
        ),
        unsafe_allow_html=True,
    )
    print_version = st.selectbox(
        "Print Version",
        PRINT_VERSION_OPTIONS,
        key="worksheet_print_version",
    )
    safe_worksheet_interest = sanitize_personal_information(interest.strip())
    st.session_state.worksheet_html = make_worksheet(
        lesson["worksheet_problems"],
        grade,
        safe_worksheet_interest,
        child_name,
        lesson["subject"],
        lesson.get("homework_analysis"),
        lesson["parent_cheat_sheet"],
        print_version,
        main_illustration_svg=lesson["visual_diagram"]["illustration_svg"],
    )

    with st.expander("Preview Printable Worksheet", expanded=False):
        st.components.v1.html(
            st.session_state.worksheet_html,
            height=720,
            scrolling=True,
        )

    st.download_button(
        "📄 Download Printable Worksheet",
        data=st.session_state.worksheet_html,
        file_name="studypal_worksheet.html",
        mime="text/html",
    )

render_scoreboard()

with st.sidebar:
    with st.expander("How StudyPal Works (3 Easy Steps)", expanded=False):
        st.markdown(
            "1. **Bring the homework:** choose a grade and subject, then type the "
            "problem or upload a photo.\n"
            "2. **Learn together:** StudyPal explains it in kid-friendly steps "
            "with a colorful visual.\n"
            "3. **Practice and celebrate:** try the questions, use hints, earn "
            "stars, and print a worksheet."
        )
        st.caption("Demo Mode lets you explore the app before adding an API key.")

    practiced_subjects = st.session_state.subjects_practiced
    subjects_label = (
        " · ".join(html.escape(subject) for subject in practiced_subjects)
        if practiced_subjects
        else "No subjects yet"
    )
    st.markdown(
        '<div class="sidebar-snapshot">'
        '<div class="sidebar-snapshot-title">Today\'s Study Snapshot</div>'
        '<div class="sidebar-snapshot-grid">'
        '<div class="sidebar-snapshot-stat"><span>Problems Completed</span>'
        f'<strong>{st.session_state.problems_completed}</strong></div>'
        '<div class="sidebar-snapshot-stat"><span>Stars Earned</span>'
        f'<strong>{st.session_state.stars_earned_today}</strong></div>'
        '<div class="sidebar-snapshot-subjects"><strong>Subjects Practiced</strong><br>'
        f'{subjects_label}</div></div></div>',
        unsafe_allow_html=True,
    )
    st.caption("Problems Completed counts homework problems explained today.")

    st.markdown("#### Recent Homework History")
    if st.session_state.homework_history:
        for history_entry in st.session_state.homework_history:
            skill_label = history_entry["core_skill"]
            if len(skill_label) > 48:
                skill_label = f"{skill_label[:45].rstrip()}..."
            button_label = (
                f"↻ {html.escape(history_entry['subject'])}: "
                f"{html.escape(skill_label)}"
            )
            if st.button(
                button_label,
                key=f"load_homework_{history_entry['id']}",
                use_container_width=True,
            ):
                st.session_state.pending_homework_history_id = history_entry["id"]
                st.rerun()
            st.caption(
                f"{history_entry['grade']} · {history_entry['created_at']}"
            )
    else:
        st.caption("Your recent lessons will appear here.")

    st.markdown(
        '<div class="sidebar-privacy-card"><strong>🔒 Kid-Safe Privacy</strong>'
        '<p>Crop names and school details from photos. Typed contact details are '
        'filtered before AI requests. Recent lesson history stays in this session.</p></div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="sidebar-about-card"><strong>About StudyPal</strong><br>'
        'Friendly homework help for elementary learners and the grown-ups who '
        'support them.</div>',
        unsafe_allow_html=True,
    )
