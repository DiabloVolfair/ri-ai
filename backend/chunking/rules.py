"""Pattern definitions and compiled regular expressions for boundary detection."""

import re

# Explicit Scene breaks (e.g. ellipses, asterisks)
SCENE_BREAK_PATTERNS: re.Pattern = re.compile(
    r"^\s*(?:\.\.\.|…|\*\s*\*\s*\*|\*\*\*)\s*$"
)

# Temporal indicator prefix checks indicating time skips
TIME_PATTERNS: re.Pattern = re.compile(
    r"^(?:A few days later|The next day|A month later|Ten days passed|"
    r"Several hours later|After a long time|Many years later|Soon after|"
    r"At night|The following day|On the morning of)\b",
    re.IGNORECASE
)

# Spatial/location indicator prefix checks indicating location changes
LOCATION_PATTERNS: re.Pattern = re.compile(
    r"^(?:Inside the|At the|On the|Back in the|Deep within|"
    r"Returning to|Entering the|Walking out of|In the middle of)\b",
    re.IGNORECASE
)

# Thought/monologue prefix and suffix markers for monologue detection
MONOLOGUE_PATTERNS: re.Pattern = re.compile(
    r"^(?:He thought|Fang Yuan thought|Thinking of this|Sighing in his heart|"
    r"In his memory|Indeed)\b|.*,\s*he thought\.$",
    re.IGNORECASE
)

# Dialogue indicators checking for quotation marks
DIALOGUE_PATTERNS: re.Pattern = re.compile(r'["“].*?["”]')

# Battle-related keywords for classification heuristics
BATTLE_KEYWORDS: list[str] = [
    "battle", "fight", "clashed", "punched", "attacked", "energy", "gu insect", "activated",
    "kill", "explosion", "blood", "engulfed", "strike", "punch", "kicked", "dodge", "defend",
    "aura", "opponent", "enemy", "combated", "combating", "retaliated"
]
