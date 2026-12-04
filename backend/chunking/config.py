"""Configuration constants for the semantic chunking engine."""

# Word Count Constraints for sliding window
# Sized so chunk + context header fits bge-large's 512-token window (v2.0.0)
MIN_CHUNK_WORDS: int = 150
TARGET_CHUNK_WORDS: int = 300
MAX_CHUNK_WORDS: int = 325

# Chunks below this are merged into a neighbour in the same chapter
TINY_CHUNK_WORDS: int = 100

# Scoring Thresholds for split decisions
HIGH_PRIORITY_SCORE: int = 7
MEDIUM_PRIORITY_SCORE: int = 5

# Heuristic Scores assigned to boundary events
SCORE_SCENE_BREAK: int = 10
SCORE_TIME_SKIP: int = 7
SCORE_LOCATION_CHANGE: int = 6
SCORE_DIALOGUE_TRANSITION: int = 5
SCORE_MONOLOGUE_TRANSITION: int = 4

# Token Estimation Parameters
TOKEN_ESTIMATION_RATIO: float = 1.33

# Confidence Scores for Boundary Reasons
CONFIDENCE_SCENE_BREAK: float = 1.0
CONFIDENCE_TIME_SKIP: float = 0.85
CONFIDENCE_LOCATION_CHANGE: float = 0.80
CONFIDENCE_DIALOGUE_TRANSITION: float = 0.60
CONFIDENCE_MONOLOGUE_TRANSITION: float = 0.50
CONFIDENCE_MAX_CHUNK_LIMIT: float = 0.30
CONFIDENCE_CHAPTER_END: float = 1.0

# Rule set version used for segment boundaries
RULE_SET_VERSION: str = "v2.0.1"
