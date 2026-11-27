"""Language model beam search and log-probability dictionary decoder.
Repairs acoustically confused neighboring keystrokes using CNN probability
distributions and exact-length vocabulary priors.
"""

from typing import Iterable, List, Optional, Sequence
import math
import numpy as np

DEFAULT_VOCAB = (
    # Demo & mini-test vocabulary (aligned with docs/DATASET.md & hackathon demos)
    "a", "i", "ad", "an", "as", "at", "be", "by", "do", "go", "he", "hi", "if",
    "in", "is", "it", "me", "my", "no", "of", "on", "or", "so", "to", "up", "us",
    "we", "add", "all", "and", "any", "are", "ask", "bad", "bag", "bar", "bat",
    "bed", "big", "bit", "box", "boy", "but", "can", "car", "cat", "cut", "dad",
    "day", "did", "dog", "ear", "eat", "end", "far", "fat", "few", "fit", "fix",
    "fly", "for", "fun", "gas", "get", "god", "got", "had", "has", "hat", "her",
    "him", "his", "hit", "hot", "how", "ice", "ill", "its", "jar", "job", "joy",
    "key", "kid", "lab", "lad", "lag", "lap", "law", "lay", "leg", "let", "lid",
    "lip", "log", "lot", "low", "mad", "man", "map", "may", "men", "met", "mix",
    "mob", "mom", "mud", "net", "new", "not", "now", "odd", "off", "old", "one",
    "our", "out", "own", "pad", "pal", "pan", "pay", "pen", "pet", "pin", "pot",
    "pro", "put", "rag", "ran", "rat", "raw", "red", "rid", "rob", "rod", "row",
    "rub", "rug", "run", "sad", "sat", "saw", "say", "sea", "see", "set", "she",
    "shy", "sin", "sir", "sit", "six", "ski", "sky", "son", "sow", "spy", "sun",
    "tab", "tag", "tan", "tap", "tar", "tax", "tea", "ten", "the", "tie", "tin",
    "tip", "toe", "ton", "too", "top", "toy", "try", "two", "use", "van", "war",
    "was", "way", "web", "wet", "who", "why", "win", "wit", "won", "yes", "yet",
    "you", "zip",
    # 4-letter words
    "able", "acid", "also", "area", "army", "asks", "away", "baby", "back", "ball",
    "band", "bank", "base", "bath", "bear", "beat", "been", "beer", "bell", "belt",
    "best", "bill", "bird", "blow", "blue", "boat", "body", "bomb", "bond", "bone",
    "book", "boom", "born", "boss", "both", "bowl", "bulk", "burn", "bush", "busy",
    "call", "calm", "came", "camp", "card", "care", "case", "cash", "cast", "cell",
    "chat", "chip", "city", "club", "coal", "coat", "code", "cold", "come", "cook",
    "cool", "cope", "copy", "core", "cost", "crew", "crop", "dark", "data", "date",
    "dawn", "days", "dead", "deal", "dean", "dear", "debt", "deep", "deny", "desk",
    "dial", "diet", "disc", "disk", "does", "done", "door", "dose", "down", "drag",
    "draw", "drew", "drop", "drug", "dual", "duke", "dust", "duty", "each", "earn",
    "ease", "east", "easy", "edge", "else", "even", "ever", "evil", "exit", "face",
    "fact", "fail", "fair", "fall", "farm", "fast", "fate", "fear", "feed", "feel",
    "feet", "fell", "felt", "file", "fill", "film", "find", "fine", "fire", "firm",
    "fish", "five", "flag", "flat", "fled", "flew", "flow", "folk", "food", "foot",
    "ford", "form", "fort", "four", "free", "from", "fuel", "full", "fund", "gain",
    "game", "gate", "gave", "gear", "gene", "gift", "girl", "give", "glad", "goal",
    "goes", "gold", "golf", "gone", "good", "gray", "grew", "grey", "grow", "gulf",
    "hack", "hair", "half", "hall", "hand", "hang", "hard", "harm", "hate", "have",
    "head", "hear", "heat", "held", "hell", "help", "here", "hero", "high", "hill",
    "hire", "hold", "hole", "holy", "home", "hope", "host", "hour", "huge", "hung",
    "hunt", "hurt", "idea", "inch", "into", "iron", "item", "jack", "jade", "jail",
    "jazz", "jean", "john", "join", "joke", "jump", "june", "jury", "just", "keen",
    "keep", "kept", "keys", "kick", "kill", "kind", "king", "knee", "knew", "know",
    "lack", "lady", "laid", "lake", "land", "lane", "last", "late", "lead", "left",
    "less", "life", "lift", "like", "line", "link", "list", "live", "load", "loan",
    "lock", "logo", "long", "look", "lord", "lose", "loss", "lost", "loud", "love",
    "luck", "made", "mail", "main", "make", "male", "many", "mark", "mask", "mass",
    "mate", "meal", "mean", "meat", "meet", "menu", "mere", "mike", "mile", "milk",
    "mill", "mind", "mine", "miss", "mode", "mood", "moon", "more", "most", "move",
    "much", "must", "name", "navy", "near", "neck", "need", "news", "next", "nice",
    "nick", "nine", "none", "noon", "norm", "nose", "note", "okay", "once", "only",
    "onto", "open", "oral", "over", "pace", "pack", "page", "paid", "pain", "pair",
    "palm", "park", "part", "pass", "past", "path", "peak", "pick", "pink", "pipe",
    "plan", "play", "plot", "plug", "plus", "poll", "pool", "poor", "port", "post",
    "pull", "pure", "push", "quit", "race", "rail", "rain", "rank", "rare", "rate",
    "read", "real", "rear", "rely", "rent", "rest", "rice", "rich", "ride", "ring",
    "rise", "risk", "road", "rock", "role", "roll", "roof", "room", "root", "rose",
    "rule", "rush", "ruth", "safe", "said", "sake", "sale", "salt", "same", "sand",
    "save", "seat", "seed", "seek", "seem", "seen", "self", "sell", "send", "sent",
    "sept", "ship", "shop", "shot", "show", "shut", "sick", "side", "sign", "site",
    "size", "skin", "slip", "slow", "snow", "soft", "soil", "sold", "sole", "some",
    "song", "soon", "sort", "soul", "spot", "star", "stay", "step", "stop", "such",
    "suit", "sure", "take", "tale", "talk", "tall", "tank", "tape", "task", "team",
    "tech", "tell", "tend", "term", "test", "text", "than", "that", "them", "then",
    "they", "thin", "this", "thus", "till", "time", "tiny", "told", "toll", "tone",
    "took", "tool", "tops", "tour", "town", "tree", "trip", "true", "tune", "turn",
    "twin", "type", "unit", "upon", "used", "user", "vast", "very", "vice", "view",
    "vote", "wage", "wait", "wake", "walk", "wall", "want", "ward", "warm", "wash",
    "wave", "ways", "weak", "wear", "week", "well", "went", "were", "west", "what",
    "when", "whom", "wide", "wife", "wild", "will", "wind", "wine", "wing", "wire",
    "wise", "wish", "with", "wood", "word", "wore", "work", "yard", "yeah", "year",
    "your", "zero", "zone",
    # 5+ letter common & demo words
    "about", "above", "abuse", "actor", "acute", "admit", "adopt", "adult", "after",
    "again", "agent", "agree", "ahead", "alarm", "album", "alert", "alike", "alive",
    "allow", "alone", "along", "alter", "among", "anger", "angle", "angry", "apart",
    "apple", "apply", "arena", "argue", "arise", "array", "aside", "asset", "audio",
    "audit", "avoid", "award", "aware", "badly", "baker", "bases", "basic", "basis",
    "beach", "began", "begin", "begun", "being", "below", "bench", "billy", "birth",
    "black", "blame", "blind", "block", "blood", "board", "boost", "booth", "bound",
    "brain", "brand", "bread", "break", "breed", "brief", "bring", "broad", "broke",
    "brown", "build", "built", "buyer", "cable", "carry", "catch", "cause", "chain",
    "chair", "chart", "chase", "cheap", "check", "chest", "chief", "child", "china",
    "chose", "civil", "claim", "class", "clean", "clear", "click", "clock", "close",
    "coach", "coast", "could", "count", "court", "cover", "craft", "crash", "cream",
    "crime", "cross", "crowd", "crown", "curve", "cycle", "daily", "dance", "dated",
    "dealt", "death", "debut", "delay", "depth", "doing", "doubt", "dozen", "draft",
    "drama", "drawn", "dream", "dress", "drink", "drive", "drove", "dying", "eager",
    "early", "earth", "eight", "elite", "empty", "enemy", "enjoy", "enter", "entry",
    "equal", "error", "event", "every", "exact", "exist", "extra", "faith", "false",
    "fault", "fiber", "field", "fifth", "fifty", "fight", "final", "first", "fixed",
    "flags", "flash", "flask", "fleet", "floor", "fluid", "focus", "force", "forth",
    "forty", "forum", "found", "frame", "frank", "fraud", "fresh", "front", "fruit",
    "fully", "funny", "giant", "given", "glass", "globe", "going", "grace", "grade",
    "grand", "grant", "grass", "great", "green", "gross", "group", "grown", "guard",
    "guess", "guest", "guide", "happy", "harry", "heart", "heavy", "hello", "hence",
    "horse", "hotel", "house", "human", "ideal", "image", "index", "inner", "input",
    "issue", "japan", "jimmy", "joint", "jones", "judge", "known", "label", "large",
    "laser", "later", "laugh", "layer", "learn", "lease", "least", "leave", "legal",
    "level", "light", "limit", "links", "lives", "local", "logic", "loose", "lower",
    "lucky", "lunch", "lying", "magic", "major", "maker", "march", "match", "maybe",
    "mayor", "meant", "media", "metal", "might", "minor", "minus", "mixed", "model",
    "money", "month", "moral", "motor", "mount", "mouse", "mouth", "movie", "music",
    "needs", "never", "newly", "night", "noise", "north", "noted", "novel", "nurse",
    "occur", "ocean", "offer", "often", "order", "other", "ought", "paint", "panel",
    "paper", "party", "peace", "phase", "phone", "photo", "piece", "pilot", "pitch",
    "place", "plain", "plane", "plant", "plate", "point", "pound", "power", "press",
    "price", "pride", "prime", "print", "prior", "prize", "proof", "proud", "prove",
    "queen", "quick", "quiet", "quite", "radio", "raise", "range", "rapid", "ratio",
    "reach", "react", "ready", "refer", "right", "rival", "river", "robot", "rough",
    "round", "route", "royal", "rural", "salad", "scale", "scene", "scope", "score",
    "sense", "serve", "seven", "shall", "shape", "share", "sharp", "sheet", "shelf",
    "shell", "shift", "shirt", "shock", "shoot", "short", "shown", "sight", "since",
    "sixth", "sixty", "sized", "skill", "sleep", "slide", "small", "smart", "smile",
    "smith", "smoke", "solid", "solve", "sorry", "sound", "south", "space", "spare",
    "speak", "speed", "spend", "spent", "split", "spoke", "sport", "staff", "stage",
    "stake", "stand", "start", "state", "steam", "steel", "stick", "still", "stock",
    "stone", "stood", "store", "storm", "story", "strip", "stuck", "study", "stuff",
    "style", "sugar", "suite", "super", "sweet", "table", "taken", "taste", "taxes",
    "teach", "teeth", "terry", "thank", "theft", "their", "theme", "there", "these",
    "thick", "thing", "think", "third", "those", "three", "threw", "throw", "tight",
    "times", "tired", "title", "today", "topic", "total", "touch", "tough", "tower",
    "track", "trade", "train", "treat", "trend", "trial", "tried", "tries", "truck",
    "truly", "trust", "truth", "twice", "under", "undue", "union", "unity", "until",
    "upper", "upset", "urban", "usage", "usual", "valid", "value", "video", "virus",
    "visit", "vital", "voice", "waste", "watch", "water", "wheel", "where", "which",
    "while", "white", "whole", "whose", "woman", "world", "worry", "worse", "worst",
    "worth", "would", "wound", "write", "wrong", "wrote", "yield", "young", "youth",
    # Security & project domain words
    "admin", "attack", "defense", "secret", "shield", "signal", "laptop", "system",
    "python", "typing", "neural", "window", "search", "access", "cipher", "secure",
    "unlock", "verify", "server", "client", "stream", "cookie", "filter", "device",
    "channel", "decoded", "network", "privacy", "protect", "android", "speaker",
    "teacher", "student", "session", "project", "predict", "dataset", "whisper",
    "password", "keyboard", "acoustic", "security", "training", "spectrum", "portocale",
    "hackathon", "challenge", "recording", "frequency", "sidechannel",
)


class LanguageDecoder:
    """Scores candidate vocabulary words directly against CNN probability lattices."""

    def __init__(self, vocabulary: Optional[Iterable[str]] = None):
        self.vocab = set(w.lower() for w in (vocabulary or DEFAULT_VOCAB))
        self.by_length: dict[int, list[str]] = {}
        for word in sorted(self.vocab):
            self.by_length.setdefault(len(word), []).append(word)

    def decode_word(
        self,
        char_probs_list: List[np.ndarray],
        classes: Sequence[str],
        beam_width: int = 5,
        vocab_bonus: float = 2.5,
        known_keys: Optional[set] = None,
    ) -> str:
        """Decodes a single word slice using CNN log-probabilities + exact-length lexicon.

        Compares valid vocabulary words of length L against the raw greedy acoustic
        sequence so neighboring-key mistakes (e.g. 'glask' -> 'flask') are repaired
        when the true characters appear in the CNN's Top-K probabilities.
        """
        if not char_probs_list:
            return ""

        greedy_chars = [
            " " if classes[int(np.argmax(p))] == "space" else classes[int(np.argmax(p))]
            for p in char_probs_list
        ]
        greedy_word = "".join(greedy_chars).strip()

        L = len(char_probs_list)
        if L <= 1:
            return greedy_word

        if greedy_word in self.vocab:
            return greedy_word

        char_to_idx = {(" " if c == "space" else c): i for i, c in enumerate(classes)}
        eps = 1e-6

        greedy_score = sum(math.log(float(np.max(p)) + eps) for p in char_probs_list)

        allowed = None
        if known_keys:
            allowed = {(" " if k == "space" else k) for k in known_keys}

        candidates = self.by_length.get(L, [])
        if not candidates:
            return greedy_word

        # Score every valid word of exact length L using CNN log-probabilities
        scored = []
        for word in candidates:
            if allowed is not None and not all(ch in allowed for ch in word):
                continue
            if not all(ch in char_to_idx for ch in word):
                continue
            log_p = 0.0
            for pos, ch in enumerate(word):
                p = float(char_probs_list[pos][char_to_idx[ch]])
                log_p += math.log(p + eps)
            scored.append((log_p, word))

        if not scored:
            return greedy_word

        scored.sort(reverse=True)
        top_beams = scored[: max(1, beam_width)]
        best_score, best_word = top_beams[0]

        # Accept best dictionary word if within acoustic tolerance (vocab_bonus scales with length)
        dynamic_bonus = vocab_bonus + 0.35 * L
        if best_score + dynamic_bonus >= greedy_score:
            return best_word
        return greedy_word

    def decode_phrase(
        self,
        char_probs_list: List[np.ndarray],
        classes: Sequence[str],
        beam_width: int = 5,
        known_keys: Optional[set] = None,
    ) -> str:
        """Splits a continuous sentence on predicted spaces and repairs each word."""
        if not char_probs_list:
            return ""

        space_idx = None
        for target in ("space", " "):
            if target in classes:
                space_idx = list(classes).index(target)
                break

        words = []
        cur_probs: List[np.ndarray] = []
        for p in char_probs_list:
            pred_idx = int(np.argmax(p))
            if space_idx is not None and pred_idx == space_idx:
                if cur_probs:
                    words.append(
                        self.decode_word(cur_probs, classes, beam_width=beam_width, known_keys=known_keys)
                    )
                    cur_probs = []
            else:
                cur_probs.append(p)

        if cur_probs:
            words.append(
                self.decode_word(cur_probs, classes, beam_width=beam_width, known_keys=known_keys)
            )

        return " ".join(words)
