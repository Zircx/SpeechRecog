import difflib
import re
import chess

PIECE_MAP = {
    "knight": "N", "knights": "N", "night": "N", "nights": "N", "nite": "N", "horse": "N", "nit": "N",
    "bishop": "B", "bishops": "B", "bishup": "B",
    "rook": "R", "rooks": "R", "rock": "R", "brook": "R", "rug": "R", "castle": "R",
    "queen": "Q", "queens": "Q", "quinn": "Q",
    "king": "K", "kings": "K",
    "pawn": "", "pawns": "", "porn": "", "pon": "", "pond": "",
}
PIECE_WORDS = ["knight", "bishop", "rook", "queen", "king", "pawn"]

FILE_STRONG = {
    "a": "a", "alpha": "a", "alfa": "a",
    "b": "b", "bravo": "b", "bee": "b",
    "c": "c", "charlie": "c", "cee": "c",
    "d": "d", "delta": "d", "dee": "d",
    "e": "e", "echo": "e", "ee": "e",
    "f": "f", "foxtrot": "f", "ef": "f", "eff": "f",
    "g": "g", "golf": "g", "gee": "g", "jee": "g",
    "h": "h", "hotel": "h", "aitch": "h",
}

# Only treated as a file letter when followed directly by a rank number
FILE_WEAK = {
    "be": "b", "bi": "b",
    "see": "c", "sea": "c", "si": "c",
    "the": "d", "de": "d",
    "he": "e", "ye": "e",
    "age": "h", "each": "h",
    "ay": "a", "eh": "a", "hey": "a", "at": "a", "eight": "a",
}

COMBO_SQUARES = {
    "before": "b4", "befor": "b4", "befour": "b4",
    "afore": "a4", "asics": "a6", "basics": "b6",
}

RANK_MAP = {
    "1": "1", "one": "1", "won": "1", "wan": "1",
    "2": "2", "two": "2", "too": "2",
    "3": "3", "three": "3", "tree": "3", "free": "3",
    "4": "4", "four": "4", "for": "4", "fore": "4",
    "5": "5", "five": "5",
    "6": "6", "six": "6", "sex": "6",
    "7": "7", "seven": "7",
    "8": "8", "eight": "8", "ate": "8",
}

CAPTURE_WORDS = {"takes", "take", "taking", "captures", "capture", "x", "ex"}
PROMO_WORDS = {"promote", "promotes", "promoted", "promotion", "equals", "equal"}
FILLERS = {
    "uh", "um", "umm", "uhh", "er", "erm", "the", "play", "move",
    "okay", "ok", "so", "and", "then", "i", "ill", "will", "go",
    "let", "lets", "me", "my", "now",
}

CONFUSABLE_FILES = [{"b", "c", "d", "e", "g"}, {"a", "h"}, {"f", "h"}]

NUM_WORDS = {
    "1": "one", "2": "two", "3": "three", "4": "four",
    "5": "five", "6": "six", "7": "seven", "8": "eight",
}

# Case-aware compact SAN patterns so lowercase 'bxa6' stays a b-pawn capture (not Bishop 'Bxa6')
PIECE_SAN_RE = re.compile(r"^(?P<p>[NRQKnrqk]|B)(?P<f>[a-h])?(?P<x>x)?(?P<sq>[a-h][1-8])(?:=?(?P<promo>[QRBNqrbn]))?$")
PAWN_SAN_RE = re.compile(r"^(?:(?P<f>[a-h])(?P<x>x))?(?P<sq>[a-h][1-8])(?:=?(?P<promo>[QRBNqrbn]))?$")


def normalize_chess_text(raw_text: str) -> str:
    text = raw_text.lower().strip()
    text = re.sub(r"(?<=\b[a-h])\s*-\s*(?=[1-8]\b)", "", text)
    text = re.sub(r"[^\w\s\-]", " ", text)
    text = text.replace("_", " ")
    return re.sub(r"\s+", " ", text).strip()


def normalize_for_wer(raw_text: str) -> str:
    t = normalize_chess_text(raw_text).replace("-", " ")
    t = re.sub(r"\b([a-h])([1-8])\b", lambda m: f"{m.group(1)} {NUM_WORDS[m.group(2)]}", t)
    t = re.sub(r"\b([1-8])\b", lambda m: NUM_WORDS[m.group(1)], t)
    return re.sub(r"\s+", " ", t).strip()


def _strip_fillers(tokens: list) -> list:
    idx = 0
    while idx < len(tokens) - 1 and tokens[idx] in FILLERS:
        idx += 1
    return tokens[idx:]


def _match_piece(tok: str):
    if tok in PIECE_MAP:
        return PIECE_MAP[tok]
    if (
        len(tok) >= 4
        and tok not in FILE_STRONG
        and tok not in FILE_WEAK
        and tok not in RANK_MAP
        and tok not in CAPTURE_WORDS
        and tok not in PROMO_WORDS
    ):
        close = difflib.get_close_matches(tok, PIECE_WORDS, n=1, cutoff=0.8)
        if close:
            return PIECE_MAP[close[0]]
    return None


def parse_chess_command(raw_text: str) -> dict:
    t = normalize_chess_text(raw_text)

    if re.search(r"\b(undo|undue|under|take\s*back|go\s*back|takeback)\b", t) and len(t.split()) <= 4:
        return {"type": "command", "command": "UNDO", "normalized": t}
    if re.search(r"\b(reset|re\s*set|new\s*game|restart|start\s*over)\b", t):
        return {"type": "command", "command": "RESET", "normalized": t}
    if re.search(r"\b(flip|rotate|turn)\s*(the\s*)?board\b", t):
        return {"type": "command", "command": "FLIP", "normalized": t}

    if re.search(r"\b(castle|castles|castling)\s*(on\s*the\s*)?queen\s*side\b|\bqueen\s*side\s*castle\b|\blong\s*castle\b|\b(o|0)[\s\-]*(o|0)[\s\-]*(o|0)\b", t):
        return {"type": "move", "san": "O-O-O", "piece": "K", "target": None, "capture": False, "normalized": t}
    if re.search(r"\b(castle|castles|castling)\s*(on\s*the\s*)?king\s*side\b|\bking\s*side\s*castle\b|\bshort\s*castle\b|^castles?$|\b(o|0)[\s\-]*(o|0)\b", t):
        return {"type": "move", "san": "O-O", "piece": "K", "target": None, "capture": False, "normalized": t}

    # Preserve original case for single-token SAN like "bxa6" vs "Bxa6"
    raw_words = re.sub(r"[^\w=\-]", " ", raw_text.strip()).split()
    while len(raw_words) > 1 and raw_words[0].lower() in FILLERS:
        raw_words.pop(0)

    if len(raw_words) == 1 and len(raw_words[0]) <= 8:
        single = raw_words[0].replace("-", "")
        mp = PAWN_SAN_RE.match(single)
        mb = PIECE_SAN_RE.match(single)
        if mp:
            src = mp.group("f")
            cap = bool(mp.group("x"))
            promo = (mp.group("promo") or "").upper() or None
            san = (src or "") + ("x" if cap else "") + mp.group("sq") + (f"={promo}" if promo else "")
            return {
                "type": "move", "san": san, "piece": "", "piece_given": False,
                "source_file": src, "target": mp.group("sq"), "capture": cap,
                "promotion": promo, "normalized": t,
            }
        if mb:
            piece = mb.group("p").upper()
            src = mb.group("f")
            cap = bool(mb.group("x"))
            promo = (mb.group("promo") or "").upper() or None
            san = piece + (src or "") + ("x" if cap else "") + mb.group("sq") + (f"={promo}" if promo else "")
            return {
                "type": "move", "san": san, "piece": piece, "piece_given": True,
                "source_file": src, "target": mb.group("sq"), "capture": cap,
                "promotion": promo, "normalized": t,
            }

    tokens = _strip_fillers(t.replace("-", " ").split())
    items = []
    i = 0
    n = len(tokens)

    while i < n:
        tok = tokens[i]
        nxt = tokens[i + 1] if i + 1 < n else None

        if re.fullmatch(r"[a-h][1-8]", tok):
            items.append(("SQ", tok))
            i += 1
            continue

        # Whisper sometimes transcribes "knight c to e7" as "Nc2, E7"
        if re.fullmatch(r"[nbrqk][a-h][1-8]", tok):
            items.append(("PIECE", tok[0].upper()))
            items.append(("SQ", tok[1:]))
            i += 1
            continue

        # Whisper often hears "a 6" as "86"
        if re.fullmatch(r"8[1-8]", tok):
            items.append(("SQ", "a" + tok[1]))
            i += 1
            continue

        if tok in COMBO_SQUARES:
            items.append(("SQ", COMBO_SQUARES[tok]))
            i += 1
            continue

        if tok in CAPTURE_WORDS:
            items.append(("CAP", tok))
            i += 1
            continue

        if tok in PROMO_WORDS:
            items.append(("PROMO", tok))
            i += 1
            continue

        file_char = FILE_STRONG.get(tok)
        if file_char is None and tok in FILE_WEAK and nxt in RANK_MAP:
            file_char = FILE_WEAK[tok]

        if file_char is not None:
            if nxt in RANK_MAP:
                items.append(("SQ", file_char + RANK_MAP[nxt]))
                i += 2
                continue
            if nxt in {"to", "tu"}:
                after = tokens[i + 2] if i + 2 < n else None
                is_another_coord = (
                    after in FILE_STRONG
                    or after in FILE_WEAK
                    or after in RANK_MAP
                    or (after is not None and bool(re.fullmatch(r"[a-h][1-8]", after)))
                    or after in {"to", "tu"}
                )
                if not is_another_coord:
                    items.append(("SQ", file_char + "2"))
                    i += 2
                    continue
            if tok not in PIECE_MAP:
                items.append(("FILE", file_char))
                i += 1
                continue

        piece_sym = _match_piece(tok)
        if piece_sym is not None:
            items.append(("PIECE", piece_sym))
            i += 1
            continue

        items.append(("OTHER", tok))
        i += 1

    squares = [val for kind, val in items if kind == "SQ"]
    if not squares:
        return {"type": "unrecognized", "san": None, "normalized": t}

    piece = ""
    piece_given = False
    first_sq_idx = next(idx for idx, (kind, _) in enumerate(items) if kind == "SQ")
    for kind, val in items[:first_sq_idx]:
        if kind == "PIECE":
            piece = val
            piece_given = True
            break

    capture = any(kind == "CAP" for kind, _ in items)

    promo_piece = None
    has_promo_word = any(kind == "PROMO" for kind, _ in items)
    last_sq_idx = max(idx for idx, (kind, _) in enumerate(items) if kind == "SQ")
    for kind, val in items[last_sq_idx + 1:]:
        if kind == "PIECE" and val:
            if has_promo_word or (not piece_given and squares[-1][1] in "18"):
                promo_piece = val
                break
    if has_promo_word and promo_piece is None:
        promo_piece = "Q"

    target_sq = squares[-1]
    standalone_files = [val for kind, val in items[:last_sq_idx] if kind == "FILE"]
    source_file = standalone_files[0] if standalone_files else None
    if len(squares) >= 2 and source_file is None:
        source_file = squares[0][0]

    san = piece
    if source_file:
        if piece == "" and capture:
            san += source_file
        elif piece != "" and (len(squares) >= 2 or standalone_files):
            san += source_file
    if capture:
        san += "x"
    san += target_sq
    if promo_piece:
        san += f"={promo_piece}"

    return {
        "type": "move",
        "san": san,
        "piece": piece,
        "piece_given": piece_given,
        "source_file": source_file,
        "target": target_sq,
        "capture": capture,
        "promotion": promo_piece,
        "normalized": t,
    }


def _file_cost(heard: str, actual: str, mismatch_penalty: float = 3.0) -> float:
    if heard == actual:
        return 0.0
    for group in CONFUSABLE_FILES:
        if heard in group and actual in group:
            return 0.6
    return mismatch_penalty


def _move_cost(parsed: dict, board: chess.Board, move: chess.Move) -> float:
    cost = 0.0
    ptype = board.piece_type_at(move.from_square)
    actual_piece = "" if ptype == chess.PAWN else chess.piece_symbol(ptype).upper()
    if actual_piece != parsed.get("piece", ""):
        cost += 3.0

    dest = chess.square_name(move.to_square)
    target_file, target_rank = parsed["target"][0], parsed["target"][1]
    cost += _file_cost(target_file, dest[0], mismatch_penalty=3.0)
    if target_rank != dest[1]:
        cost += 2.5

    if bool(parsed.get("capture")) != board.is_capture(move):
        cost += 0.4

    src_file = parsed.get("source_file")
    if src_file:
        actual_src = chess.square_name(move.from_square)[0]
        cost += _file_cost(src_file, actual_src, mismatch_penalty=1.5)

    actual_promo = chess.piece_symbol(move.promotion).upper() if move.promotion else ""
    spoken_promo = parsed.get("promotion") or ""
    if actual_promo or spoken_promo:
        if spoken_promo:
            cost += 0.0 if spoken_promo == actual_promo else 1.5
        else:
            cost += 0.2 if actual_promo == "Q" else 0.9

    return cost


def legal_moves_prompt(board: chess.Board, limit: int = 30) -> str:
    moves = list(board.legal_moves)
    moves.sort(key=lambda m: (not board.is_capture(m), not board.gives_check(m)))
    sans = [board.san(m).replace("+", "").replace("#", "") for m in moves[:limit]]
    return "Chess move, for example: " + ", ".join(sans) + "."


def resolve_move_on_board(raw_text: str, board: chess.Board) -> dict:
    parsed = parse_chess_command(raw_text)
    if parsed["type"] != "move":
        return parsed

    san = parsed["san"]

    # 1. Exact SAN match
    try:
        move = board.parse_san(san)
        return {**parsed, "legal": True, "uci": move.uci(), "san": board.san(move), "disambiguated": False}
    except ValueError:
        pass

    # Handle Whisper capitalizing sentence-initial b-pawn captures ("Bxa6." -> "bxa6")
    if san and san.startswith("B") and len(san) >= 3:
        pawn_san = "b" + san[1:]
        try:
            move = board.parse_san(pawn_san)
            return {
                **parsed,
                "piece": "",
                "source_file": "b",
                "legal": True,
                "uci": move.uci(),
                "san": board.san(move),
                "disambiguated": True,
                "recovery_reason": f"b_pawn_case_fix ({san} -> {board.san(move)})",
            }
        except ValueError:
            pass

    if parsed.get("target") is None:
        return {**parsed, "legal": False, "disambiguated": False}

    # 2. Score all legal moves by phonetic similarity
    scored = [(_move_cost(parsed, board, m), m) for m in board.legal_moves]
    scored.sort(key=lambda item: item[0])
    if not scored:
        return {**parsed, "legal": False, "disambiguated": False}

    best_cost, best_move = scored[0]
    if best_cost <= 1.6:
        close_matches = [m for c, m in scored if c - best_cost < 0.5]
        if len(close_matches) == 1:
            return {
                **parsed,
                "legal": True,
                "uci": best_move.uci(),
                "san": board.san(best_move),
                "original_san": san,
                "disambiguated": True,
                "match_cost": round(best_cost, 2),
                "recovery_reason": f"phonetic_match ({san} -> {board.san(best_move)})",
            }
        return {
            **parsed,
            "legal": False,
            "disambiguated": False,
            "ambiguous": [board.san(m) for m in close_matches][:4],
        }

    suggestions = [board.san(m) for c, m in scored if c <= 3.6][:3]
    return {**parsed, "legal": False, "disambiguated": False, "suggestions": suggestions}
