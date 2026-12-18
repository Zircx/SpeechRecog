"""Parser tests: (1) clean ground truth, (2) realistic Whisper mistakes, (3) legal-move recovery."""
import csv
from pathlib import Path

import chess
from chess_parser import parse_chess_command, resolve_move_on_board

BASE = Path(__file__).resolve().parent
fails = []


def check(name, got, exp, ctx=""):
    if got != exp:
        fails.append((name, ctx, exp, got))
    return got == exp


# 1. ground truth (clean reference text)
rows = list(csv.DictReader(open(BASE / "data" / "ground_truth.csv", encoding="utf-8")))
p1 = 0
for r in rows:
    res = parse_chess_command(r["reference_text"])
    exp = r["expected_san"]
    got = f"CMD_{res.get('command')}" if exp.startswith("CMD_") and res["type"] == "command" else res.get("san")
    p1 += check("gt", got, exp, r["reference_text"])

# 2. realistic Whisper outputs (no board needed)
whisper_like = [
    ("E4.", "e4"), ("E-4", "e4"), ("e 4", "e4"), ("E for", "e4"), ("Knight to F-3.", "Nf3"),
    ("Night to F3", "Nf3"), ("Nf3", "Nf3"), ("Bishop takes C4.", "Bxc4"), ("Bxc4", "Bxc4"),
    ("exd5", "exd5"), ("Bishop takes c for", "Bxc4"), ("Be four", "b4"), ("Before.", "b4"),
    ("Dee four", "d4"), ("Gee three", "g3"), ("Sea three", "c3"), ("See four", "c4"),
    ("Rock to E-1.", "Re1"), ("Rook to e won", "Re1"), ("Queen to D two", "Qd2"),
    ("Queen to d to", "Qd2"), ("Um, knight f3", "Nf3"), ("Play e4", "e4"),
    ("Pawn to E4", "e4"), ("E takes D5", "exd5"), ("e eight promote to queen", "e8=Q"),
    ("E8 equals queen.", "e8=Q"), ("e eight queen", "e8=Q"), ("Castle king side.", "O-O"),
    ("Castles", "O-O"), ("Castle queenside", "O-O-O"), ("O-O-O", "O-O-O"), ("Knights to f3", "Nf3"),
    ("Bishup to c4", "Bc4"), ("Knight b d two", "Nbd2"), ("e two to e four", "e4"),
]
p2 = sum(check("whisper", parse_chess_command(t).get("san"), e, t) for t, e in whisper_like)
for t, c in [("Undo.", "UNDO"), ("Undo move", "UNDO"), ("Take back", "UNDO"),
             ("Reset board.", "RESET"), ("New game", "RESET"), ("Flip the board", "FLIP")]:
    p2 += check("cmd", parse_chess_command(t).get("command"), c, t)
n2 = len(whisper_like) + 6

# 3. legal-move recovery with a real board
def play(fen_or_moves, text):
    b = chess.Board()
    if fen_or_moves and "/" in fen_or_moves:
        b = chess.Board(fen_or_moves)
    else:
        for mv in (fen_or_moves or "").split():
            b.push_san(mv)
    r = resolve_move_on_board(text, b)
    return r["san"] if r.get("legal") else (("AMBIG:" + "/".join(sorted(r["ambiguous"]))) if r.get("ambiguous") else None)

ctx = [
    ("", "knight to d three", "Nc3"),        # E-set: d heard, c intended (Nd3 illegal, Nc3 only close)
    ("", "e takes d five", None),             # nothing to capture -> must NOT play anything
    ("e4 d5", "e takes d five", "exd5"),
    ("e4 d5", "e four takes d five", "exd5"),
    ("e4 d5", "bishop d five", "Bb5+"),         # Bd5 illegal -> recovered to Bb5 (E-set d~b)
    ("e4 e5 Nf3 Nc6", "bishop c four", "Bc4"),
    ("e4 e5 Nf3 Nc6", "bishop to see four", "Bc4"),
    ("e4 e5 Nf3 Nc6", "bishop takes c four", "Bc4"),  # extra "takes" is tolerated
    ("e4 e5 Nf3 Nc6", "bishop b five", "Bb5"),
    ("e4 e5 Nf3 Nc6", "bishop be five", "Bb5"),
    ("e4 e5 Nf3 Nc6", "bishop to d five", "Bb5"),     # Bd5 illegal -> Bb5 (only close legal move)
    ("e4 e5 Nf3 Nc6", "castle", None),
    ("e4 e5 Nf3 Nc6 Bc4 Bc5", "castle kingside", "O-O"),
    ("", "d three", "d3"),
    ("", "knight to e three", "Nc3"),                 # e3 illegal for knights; Nc3 phonetically close
    ("", "b four", "b4"),
    ("", "g five", None),                              # pawn g5 illegal; far from anything
]
p3 = 0
for fen, text, exp in ctx:
    got = play(fen, text)
    p3 += check("ctx", got, exp, f"[{fen}] {text}")
# ambiguity: both Nbd2 and Nfd2 possible
amb = play("4k3/8/8/8/8/5N2/8/1N2K3 w - - 0 1", "knight to d two")
p3 += check("ambig", amb, "AMBIG:Nbd2/Nfd2", "two knights can reach d2")
ctx.append(None)
print("ambiguity case ->", amb)

print(f"Ground truth parsing   : {p1}/{len(rows)}")
print(f"Whisper-like outputs   : {p2}/{n2}")
print(f"Legal-move recovery    : {p3}/{len(ctx)}")
for f in fails:
    print("  FAIL:", f)
