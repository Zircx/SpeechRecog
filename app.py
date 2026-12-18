"""
FastAPI + WebSocket Backend for Real-Time Voice Chess (100% Local).
Uses python-chess for full rule validation, Legal-Move Disambiguation,
and an optional built-in offline mini-bot opponent.
"""

import asyncio
import random
from pathlib import Path
from typing import Dict, Any, List, Optional

import chess
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from asr_engine import LocalStreamingASR
from chess_parser import resolve_move_on_board, legal_moves_prompt

BASE_DIR = Path(__file__).resolve().parent
app = FastAPI(title="Real-Time Voice Chess (Local ASR)")
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")

asr_engine: Optional[LocalStreamingASR] = None
board = chess.Board()
move_history: List[str] = []
last_move_squares: List[str] = []
game_mode = "analysis"  # "analysis" or "bot"


@app.on_event("startup")
def load_model():
    global asr_engine
    # Contextual biasing: Whisper is prompted with the legal moves of the CURRENT position
    asr_engine = LocalStreamingASR(context_provider=lambda: legal_moves_prompt(board))


@app.get("/")
def index():
    return FileResponse(str(BASE_DIR / "static" / "index.html"))


def _board_state() -> Dict[str, Any]:
    status_msg = "White to move" if board.turn == chess.WHITE else "Black to move"
    if board.is_checkmate():
        winner = "Black" if board.turn == chess.WHITE else "White"
        status_msg = f"Checkmate! {winner} wins."
    elif board.is_stalemate():
        status_msg = "Draw by Stalemate."
    elif board.is_check():
        status_msg += " (CHECK!)"

    return {
        "fen": board.fen(),
        "turn": "white" if board.turn == chess.WHITE else "black",
        "game_status": status_msg,
        "history": move_history,
        "last_move": last_move_squares,
        "mode": game_mode,
        "model": asr_engine.model_size if asr_engine else "unloaded",
    }


def _pick_bot_move() -> Optional[chess.Move]:
    """Simple built-in offline opponent: prefers captures/checks, otherwise random legal move."""
    legal = list(board.legal_moves)
    if not legal:
        return None
    captures = [m for m in legal if board.is_capture(m)]
    checks = [m for m in legal if board.gives_check(m)]
    if checks:
        return random.choice(checks)
    if captures:
        return random.choice(captures)
    return random.choice(legal)


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    global game_mode, last_move_squares
    await ws.accept()
    loop = asyncio.get_running_loop()

    await ws.send_json({"event": "sync", **_board_state()})

    def handle_asr_event(payload: Dict[str, Any]):
        global last_move_squares
        if payload["event"] == "final":
            resolved = resolve_move_on_board(payload["text"], board)
            payload["parsed"] = resolved

            if resolved["type"] == "command":
                cmd = resolved["command"]
                if cmd == "UNDO":
                    if board.move_stack:
                        board.pop()
                        if move_history:
                            move_history.pop()
                        if game_mode == "bot" and board.move_stack and board.turn == chess.BLACK:
                            board.pop()
                            if move_history:
                                move_history.pop()
                        last_move_squares = []
                        payload["notice"] = "Undid last move via voice."
                elif cmd == "RESET":
                    board.reset()
                    move_history.clear()
                    last_move_squares = []
                    payload["notice"] = "Board reset to starting position."
                elif cmd == "FLIP":
                    payload["flip"] = True
                    payload["notice"] = "Board flipped."
                payload.update(_board_state())

            elif resolved["type"] == "move":
                if resolved.get("legal"):
                    move = chess.Move.from_uci(resolved["uci"])
                    san_str = board.san(move)
                    board.push(move)
                    move_history.append(san_str)
                    last_move_squares = [chess.square_name(move.from_square), chess.square_name(move.to_square)]

                    if resolved.get("disambiguated"):
                        payload["notice"] = f"Played {san_str} (Auto-recovered: {resolved.get('recovery_reason')})"
                    else:
                        payload["notice"] = f"Played {san_str}"

                    # If playing vs Local Bot and it's Black's turn, make a bot reply
                    if game_mode == "bot" and not board.is_game_over() and board.turn == chess.BLACK:
                        bot_move = _pick_bot_move()
                        if bot_move:
                            bot_san = board.san(bot_move)
                            board.push(bot_move)
                            move_history.append(bot_san)
                            last_move_squares = [
                                chess.square_name(bot_move.from_square),
                                chess.square_name(bot_move.to_square),
                            ]
                            payload["notice"] += f" | Bot replied: {bot_san}"
                            payload["bot_move"] = bot_san

                    payload.update(_board_state())
                elif resolved.get("ambiguous"):
                    payload["notice"] = (f"Ambiguous (heard: '{payload['text']}'). Did you mean "
                                         + " or ".join(resolved["ambiguous"]) + "? Say the starting file, e.g. 'knight b d two'.")
                elif resolved.get("suggestions"):
                    payload["notice"] = (f"Illegal move '{resolved.get('san')}' (heard: '{payload['text']}'). Closest legal: "
                                         + ", ".join(resolved["suggestions"]))
                else:
                    payload["notice"] = f"Illegal move: '{resolved.get('san')}' (heard: '{payload['text']}')"
            else:
                payload["notice"] = f"No chess move detected in: '{payload['text']}'"

        asyncio.run_coroutine_threadsafe(ws.send_json(payload), loop)

    try:
        while True:
            msg = await ws.receive_json()
            action = msg.get("action")

            if action == "start" and asr_engine:
                asr_engine.start(handle_asr_event)
            elif action == "stop" and asr_engine:
                asr_engine.stop()
            elif action == "undo":
                if board.move_stack:
                    board.pop()
                    if move_history:
                        move_history.pop()
                    last_move_squares = []
                await ws.send_json({"event": "sync", "notice": "Last move undone.", **_board_state()})
            elif action == "reset":
                board.reset()
                move_history.clear()
                last_move_squares = []
                await ws.send_json({"event": "sync", "notice": "Board reset.", **_board_state()})
            elif action == "set_mode":
                game_mode = msg.get("mode", "analysis")
                board.reset()
                move_history.clear()
                last_move_squares = []
                await ws.send_json({
                    "event": "sync",
                    "notice": f"Switched to {'Vs Local Bot' if game_mode == 'bot' else 'Free Analysis'} mode.",
                    **_board_state(),
                })

    except WebSocketDisconnect:
        if asr_engine:
            asr_engine.stop()
