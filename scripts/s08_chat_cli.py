"""Uji chatbot lengkap dari terminal (RAG + classifier intent).

Contoh:
    python scripts/s08_chat_cli.py
    python scripts/s08_chat_cli.py --lang en
    python scripts/s08_chat_cli.py --no-llm        # uji gerbang + tautan + fallback tanpa memanggil Gemini
    python scripts/s08_chat_cli.py --no-intent     # tanpa classifier intent (hanya RAG)
    python scripts/s08_chat_cli.py -q "Di mana lokasi Javara Kemang?"
"""
import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.generation.answerer import ChatAnswerer  # noqa: E402
from src.intent.intent_adapter import load_intent_classifier  # noqa: E402
from src.intent.intent_router import IntentRouter  # noqa: E402
from src.generation.llm_client import LLMError  # noqa: E402

class _NoLLM:
    """Dummy LLM untuk menguji gerbang + tautan + fallback tanpa memanggil Gemini."""
    def generate(self, system, user):
        raise LLMError("--no-llm aktif")

def show(res: dict, verbose: bool) -> None:
    """
    Tampilkan hasil jawaban chatbot ke terminal.
    
    Args:
        res: Hasil jawaban chatbot.
        verbose: Jika True, tampilkan detail sumber.
    """
    print(f"\nBot: {res['answer']}")
    for link in res["links"]:
        print(f"  [{link['type']}] {link['label']}: {link['url']}")
    flags = f"refused={res['refused']} reason={res['reason']} lang={res['lang']} degraded={res['degraded']}"
    print(f"  ({flags})")
    it = res.get("intent")
    if it and it["label"]:
        print(f"  intent={it['label']} ({it['confidence']:.2f}) -> {it['action']}")
    if verbose:
        for s in res["sources"]:
            print(f"   - {s['id']:<14} {s['type']:<7} distance={s['distance']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-q", "--question")
    ap.add_argument("--lang", choices=["id", "en"])
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--no-intent", action="store_true", help="matikan classifier intent")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)

    answerer = ChatAnswerer(llm=_NoLLM() if args.no_llm else None)
    bot = IntentRouter(answerer, None if args.no_intent else load_intent_classifier())

    if args.question:
        res = bot.answer(args.question, args.lang)
        print(json.dumps(res, ensure_ascii=False, indent=2) if args.verbose else "", end="")
        show(res, args.verbose)
        return
    print("Chatbot Javara (ketik 'exit' untuk keluar)")
    while True:
        try:
            q = input("\nAnda: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q.lower() in {"exit", "quit", "keluar"}:
            break
        show(bot.answer(q, args.lang), args.verbose)


if __name__ == "__main__":
    main()