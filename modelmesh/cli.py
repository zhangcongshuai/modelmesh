"""Minimal command-line interface for modelmesh.

Examples
--------
    modelmesh providers
    modelmesh chat --model openai/gpt-4o --message "Hello!"
    modelmesh chat --model deepseek/deepseek-chat --message "Hi" --stream
"""
from __future__ import annotations

import argparse
import sys

from .client import SyncChatClient
from .registry import Registry


def _cmd_providers(_args: argparse.Namespace) -> int:
    Registry.ensure_builtins()
    print("Registered providers:")
    for p in Registry.list_providers():
        meta = Registry.metadata(p)
        print(f"  - {p:12s} {meta.get('display_name', ''):16s} {meta.get('description', '')}")
    return 0


def _cmd_chat(args: argparse.Namespace) -> int:
    client = SyncChatClient(model=args.model, api_key=args.api_key, base_url=args.base_url)
    request = {
        "model": args.model,
        "messages": [{"role": "user", "content": args.message}],
    }
    if args.stream:
        for chunk in client.chat_stream(request):
            for choice in chunk.choices:
                if choice.delta and choice.delta.content:
                    sys.stdout.write(choice.delta.content)
                    sys.stdout.flush()
        sys.stdout.write("\n")
        return 0
    resp = client.chat(request)
    print(resp.choices[0].message.content)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="modelmesh", description="Unified multi-model adapter CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_prov = sub.add_parser("providers", help="List registered providers")
    p_prov.set_defaults(func=_cmd_providers)

    p_chat = sub.add_parser("chat", help="Send a single message")
    p_chat.add_argument("--model", required=True, help="provider/model, e.g. openai/gpt-4o")
    p_chat.add_argument("--message", required=True, help="User message")
    p_chat.add_argument("--api-key", default=None, help="API key (or use env var)")
    p_chat.add_argument("--base-url", default=None, help="Override endpoint base URL")
    p_chat.add_argument("--stream", action="store_true", help="Stream the response")
    p_chat.set_defaults(func=_cmd_chat)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
