"""Version console de l'assistant (Partie 2 du projet).

Usage : python cli.py [--model NOM]

Commandes disponibles pendant la conversation :
    /aide         affiche l'aide
    /historique   affiche l'historique des échanges
    /reset        démarre une nouvelle conversation
    /modele NOM   change de modèle (sans argument : liste les modèles)
    /systeme TXT  remplace le prompt système
    /quitter      quitte le programme
"""

import argparse
import sys

import config
import llm
from utils.history import ChatHistory

AIDE = __doc__.split("Commandes disponibles pendant la conversation :")[1]


def afficher_historique(history: ChatHistory) -> None:
    if not len(history):
        print("(historique vide)")
        return
    for i, m in enumerate(history.messages, 1):
        qui = "Vous" if m["role"] == "user" else "Assistant"
        print(f"\n[{i}] {qui} :\n{m['content']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Assistant conversationnel (Ollama) en console")
    parser.add_argument("--model", default=config.DEFAULT_MODEL, help="modèle Ollama à utiliser")
    args = parser.parse_args()

    # Les consoles Windows n'utilisent pas toujours l'UTF-8
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    model = args.model
    system_prompt = config.DEFAULT_SYSTEM_PROMPT
    history = ChatHistory()

    try:
        disponibles = llm.list_models()
        if model not in disponibles and disponibles:
            print(f"⚠ « {model} » n'est pas installé. Modèles disponibles : {', '.join(disponibles)}")
    except llm.OllamaError as e:
        print(f"⚠ {e}")

    print(f"Assistant prêt (modèle : {model}). Tapez /aide pour l'aide, /quitter pour sortir.")

    while True:
        try:
            question = input("\nVous > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nAu revoir !")
            break
        if not question:
            continue

        # ----- Commandes -----
        if question.startswith("/"):
            cmd, _, arg = question.partition(" ")
            arg = arg.strip()
            if cmd in ("/quitter", "/exit", "/quit"):
                print("Au revoir !")
                break
            elif cmd == "/aide":
                print(AIDE)
            elif cmd == "/historique":
                afficher_historique(history)
            elif cmd == "/reset":
                history.reset()
                print("Nouvelle conversation démarrée.")
            elif cmd == "/modele":
                if arg:
                    model = arg
                    print(f"Modèle sélectionné : {model}")
                else:
                    try:
                        print("Modèles installés :", ", ".join(llm.list_models()) or "aucun")
                    except llm.OllamaError as e:
                        print(f"⚠ {e}")
            elif cmd == "/systeme":
                if arg:
                    system_prompt = arg
                    print("Prompt système mis à jour.")
                else:
                    print(f"Prompt système actuel : {system_prompt}")
            else:
                print("Commande inconnue. Tapez /aide.")
            continue

        # ----- Question au modèle -----
        history.add("user", question)
        print("Assistant > ", end="", flush=True)
        morceaux = []
        try:
            for morceau in llm.chat_stream(model, history.to_api_messages(system_prompt)):
                print(morceau, end="", flush=True)
                morceaux.append(morceau)
            print()
            history.add("assistant", "".join(morceaux))
        except llm.OllamaError as e:
            history.pop_last()  # la question n'a pas eu de réponse
            print(f"\n❌ {e}")
        except KeyboardInterrupt:
            history.pop_last()
            print("\n(réponse interrompue)")


if __name__ == "__main__":
    main()
