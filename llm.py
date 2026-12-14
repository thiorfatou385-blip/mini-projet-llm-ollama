"""Communication avec Ollama via son API HTTP (/api/tags et /api/chat)."""

import json
from typing import Iterator

import requests

import config


class OllamaError(Exception):
    """Erreur de communication avec le serveur Ollama."""


def list_models() -> list[str]:
    """Retourne les noms des modèles installés localement."""
    try:
        r = requests.get(f"{config.OLLAMA_HOST}/api/tags", timeout=5)
        r.raise_for_status()
    except requests.exceptions.ConnectionError as e:
        raise OllamaError(
            f"Impossible de joindre Ollama sur {config.OLLAMA_HOST}. "
            "Vérifiez qu'il est lancé (`ollama serve`)."
        ) from e
    except requests.exceptions.Timeout as e:
        raise OllamaError("Ollama ne répond pas (délai dépassé).") from e
    except requests.exceptions.RequestException as e:
        raise OllamaError(f"Erreur lors de la récupération des modèles : {e}") from e
    return [m["name"] for m in r.json().get("models", [])]


def chat_stream(
    model: str,
    messages: list[dict],
    temperature: float = config.DEFAULT_TEMPERATURE,
    think: bool = config.DEFAULT_THINK,
) -> Iterator[str]:
    """Envoie la conversation au modèle et renvoie la réponse morceau par morceau.

    `messages` est une liste de dicts {"role": "system"|"user"|"assistant", "content": str}.
    """
    payload = {
        "model": model,
        "messages": messages,
        "stream": True,
        "think": think,
        "options": {"temperature": temperature},
    }
    try:
        with requests.post(
            f"{config.OLLAMA_HOST}/api/chat",
            json=payload,
            stream=True,
            timeout=config.REQUEST_TIMEOUT,
        ) as r:
            if r.status_code == 404:
                raise OllamaError(
                    f"Modèle « {model} » introuvable. Téléchargez-le avec `ollama pull {model}`."
                )
            r.raise_for_status()
            for line in r.iter_lines():
                if not line:
                    continue
                data = json.loads(line)
                if "error" in data:
                    raise OllamaError(data["error"])
                chunk = data.get("message", {}).get("content", "")
                if chunk:
                    yield chunk
                if data.get("done"):
                    break
    except requests.exceptions.ConnectionError as e:
        raise OllamaError(
            f"Connexion à Ollama impossible ({config.OLLAMA_HOST}). "
            "Vérifiez qu'il est lancé."
        ) from e
    except requests.exceptions.Timeout as e:
        raise OllamaError("Délai dépassé : le modèle met trop de temps à répondre.") from e
    except requests.exceptions.RequestException as e:
        raise OllamaError(f"Erreur HTTP : {e}") from e
    except json.JSONDecodeError as e:
        raise OllamaError("Réponse invalide reçue d'Ollama.") from e


def chat(
    model: str,
    messages: list[dict],
    temperature: float = config.DEFAULT_TEMPERATURE,
    think: bool = config.DEFAULT_THINK,
) -> str:
    """Version non progressive : renvoie la réponse complète."""
    return "".join(chat_stream(model, messages, temperature, think))
