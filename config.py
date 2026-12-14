"""Configuration centrale de l'application."""

import os

# Adresse du serveur Ollama (modifiable via la variable d'environnement OLLAMA_HOST)
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")

# Modèle utilisé par défaut si aucun n'est choisi dans l'interface
DEFAULT_MODEL = os.getenv("OLLAMA_MODEL", "qwen3.5:2b")

# Délai maximal (secondes) pour joindre Ollama / attendre une réponse
REQUEST_TIMEOUT = 120

# Paramètres de génération
DEFAULT_TEMPERATURE = 0.7
MIN_TEMPERATURE = 0.0
MAX_TEMPERATURE = 2.0

# Mode « réflexion » (thinking) des modèles qui le supportent (Qwen 3.5, DeepSeek-R1...).
# Désactivé par défaut : les réponses sont bien plus rapides.
DEFAULT_THINK = False

# Prompt système : définit le comportement de l'assistant
DEFAULT_SYSTEM_PROMPT = (
    "Tu es un assistant conversationnel utile, clair et concis. "
    "Tu réponds dans la langue de l'utilisateur. "
    "Si tu ne connais pas la réponse, dis-le honnêtement."
)

# Base SQLite pour la sauvegarde des conversations
DB_PATH = os.getenv("CHAT_DB_PATH", "conversations.db")
