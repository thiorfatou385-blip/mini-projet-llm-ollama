# Assistant conversationnel avec Ollama et Streamlit

Mini-projet Python : un assistant conversationnel qui utilise un **LLM local** exécuté par [Ollama](https://ollama.com), avec une interface web Streamlit et une version console.

![Interface](screenshots/interface.png)

## Fonctionnalités

**Demandées**

- Envoi d'une question au modèle et affichage de la réponse
- Conversation multi-tours : l'historique est conservé et renvoyé au modèle
- Gestion des erreurs : Ollama arrêté, modèle absent, délai dépassé, réponse invalide
- Nouvelle conversation (réinitialisation)
- Choix du modèle parmi ceux installés dans Ollama
- Affichage de l'historique sous forme de conversation
- Prompt système modifiable (comportement de l'assistant)

**Bonus**

- Affichage progressif des réponses (streaming)
- Sauvegarde et rechargement des conversations (SQLite)
- Export de la conversation au format TXT
- Réglage de la température
- Statistiques d'utilisation (requêtes, caractères générés, temps moyen)
- Mode « réflexion » (thinking) activable pour les modèles qui le supportent

## Structure

```
mini-projet-llm-ollama/
├── app.py            # interface Streamlit
├── cli.py            # version console (terminal)
├── llm.py            # client de l'API HTTP d'Ollama
├── config.py         # paramètres (hôte, modèle, prompt système...)
├── requirements.txt
├── README.md
├── .gitignore
├── utils/
│   ├── __init__.py
│   └── history.py    # historique, export TXT, SQLite
└── screenshots/
    ├── interface.png         # interface Streamlit
    ├── terminal-ollama.png   # essais d'Ollama (Partie 1)
    ├── console.png           # version console
    └── erreur-connexion.png  # gestion des erreurs
```

| Fichier | Rôle |
|---|---|
| `config.py` | Tous les réglages au même endroit, surchargeables par variables d'environnement |
| `llm.py` | `list_models()` (GET `/api/tags`), `chat_stream()` / `chat()` (POST `/api/chat`), exception `OllamaError` |
| `utils/history.py` | Classe `ChatHistory` (ajout, réinitialisation, ajout du prompt système), export TXT, persistance SQLite |
| `app.py` | Interface Streamlit : barre latérale de paramètres + zone de discussion |
| `cli.py` | Même assistant dans le terminal, avec des commandes `/reset`, `/historique`, `/modele`... |

## Installation

1. **Installer Ollama** : <https://ollama.com/download>
2. **Télécharger le modèle** et le tester dans le terminal :
   ```bash
   ollama pull qwen3.5:2b
   ollama run qwen3.5:2b
   ```
3. **Cloner le dépôt et installer les dépendances** (Python 3.10 ou plus récent) :
   ```bash
   git clone https://github.com/thiorfatou385-blip/mini-projet-llm-ollama.git
   cd mini-projet-llm-ollama
   python -m venv .venv
   .venv\Scripts\activate            # Linux/macOS : source .venv/bin/activate
   pip install -r requirements.txt
   ```

## Exécution

Vérifiez qu'Ollama tourne (application Ollama ouverte, ou `ollama serve`), puis :

**Interface web (Streamlit)**

```bash
streamlit run app.py
```

L'application s'ouvre sur <http://localhost:8501>.

**Version console**

```bash
python cli.py                      # modèle par défaut
python cli.py --model llama3.2     # autre modèle installé
```

Commandes : `/aide`, `/historique`, `/reset`, `/modele [nom]`, `/systeme [texte]`, `/quitter`.

Variables d'environnement facultatives : `OLLAMA_HOST` (défaut `http://localhost:11434`), `OLLAMA_MODEL` (modèle présélectionné), `CHAT_DB_PATH` (fichier SQLite).

## Partie 1 : essais d'Ollama dans le terminal

```bash
ollama --version            # ollama version is 0.40.21
ollama list                 # qwen3.5:2b   324d162be6ca   2.7 GB
ollama show qwen3.5:2b      # caractéristiques du modèle (voir plus bas)
ollama run qwen3.5:2b --think=false "Écris un haïku sur la mer."
```

| Requête | Réponse du modèle | Temps |
|---|---|---|
| Écris un haïku sur la mer. | « Océan bleu émeraude, / Laves de sable qu'il lave à l'horizon, / Mouvement calme dans les vagues. » | ~10 s (premier appel, chargement du modèle compris) |
| Traduis en anglais : Le savoir est une lumière. | « Wisdom is a light. » | ~3 s |
| Combien font 17 x 23 ? Réponds seulement par le nombre. | « 391 » (correct) | ~3 s |
| Je m'appelle Awa… puis : Comment je m'appelle ? (via `cli.py`) | « Tu m'appelles Awa. » : le contexte est bien conservé par l'application | ~3 s |

On constate que le modèle répond correctement aux tâches simples (traduction, calcul), mais qu'il ne respecte pas la forme stricte d'un haïku (5-7-5). Il lui arrive aussi de proposer un code d'exemple qui utilise une autre API que celle demandée. Ces limites sont normales pour un modèle de seulement 2 milliards de paramètres.

## Le modèle utilisé : Qwen 3.5 (2B)

Informations obtenues avec `ollama show qwen3.5:2b` :

| Caractéristique | Valeur |
|---|---|
| Éditeur | Alibaba Cloud (équipe Qwen) |
| Architecture | `qwen35` : Transformer décodeur (autorégressif) |
| Paramètres | 2,3 milliards |
| Quantification | Q8_0 (poids sur 8 bits) |
| Taille sur disque | 2,7 Go |
| Longueur de contexte | 262 144 tokens |
| Dimension des embeddings | 2048 |
| Capacités | complétion, vision, outils (tools), réflexion (thinking) |
| Paramètres par défaut | temperature 1, top_k 20, top_p 0.95, presence_penalty 1.5 |
| Licence | Apache 2.0 |
| Langues | multilingue (dont le français) |

**Pourquoi ce modèle ?** Il est petit, donc rapide sur un ordinateur portable sans carte graphique dédiée, il est multilingue (il répond bien en français) et sa licence est libre. Le mode *thinking* (raisonnement affiché avant la réponse) est désactivé par défaut dans l'application pour gagner en rapidité. On peut l'activer dans la barre latérale.

**Fonctionnement d'un LLM.** Le modèle découpe le texte en *tokens* et prédit, à chaque étape, le token le plus probable suivant ce qui précède. En répétant ce processus, il génère une réponse. La *température* règle le hasard de ce choix : une valeur basse donne des réponses plus déterministes, une valeur haute des réponses plus créatives. Le modèle ne garde aucune mémoire entre deux requêtes. C'est pourquoi l'application renvoie **tout l'historique** (précédé du prompt système) à chaque nouvelle question : c'est ce qui donne l'impression d'une vraie conversation.

## Communication avec Ollama (API HTTP)

L'application appelle l'API HTTP d'Ollama avec la bibliothèque `requests` :

- `GET /api/tags` : liste des modèles installés
- `POST /api/chat` : envoi des messages (`system`, `user`, `assistant`) et réception de la réponse en flux (`"stream": true`, une ligne JSON par morceau)

Exemple de requête envoyée :

```json
{
  "model": "qwen3.5:2b",
  "messages": [
    {"role": "system", "content": "Tu es un assistant conversationnel utile..."},
    {"role": "user", "content": "Bonjour !"}
  ],
  "stream": true,
  "think": false,
  "options": {"temperature": 0.7}
}
```

Les erreurs réseau (`ConnectionError`, `Timeout`, code HTTP 404 pour un modèle absent…) sont converties en une exception `OllamaError`, avec un message clair affiché à l'utilisateur. La question restée sans réponse est alors retirée de l'historique.

## Captures d'écran

**Interface Streamlit : conversation avec le modèle**

![Interface Streamlit](screenshots/interface.png)

**Partie 1 : installation et essais d'Ollama dans le terminal**

![Essais Ollama dans le terminal](screenshots/terminal-ollama.png)

**Version console (`cli.py`) : contexte conservé, historique, changement de modèle, erreur gérée**

![Version console](screenshots/console.png)

**Gestion des erreurs : Ollama injoignable**

![Erreur de connexion](screenshots/erreur-connexion.png)

## Auteur

**Fatou Thior** : projet individuel, mini-projet Python « LLM et Ollama ».
