# hawkline-voice-agent

Un assistant vocal pour les données et modèles de [Hawkline](https://hawklinevision.com/agents).
La transcription, le LLM et la synthèse vocale tournent en local. 
Seuls les appels d'outils partent vers l'API Hawkline.

```
micro → Parakeet (STT) → LLM local ⇄ outils Hawkline (MCP ou REST) → Kokoro (TTS) → haut-parleurs
```

Tout le code est dans `agent.py`, les réglages dans `config.toml` et la clé est à mettre dans `.env`.

## Installation

Il faut installer [uv](https://docs.astral.sh/uv/), [Ollama](https://ollama.com) et obtenir une clé Hawkline : 
le compte est gratuit sur [hawklinevision.com/agents](https://hawklinevision.com/agents) et 
la clé se crée dans la [console](https://hawklinevision.com/agents/console).

macOS :

```bash
brew install uv ollama && brew services start ollama
git clone https://github.com/brieuctrader/hawkline-voice-agent && cd hawkline-voice-agent
cp .env.example .env      # puis mettre votre clé api Hawkline dans .env
uv run agent.py --pull    # télécharge la voix, la transcription et le LLM (~26 Go)
uv run agent.py
```

Au premier lancement, autorisez le terminal dans Réglages Système → Confidentialité et sécurité, sous Micro,
Accessibilité et Surveillance de l'entrée, puis relancez-le.

Windows :

```powershell
winget install astral-sh.uv Ollama.Ollama
git clone https://github.com/brieuctrader/hawkline-voice-agent; cd hawkline-voice-agent
copy .env.example .env
uv run agent.py --pull
uv run agent.py
```

Windows est moins testé que macOS. Si vous rencontrez un bug, les PR sont bienvenues.

## Utilisation

| | macOS | Windows |
|---|---|---|
| Parler | maintenir Option droite | maintenir Alt droite (AltGr) |
| Couper la réponse | rappuyer sur Option droite | rappuyer sur Alt droite |
| Effacer la conversation | appui seul sur Cmd droite | appui seul sur Ctrl droite |

Les touches marchent même quand une autre application est au premier plan. Elles se changent dans `config.toml`.

Pendant un appel à Hawkline, l'agent prononce une phrase d'attente courte (« Je regarde les marchés de prédiction. »), puis
une autre si l'appel dure plus de 4 s. Il lit chaque phrase dès qu'elle est écrite.

`language = "en"` dans `config.toml` (ou `--lang en`) passe la voix et les réponses en anglais. `-v` affiche la
latence de chaque étape et le contenu de chaque appel d'outil.

## Choisir un LLM

N'importe quel modèle qui sait appeler des outils fait l'affaire. Le défaut, `qwen3.6:35b-a3b`, demande 32 Go de
RAM. Sur un M4 Pro, une réponse qui fait un ou deux appels Hawkline prend 3 à 10 s. `inkling-2-mini` donne des
réponses plus détaillées, mais il est environ trois fois plus lent. 

Libre à vous d'utiliser d'autres modèles.
Avec moins de mémoire, prenez un modèle plus petit (`qwen3.5:9b`, `gemma4:12b`, `qwen3.5:4b`…) et vérifiez le
contexte : les 27 outils Hawkline pèsent environ 9k tokens, et Ollama peut descendre à 4k sur une petite machine.
Deux solutions : lancer `OLLAMA_CONTEXT_LENGTH=16384 ollama serve`, ou ne garder que quelques outils :

```toml
[hawkline]
tools = ["resolve", "brief", "asset", "moves", "calendar", "rate_path", "crowd", "news"]
```

LM Studio, llama.cpp et tout serveur compatible avec l'API OpenAI fonctionnent aussi : changez `base_url` et
`model` dans `config.toml`, et mettez `LLM_API_KEY` dans `.env` si le serveur demande une clé.

## Plans Hawkline

Le plan gratuit, Scout, donne accès à `brief`, `resolve`, `track_record`, `usage` et `ontology`. Les autres outils
demandent un plan payant : ([tarifs](https://hawklinevision.com/agents/pricing)).

Licence MIT. Outil de recherche, pas de conseil en investissement.
