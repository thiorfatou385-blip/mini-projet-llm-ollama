"""Interface Streamlit de l'assistant conversationnel (Ollama)."""

import time

import streamlit as st
import streamlit.components.v1 as components

import config
import llm
from utils import history as hist

st.set_page_config(page_title="Assistant LLM local", page_icon="🤖", layout="centered")

# Streamlit déclare ses pages en anglais (lang="en"). Le navigateur propose alors de
# « traduire » ce texte français, ce qui modifie la page à l'insu de Streamlit et provoque
# l'erreur « Failed to execute 'removeChild' on 'Node' ». On déclare donc la page en
# français et on interdit la traduction automatique.
components.html(
    """<script>
    const doc = window.parent.document;
    doc.documentElement.lang = "fr";
    doc.documentElement.setAttribute("translate", "no");
    doc.body.classList.add("notranslate");
    if (!doc.querySelector('meta[name="google"]')) {
        const meta = doc.createElement("meta");
        meta.name = "google";
        meta.content = "notranslate";
        doc.head.appendChild(meta);
    }
    // ce bloc invisible ne doit pas occuper de place dans la page
    const box = window.frameElement && window.frameElement.closest('[data-testid="stElementContainer"]');
    if (box) box.style.display = "none";
    </script>""",
    height=0,
)


# ---------- État de session ----------
def init_state() -> None:
    st.session_state.setdefault("history", hist.ChatHistory())
    st.session_state.setdefault("stats", {"requests": 0, "chars": 0, "seconds": 0.0})


init_state()
history: hist.ChatHistory = st.session_state.history

# ---------- Barre latérale ----------
with st.sidebar:
    st.header("⚙️ Paramètres")

    try:
        models = llm.list_models()
        error = None
    except llm.OllamaError as e:
        models, error = [], str(e)

    if error:
        st.error(error)
    if not models:
        if not error:
            st.warning(f"Aucun modèle installé. Lancez `ollama pull {config.DEFAULT_MODEL}`.")
        models = [config.DEFAULT_MODEL]

    index = next((i for i, m in enumerate(models) if m.startswith(config.DEFAULT_MODEL)), 0)
    model = st.selectbox("Modèle LLM", models, index=index)
    temperature = st.slider(
        "Température", config.MIN_TEMPERATURE, config.MAX_TEMPERATURE,
        config.DEFAULT_TEMPERATURE, 0.1,
    )
    think = st.toggle(
        "Mode réflexion (thinking)", config.DEFAULT_THINK,
        help="Le modèle raisonne avant de répondre : plus lent, parfois plus juste.",
    )
    system_prompt = st.text_area("Prompt système", config.DEFAULT_SYSTEM_PROMPT, height=150)

    st.divider()
    if st.button("🗑️ Nouvelle conversation", use_container_width=True):
        history.reset()
        st.rerun()

    if len(history):
        st.download_button(
            "📄 Exporter en TXT", hist.export_txt(history, model),
            file_name="conversation.txt", mime="text/plain", use_container_width=True,
        )
        if st.button("💾 Sauvegarder (SQLite)", use_container_width=True):
            cid = hist.save_conversation(history, model)
            st.success(f"Conversation #{cid} sauvegardée.")

    saved = hist.list_conversations()
    if saved:
        with st.expander("📚 Conversations sauvegardées"):
            choice = st.selectbox(
                "Charger", saved,
                format_func=lambda c: f"#{c[0]} · {c[1]} ({c[3][:16]})",
            )
            if st.button("Charger cette conversation"):
                st.session_state.history = hist.load_conversation(choice[0])
                st.rerun()

    s = st.session_state.stats
    with st.expander("📊 Statistiques"):
        st.write(f"Requêtes : **{s['requests']}**")
        st.write(f"Caractères générés : **{s['chars']}**")
        if s["requests"]:
            st.write(f"Temps moyen : **{s['seconds'] / s['requests']:.1f} s**")

# ---------- Zone principale ----------
st.title("🤖 Assistant conversationnel")
st.caption(f"Modèle local via Ollama : `{model}`")

for m in history.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

if prompt := st.chat_input("Posez votre question…"):
    history.add("user", prompt)
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        start = time.time()
        try:
            answer = st.write_stream(
                llm.chat_stream(model, history.to_api_messages(system_prompt), temperature, think)
            )
        except llm.OllamaError as e:
            history.pop_last()  # on retire la question restée sans réponse
            st.error(f"❌ {e}")
        else:
            history.add("assistant", answer)
            s = st.session_state.stats
            s["requests"] += 1
            s["chars"] += len(answer)
            s["seconds"] += time.time() - start
            st.rerun()
