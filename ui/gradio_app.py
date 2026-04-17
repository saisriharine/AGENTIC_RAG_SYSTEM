# ui/gradio_app.py
"""Gradio chat interface for the Agentic RAG system."""

import os
import shutil
import gradio as gr

from config import GRADIO_PORT, DATA_UPLOADS_DIR
from ingestion.indexer import index_document, list_ingested_files, delete_document
from core.graph import run_query


# ── Conversation state ──
conversation_history = []
conversation_summary = ""


def handle_upload(files):
    """Ingest uploaded files into the vector store."""
    if not files:
        return "No files selected.", gr.update(choices=list_ingested_files())

    os.makedirs(DATA_UPLOADS_DIR, exist_ok=True)
    results = []

    for file in files:
        filename = os.path.basename(file.name)
        dest = os.path.join(DATA_UPLOADS_DIR, filename)
        shutil.copy(file.name, dest)

        try:
            result = index_document(dest)
            results.append(
                f"{filename}: {result['num_children']} chunks "
                f"({result['num_parents']} parents)"
            )
        except Exception as e:
            results.append(f"{filename}: Error — {str(e)}")

    status = "\n".join(results)
    return status, gr.update(choices=list_ingested_files())


def handle_delete(file_to_delete):
    """Remove a file from the index."""
    if not file_to_delete:
        return "No file selected.", gr.update(choices=list_ingested_files())
    try:
        delete_document(file_to_delete)
        return f"Deleted {file_to_delete}", gr.update(choices=list_ingested_files())
    except Exception as e:
        return f"Error: {str(e)}", gr.update(choices=list_ingested_files())


def handle_chat(user_message, history, show_trace):
    """Process a chat message through the agentic RAG pipeline.
    Uses generator to show user message immediately before processing."""
    global conversation_summary

    if not user_message or not user_message.strip():
        yield history, ""
        return

    # Build conversation summary from recent history
    summary_parts = []
    for msg in (history or []):
        role = msg.get("role", "")
        content = msg.get("content", "")
        if role == "user":
            summary_parts.append(f"User: {content[:100]}")
        elif role == "assistant":
            summary_parts.append(f"Assistant: {content[:100]}")
    conversation_summary = " | ".join(summary_parts[-6:])

    # Show user message immediately + "thinking" indicator
    history = history or []
    history.append({"role": "user", "content": user_message})
    history.append({"role": "assistant", "content": "Searching documents and generating answer..."})
    yield history, ""

    # Run query through the agentic pipeline
    try:
        result = run_query(user_message, conversation_summary)
        answer = result.get("final_answer", "No answer generated.")
        trace = result.get("trace", [])

        if show_trace and trace:
            trace_text = "\n\n---\n**Agent Trace:**\n"
            for step in trace:
                keys = ", ".join(step["keys_updated"])
                trace_text += f"- `{step['node']}` → updated: {keys}\n"
            answer += trace_text

    except Exception as e:
        answer = f"Error processing query: {str(e)}"

    # Replace the "thinking" message with real answer
    history[-1] = {"role": "assistant", "content": answer}
    yield history, ""


def clear_chat():
    """Reset the conversation."""
    global conversation_summary
    conversation_summary = ""
    return [], ""


def build_ui():
    """Build the Gradio Blocks interface."""

    theme = gr.themes.Default(
        primary_hue=gr.themes.colors.blue,
        neutral_hue=gr.themes.colors.slate,
        font=gr.themes.GoogleFont("Inter"),
        font_mono=gr.themes.GoogleFont("IBM Plex Mono"),
    )

    custom_css = """
    /* ── Reset & base (Dark Theme) ── */
    .gradio-container {
        max-width: 1300px !important;
        margin: 0 auto !important;
        background: #0F1117 !important;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
    }

    /* ── Header ── */
    .app-header {
        text-align: center;
        padding: 28px 0 4px 0;
    }
    .app-header h1 {
        font-size: 30px !important;
        font-weight: 800 !important;
        color: #E2E8F0 !important;
        letter-spacing: -0.8px;
    }
    .app-subtitle {
        text-align: center;
        margin-bottom: 24px !important;
    }
    .app-subtitle p {
        color: #94A3B8 !important;
        font-size: 15px !important;
    }

    /* ── Panel cards ── */
    .left-panel, .chat-panel {
        background: #1A1D27 !important;
        border: 1px solid #2D3348 !important;
        border-radius: 16px !important;
        padding: 24px !important;
        box-shadow: 0 2px 8px rgba(0,0,0,0.3) !important;
    }

    /* ── Section headings ── */
    .section-label p {
        font-size: 11px !important;
        font-weight: 700 !important;
        color: #7C85A6 !important;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-bottom: 10px !important;
        padding-bottom: 6px !important;
        border-bottom: 2px solid #2D3348;
    }

    /* ── File upload ── */
    .upload-area {
        border: 2px dashed #3D4463 !important;
        border-radius: 12px !important;
        background: #141721 !important;
        transition: all 0.2s ease;
    }
    .upload-area:hover {
        border-color: #3B82F6 !important;
        background: #1B2138 !important;
    }

    /* ── Status textbox ── */
    .status-area textarea {
        font-family: 'IBM Plex Mono', monospace !important;
        font-size: 12.5px !important;
        color: #CBD5E1 !important;
        background: #141721 !important;
        border: 1px solid #2D3348 !important;
        border-radius: 8px !important;
        line-height: 1.5 !important;
    }

    /* ── Dropdown ── */
    .doc-dropdown input, .doc-dropdown select {
        font-size: 13.5px !important;
        color: #E2E8F0 !important;
        background: #141721 !important;
        border: 1px solid #2D3348 !important;
        border-radius: 8px !important;
    }

    /* ── Buttons ── */
    button.primary {
        background: #3B82F6 !important;
        color: #FFFFFF !important;
        font-weight: 600 !important;
        font-size: 14px !important;
        border-radius: 10px !important;
        border: none !important;
        padding: 10px 20px !important;
        transition: background 0.15s ease !important;
    }
    button.primary:hover {
        background: #2563EB !important;
    }
    button.secondary {
        background: #1A1D27 !important;
        color: #94A3B8 !important;
        font-weight: 500 !important;
        font-size: 13.5px !important;
        border-radius: 10px !important;
        border: 1px solid #3D4463 !important;
        padding: 8px 16px !important;
        transition: all 0.15s ease !important;
    }
    button.secondary:hover {
        background: #232738 !important;
        border-color: #5B6488 !important;
    }

    /* ── Chat input — VISIBLE TEXT FIX ── */
    .chat-input textarea {
        font-size: 15px !important;
        font-family: 'Inter', sans-serif !important;
        color: #E2E8F0 !important;
        background: #141721 !important;
        border: 2px solid #2D3348 !important;
        border-radius: 12px !important;
        padding: 12px 16px !important;
        line-height: 1.5 !important;
        caret-color: #3B82F6 !important;
    }
    .chat-input textarea::placeholder {
        color: #5B6488 !important;
        font-size: 14.5px !important;
    }
    .chat-input textarea:focus {
        border-color: #3B82F6 !important;
        box-shadow: 0 0 0 3px rgba(59,130,246,0.2) !important;
        outline: none !important;
        color: #E2E8F0 !important;
        background: #141721 !important;
    }

    /* ── Chatbot bubbles ── */
    .chatbot .message-wrap {
        padding: 4px 0 !important;
    }
    .chatbot .message {
        font-size: 14.5px !important;
        line-height: 1.65 !important;
        border-radius: 12px !important;
        padding: 14px 18px !important;
    }
    /* User messages: blue */
    .chatbot .user .message-bubble-border {
        background: #3B82F6 !important;
        border: none !important;
    }
    .chatbot .user .message-bubble-border .message {
        color: #FFFFFF !important;
        background: transparent !important;
    }
    /* Bot messages: dark card */
    .chatbot .bot .message-bubble-border {
        background: #232738 !important;
        border: 1px solid #2D3348 !important;
    }
    .chatbot .bot .message-bubble-border .message {
        color: #CBD5E1 !important;
        background: transparent !important;
    }

    /* ── Checkbox ── */
    .trace-check label span {
        font-size: 13.5px !important;
        color: #7C85A6 !important;
        font-weight: 500 !important;
    }
    .trace-check input[type="checkbox"] {
        accent-color: #3B82F6 !important;
    }

    /* ── Global dark overrides for Gradio internals ── */
    .gradio-container .block {
        background: transparent !important;
        border-color: #2D3348 !important;
    }
    .gradio-container label, .gradio-container .label-wrap span {
        color: #94A3B8 !important;
    }
    .gradio-container .chatbot {
        background: #141721 !important;
        border: 1px solid #2D3348 !important;
        border-radius: 12px !important;
    }

    /* ── Scrollbar ── */
    ::-webkit-scrollbar { width: 6px; }
    ::-webkit-scrollbar-track { background: #0F1117; }
    ::-webkit-scrollbar-thumb {
        background: #3D4463;
        border-radius: 3px;
    }
    ::-webkit-scrollbar-thumb:hover { background: #5B6488; }
    """

    with gr.Blocks(
        theme=theme,
        title="Agentic RAG",
        css=custom_css,
    ) as app:

        gr.Markdown("# Agentic RAG", elem_classes="app-header")
        gr.Markdown(
            "Upload documents and ask questions. Answers are grounded in your files.",
            elem_classes="app-subtitle",
        )

        with gr.Row(equal_height=False):
            # ── Left panel ──
            with gr.Column(scale=2, elem_classes="left-panel"):
                gr.Markdown("DOCUMENTS", elem_classes="section-label")
                file_upload = gr.File(
                    file_count="multiple",
                    file_types=[".pdf", ".docx", ".pptx", ".xlsx", ".txt"],
                    label="Drop files here or click to browse",
                    elem_classes="upload-area",
                )
                upload_btn = gr.Button("Add Documents", variant="primary")
                upload_status = gr.Textbox(
                    label="Ingestion Log",
                    interactive=False,
                    lines=3,
                    elem_classes="status-area",
                )

                gr.Markdown("MANAGE", elem_classes="section-label")
                doc_list = gr.Dropdown(
                    choices=list_ingested_files(),
                    label="Ingested files",
                    interactive=True,
                    elem_classes="doc-dropdown",
                )
                delete_btn = gr.Button("Remove Selected", variant="secondary")

                gr.Markdown("SETTINGS", elem_classes="section-label")
                show_trace = gr.Checkbox(
                    label="Show Agent Trace",
                    value=False,
                    elem_classes="trace-check",
                )

            # ── Right panel ──
            with gr.Column(scale=3, elem_classes="chat-panel"):
                gr.Markdown("CHAT", elem_classes="section-label")
                chatbot = gr.Chatbot(
                    height=500,
                    type="messages",
                    show_label=False,
                    avatar_images=(None, None),
                )

                with gr.Row():
                    user_input = gr.Textbox(
                        placeholder="Ask a question about your documents...",
                        label="",
                        scale=5,
                        show_label=False,
                        elem_classes="chat-input",
                        lines=1,
                        max_lines=4,
                    )
                    send_btn = gr.Button("Ask", variant="primary", scale=1, min_width=80)

                clear_btn = gr.Button("Clear Chat", variant="secondary")

        # ── Wire up events ──
        upload_btn.click(
            handle_upload,
            inputs=[file_upload],
            outputs=[upload_status, doc_list],
        )

        delete_btn.click(
            handle_delete,
            inputs=[doc_list],
            outputs=[upload_status, doc_list],
        )

        send_btn.click(
            handle_chat,
            inputs=[user_input, chatbot, show_trace],
            outputs=[chatbot, user_input],
        )

        user_input.submit(
            handle_chat,
            inputs=[user_input, chatbot, show_trace],
            outputs=[chatbot, user_input],
        )

        clear_btn.click(
            clear_chat,
            outputs=[chatbot, user_input],
        )

    return app


def main():
    """Launch the Gradio UI."""
    app = build_ui()
    app.launch(server_port=GRADIO_PORT, share=False)


if __name__ == "__main__":
    main()