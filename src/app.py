"""
Applicazione Web Gradio per Sentiment Analysis.

Fornisce un'interfaccia web per analizzare il sentiment di testi
provenienti da social media, con supporto per analisi singola e batch.
"""

import gradio as gr
import pandas as pd
import matplotlib.pyplot as plt
import io
import base64

# Importa il nostro modulo di sentiment analysis
from sentiment_analysis import SentimentAnalyzer

# Inizializza l'analizzatore (il modello viene caricato una sola volta)
analyzer = SentimentAnalyzer()


def analyze_single(text: str) -> str:
    """Analizza un singolo testo e restituisce il risultato formattato."""
    if not text.strip():
        return "⚠️ Inserisci un testo da analizzare."

    result = analyzer.analyze(text)
    label = result["label"]
    score = result["score"]

    # Emoji in base al sentiment
    emoji_map = {"positive": "😊", "negative": "😡", "neutral": "😐"}
    emoji = emoji_map.get(label, "❓")

    return f"""
### Risultato dell'Analisi

{emoji} **Sentiment: {label.upper()}**

📊 **Confidenza: {score:.2%}**

---
*Testo analizzato: "{text}"*
"""


def analyze_csv(file) -> tuple:
    """
    Analizza un file CSV e restituisce i risultati come DataFrame
    e un grafico della distribuzione.
    """
    if file is None:
        return None, "⚠️ Carica un file CSV."

    # Legge il file CSV
    df = pd.read_csv(file.name)

    if "text" not in df.columns:
        return None, "❌ Il file CSV deve contenere una colonna 'text'."

    # Limita a 100 righe per velocità nella demo
    df = df.head(100)

    # Analizza i testi
    results = analyzer.analyze_batch(df["text"].tolist())
    df["sentiment"] = [r["label"] for r in results]
    df["confidence"] = [r["score"] for r in results]

    # Crea il grafico a torta della distribuzione
    fig, ax = plt.subplots(figsize=(6, 4))
    counts = df["sentiment"].value_counts()
    colors = {"positive": "#4CAF50", "negative": "#f44336", "neutral": "#FFC107"}
    pie_colors = [colors.get(label, "#999") for label in counts.index]
    ax.pie(counts.values, labels=counts.index, colors=pie_colors,
           autopct="%1.1f%%", startangle=90)
    ax.set_title("Distribuzione del Sentiment")
    plt.tight_layout()

    return df[["text", "sentiment", "confidence"]], fig


# ----- Costruzione dell'interfaccia Gradio -----
with gr.Blocks(
    title="Sentiment Analysis - Monitoraggio Reputazione Online",
    theme=gr.themes.Soft()
) as demo:
    

    gr.Markdown("""
    # 🔍 Sentiment Analysis per il Monitoraggio della Reputazione Online
    
    Analizza il sentiment di testi provenienti dai social media utilizzando 
    il modello **cardiffnlp/twitter-roberta-base-sentiment-latest**.
    
    Classifica i testi in: **😊 Positivo**, **😐 Neutro**, **😡 Negativo**
    """)

    with gr.Tabs():
        # --- Tab 1: Analisi Singola ---
        with gr.TabItem("📝 Analisi Singola"):
            gr.Markdown("Inserisci un testo per analizzarne il sentiment.")
            
            text_input = gr.Textbox(
                label="Testo da analizzare",
                placeholder="Es: I love this product, it's amazing!",
                lines=3
            )
            analyze_btn = gr.Button("🔍 Analizza", variant="primary")
            result_output = gr.Markdown(label="Risultato")

            analyze_btn.click(
                fn=analyze_single,
                inputs=text_input,
                outputs=result_output
            )

        # --- Tab 2: Analisi Batch (CSV) ---
        with gr.TabItem("📊 Analisi Batch (CSV)"):
            gr.Markdown("""
            Carica un file CSV con una colonna **'text'** per analizzare 
            più testi contemporaneamente (max 100 righe nella demo).
            """)
            
            file_input = gr.File(label="Carica file CSV", file_types=[".csv"])
            batch_btn = gr.Button("📊 Analizza Dataset", variant="primary")
            
            results_table = gr.Dataframe(label="Risultati")
            results_plot = gr.Plot(label="Distribuzione Sentiment")

            batch_btn.click(
                fn=analyze_csv,
                inputs=file_input,
                outputs=[results_table, results_plot]
            )

# Avvia l'applicazione
if __name__ == "__main__":
    demo.launch()