import html
import math
import os

if __package__:
    from .config import default_config
    from .data import CLUSTER_CATEGORY_LABELS
    from .retrieval import ChromaBookRetriever, Recommendation
    from .sentiment import SENTIMENT_POLARITIES
else:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from book_recommender.config import default_config
    from book_recommender.data import CLUSTER_CATEGORY_LABELS
    from book_recommender.retrieval import ChromaBookRetriever, Recommendation
    from book_recommender.sentiment import SENTIMENT_POLARITIES


CSS = """
.bk-wrap{font-family:inherit}
.bk-hero{padding:28px 24px;border-radius:18px;color:#fff;margin-bottom:16px;
  background:linear-gradient(135deg,#4f46e5 0%,#7c3aed 50%,#db2777 100%)}
.bk-hero h1{margin:0 0 6px;font-size:28px;font-weight:800;color:#fff}
.bk-hero p{margin:0;opacity:.92;font-size:14px;color:#fff}
.bk-count{margin:6px 2px 12px;font-size:14px;opacity:.75}
.bk-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,350px),1fr));gap:16px}
.bk-card{position:relative;display:flex;gap:12px;padding:12px;border-radius:12px;
  border:1px solid var(--border-color-primary);background:var(--background-fill-secondary);
  transition:transform .18s ease,box-shadow .18s ease}
.bk-card:hover{transform:translateY(-3px);box-shadow:0 8px 20px rgba(0,0,0,.12);
  border-color:var(--color-accent)}
.bk-cover{position:relative;flex:0 0 90px;height:135px;border-radius:6px;overflow:hidden;
  display:flex;align-items:center;justify-content:center;
  background:linear-gradient(135deg,#6366f1,#ec4899);box-shadow:0 4px 10px rgba(0,0,0,.2)}
.bk-cover span{font-size:36px;font-weight:800;color:rgba(255,255,255,.95)}
.bk-cover img{position:absolute;inset:0;width:100%;height:100%;object-fit:cover}
.bk-rank{position:absolute;top:4px;left:4px;z-index:2;width:22px;height:22px;border-radius:50%;
  background:rgba(0,0,0,.72);color:#fff!important;font-size:11px!important;font-weight:700;
  display:flex;align-items:center;justify-content:center}
.bk-body{flex:1;min-width:0;display:flex;flex-direction:column;gap:6px}
.bk-title{font-size:15px;font-weight:700;line-height:1.3;margin:0;color:var(--body-text-color)}
.bk-author{font-size:12px;opacity:.75}
.bk-chips{display:flex;flex-wrap:wrap;gap:4px}
.bk-chip{font-size:10px;padding:3px 7px;border-radius:999px;font-weight:600;
  background:var(--background-fill-primary);border:1px solid var(--border-color-primary)}
.bk-polarity{color:#fff;border:none}
.bk-meta{font-size:11px;opacity:.75}
.bk-match{display:flex;align-items:center;gap:6px;font-size:11px}
.bk-bar{flex:1;height:5px;border-radius:99px;background:var(--border-color-primary);overflow:hidden}
.bk-bar>div{height:100%;border-radius:99px;background:linear-gradient(90deg,#22c55e,#16a34a)}
.bk-empty{text-align:center;padding:40px 16px;border:2px dashed var(--border-color-primary);
  border-radius:16px;opacity:.8}
.bk-empty .big{font-size:36px}
.bk-detail{padding:20px;border-radius:14px;border:1px solid var(--color-accent);
  background:var(--background-fill-primary);max-height:70vh;overflow-y:auto}
.bk-detail h2{font-size:20px;font-weight:800;margin:0 0 8px;color:var(--color-accent)}
.bk-detail-desc{font-size:14px;line-height:1.65;margin-top:12px;white-space:pre-line}
"""

EMPTY_DETAIL = (
    "<div class='bk-empty'>Sau khi tìm kiếm, chọn một cuốn sách để xem "
    "mô tả đầy đủ tại đây.</div>"
)


def _number(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _cover(item: Recommendation, rank: int) -> str:
    title = item.title.strip()
    initial = html.escape(title[:1].upper() or "?")
    image = ""
    thumbnail = str(item.thumbnail or "").strip()
    if thumbnail.lower().startswith(("https://", "http://")):
        image_url = html.escape(thumbnail, quote=True)
        image = (
            f'<img src="{image_url}" alt="" loading="lazy" '
            'referrerpolicy="no-referrer" '
            "onerror=\"this.style.display='none'\">"
        )
    return (
        f'<div class="bk-cover"><span class="bk-rank">{rank}</span>'
        f"<span>{initial}</span>{image}</div>"
    )


def _render_cards(hits: list[Recommendation]) -> str:
    if not hits:
        return (
            "<div class='bk-empty'><div class='big'>☹</div>"
            "<b>Không tìm thấy sách phù hợp với bộ lọc.</b></div>"
        )

    cards = []
    for rank, item in enumerate(hits, 1):
        polarity = html.escape(item.sentiment_polarity)
        polarity_color = (
            "#16a34a" if item.sentiment_polarity == "Positive" else "#dc2626"
        )
        category = html.escape(item.predicted_category)
        authors = html.escape(item.authors.replace(";", ", "))
        title = html.escape(item.title)
        rating = _number(item.average_rating)
        year = _number(item.published_year)
        metadata = []
        if year is not None:
            metadata.append(f"📅 {int(year)}")
        if rating is not None:
            metadata.append(f"⭐ {rating:.1f}")
        meta_html = (
            f'<div class="bk-meta">{" · ".join(metadata)}</div>'
            if metadata else ""
        )
        score = max(0.0, min(item.score, 1.0)) * 100
        compound = _number(item.sentiment_compound)
        compound_text = f"{compound:.3f}" if compound is not None else "n/a"
        cards.append(
            '<article class="bk-card">'
            f"{_cover(item, rank)}"
            '<div class="bk-body">'
            f'<h3 class="bk-title">{title}</h3>'
            f'<div class="bk-author">✍️ {authors}</div>'
            '<div class="bk-chips">'
            f'<span class="bk-chip bk-polarity" style="background:{polarity_color}">'
            f"{polarity} · VADER {compound_text}</span>"
            f'<span class="bk-chip">{category}</span>'
            "</div>"
            f"{meta_html}"
            '<div class="bk-match"><span>Độ khớp</span>'
            f'<div class="bk-bar"><div style="width:{score:.0f}%"></div></div>'
            f"<b>{score:.0f}%</b></div>"
            "</div></article>"
        )
    return (
        '<div class="bk-wrap">'
        f'<div class="bk-count">Tìm thấy <b>{len(hits)}</b> cuốn sách phù hợp</div>'
        f'<div class="bk-grid">{"".join(cards)}</div></div>'
    )


def _render_detail(item: Recommendation | None) -> str:
    if item is None:
        return EMPTY_DETAIL

    rating = _number(item.average_rating)
    year = _number(item.published_year)
    metadata = []
    if year is not None:
        metadata.append(f"Năm xuất bản: {int(year)}")
    if rating is not None:
        metadata.append(f"Đánh giá trung bình: {rating:.1f}/5")
    if item.cluster is not None:
        metadata.append(f"K-Means K=8 cluster: {item.cluster}")
    compound = _number(item.sentiment_compound)
    compound_text = f"{compound:.3f}" if compound is not None else "n/a"

    return (
        '<article class="bk-detail">'
        f"<h2>📖 {html.escape(item.title)}</h2>"
        f"<div><b>Tác giả:</b> {html.escape(item.authors.replace(';', ', '))}</div>"
        f"<div><b>Nhóm sách:</b> {html.escape(item.predicted_category)}</div>"
        f"<div><b>Polarity spherical K-Means:</b> "
        f"{html.escape(item.sentiment_polarity)}</div>"
        f"<div><b>Nhãn VADER lexicon:</b> "
        f"{html.escape(item.sentiment_lexicon_polarity)} "
        f"(compound {compound_text})</div>"
        f"<div class='bk-meta'>{html.escape(' · '.join(metadata))}</div>"
        f"<div class='bk-detail-desc'>{html.escape(item.description)}</div>"
        "</article>"
    )


def launch(config, host="127.0.0.1", port=7860):
    try:
        import gradio as gr
    except ImportError as exc:
        raise RuntimeError("Install the app extra: pip install -e '.[app]'") from exc

    retriever = ChromaBookRetriever.load(
        config.catalog_csv,
        config.vectorizer_joblib,
        config.matrix_npz,
        config.chroma_dir,
        config.chroma_svd_joblib,
    )
    category_choices = ["all"] + [
        label for label in CLUSTER_CATEGORY_LABELS
        if retriever.catalog["predicted_category"].eq(label).any()
    ]

    def recommend(query, k, category, sentiment_polarity):
        try:
            hits = retriever.recommend(
                query,
                k=int(k),
                cluster_categories=None if category == "all" else [category],
                sentiment_polarities=(
                    None if sentiment_polarity == "all" else [sentiment_polarity]
                ),
            )
        except ValueError as exc:
            error = (
                "<div class='bk-empty'><b>"
                f"{html.escape(str(exc))}</b></div>"
            )
            return error, gr.update(choices=[], value=None), [], EMPTY_DETAIL

        choices = [f"{index}. {item.title}" for index, item in enumerate(hits, 1)]
        selected = choices[0] if choices else None
        detail = _render_detail(hits[0]) if hits else EMPTY_DETAIL
        return (
            _render_cards(hits),
            gr.update(choices=choices, value=selected),
            hits,
            detail,
        )

    def show_selected_book(selected, hits):
        if not selected or not hits:
            return EMPTY_DETAIL
        try:
            index = int(selected.split(".", 1)[0]) - 1
        except ValueError:
            return EMPTY_DETAIL
        if index < 0 or index >= len(hits):
            return EMPTY_DETAIL
        return _render_detail(hits[index])

    with gr.Blocks(title="Revised Book Recommender") as demo:
        gr.HTML(
            "<div class='bk-hero'><h1>📚 Book Recommender</h1>"
            "<p>ChromaDB cosine search · Tìm theo ý tưởng, nhóm sách và polarity; "
            "chọn một kết quả để đọc mô tả đầy đủ.</p></div>"
        )
        gr.Markdown(
            "Bốn nhóm sách được ánh xạ từ K-Means K=8. Polarity là nhãn "
            "pseudo-label từ spherical K-Means được định hướng bằng VADER, "
            "không phải nhãn cảm xúc do con người xác nhận."
        )

        with gr.Row():
            with gr.Column(scale=1):
                query = gr.Textbox(
                    label="💡 Bạn muốn tìm kiếm điều gì?",
                    placeholder="Ví dụ: detective solving crimes in London...",
                    lines=2,
                )
                category = gr.Dropdown(
                    category_choices,
                    value="all",
                    label="🗂️ Nhóm sách từ K=8",
                )
                sentiment_polarity = gr.Dropdown(
                    ["all", *SENTIMENT_POLARITIES],
                    value="all",
                    label="😊 Polarity lexicon-supported",
                )
                k = gr.Slider(
                    1, 20, value=6, step=1, label="Số lượng gợi ý"
                )
                button = gr.Button("🚀 Gợi ý sách", variant="primary")

            with gr.Column(scale=2):
                output = gr.HTML()
                selector = gr.Dropdown(
                    choices=[],
                    label="🔎 Chọn sách để xem mô tả chi tiết",
                    interactive=True,
                )
                detail = gr.HTML(value=EMPTY_DETAIL)

        gr.Examples(
            examples=[
                ["detective solving crimes in London", "all", "all", 6],
                ["a hopeful story about friendship", "all", "Positive", 6],
                ["a dark and tragic story", "all", "Negative", 6],
            ],
            inputs=[query, category, sentiment_polarity, k],
            label="✨ Gợi ý nhanh",
        )

        results_state = gr.State([])
        search_inputs = [query, k, category, sentiment_polarity]
        search_outputs = [output, selector, results_state, detail]
        button.click(recommend, inputs=search_inputs, outputs=search_outputs)
        query.submit(recommend, inputs=search_inputs, outputs=search_outputs)
        selector.change(
            show_selected_book,
            inputs=[selector, results_state],
            outputs=detail,
        )

    demo.launch(
        server_name=host,
        server_port=port,
        theme=gr.themes.Soft(primary_hue="indigo"),
        css=CSS,
    )


if __name__ == "__main__":
    host = os.environ.get("BOOK_RECOMMENDER_HOST", "127.0.0.1")
    port = int(os.environ.get("BOOK_RECOMMENDER_PORT", "7860"))
    launch(default_config(), host=host, port=port)
