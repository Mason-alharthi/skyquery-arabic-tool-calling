import json
from pathlib import Path

import pandas as pd
import streamlit as st

from agent import SkyQueryAgent

REPO = Path(__file__).resolve().parent.parent

IMAGES_CSV = REPO / "data" / "images.csv"

# ضع الصور هنا إذا تم تنزيلها محلياً
IMAGES_DIR = REPO / "images"


@st.cache_resource
def load_agent():
    return SkyQueryAgent(
        model_path=REPO / "models" / "SkyQuery-Qwen3-1.7B-Q4_K_M.gguf"
    )


@st.cache_data
def load_images_df():
    return pd.read_csv(IMAGES_CSV)


def image_path_from_id(image_id):
    df = load_images_df()

    row = df[df["image_id"] == image_id]

    if row.empty:
        return None

    filename = row.iloc[0]["filename"]

    path = IMAGES_DIR / filename

    if not path.exists():
        return None

    return path


st.set_page_config(
    page_title="SkyQuery",
    layout="wide",
)

# RTL للعربية
st.markdown(
    """
    <style>
    html, body, [class*="css"] {
        direction: rtl;
        text-align: right;
    }

    textarea {
        direction: rtl !important;
        text-align: right !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("SkyQuery")

st.caption(
    "Arabic Tool-Calling Assistant"
)

agent = load_agent()

query = st.text_area(
    "اكتب سؤالك",
    height=120,
)

run = st.button(
    "إرسال",
    type="primary",
)

if run:

    query = (query or "").strip()

    if not query:
        st.stop()

    with st.spinner("جارٍ التنفيذ ..."):
        try:
            result = agent.ask(query)
        except Exception as e:
            st.exception(e)
            st.stop()

    if result.get("error_type") == "input_too_long":
        st.error(result["answer"])
        st.stop()

    st.subheader("الإجابة")

    st.write(
        result["answer"]
    )

    if result.get("tool_call"):

        st.subheader("Tool Call")

        st.json(
            result["tool_call"],
            expanded=True,
        )

    tool_result = result.get(
        "tool_result"
    )

    if tool_result:

        if (
            isinstance(tool_result, dict)
            and "rows" in tool_result
        ):

            rows = tool_result["rows"]

            if rows:

                st.subheader(
                    "Evidence Rows"
                )

                st.dataframe(
                    pd.DataFrame(rows),
                    use_container_width=True,
                )

        tool_call = result.get(
            "tool_call"
        )

        if (
            tool_call
            and tool_call["name"]
            == "get_image_detections"
        ):

            image_id = (
                tool_call["arguments"]
                .get("image_id")
            )

            path = image_path_from_id(
                image_id
            )

            if path is not None:

                st.subheader(
                    "الصورة"
                )

                st.image(
                    str(path),
                    caption=image_id,
                    use_container_width=True,
                )

            else:

                st.info(
                    "ملف الصورة غير موجود محليًا."
                )

    st.subheader("Debug")

    st.write(
        f"Attempts: {result.get('attempts')}"
    )