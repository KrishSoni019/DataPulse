from pathlib import Path
import hashlib
import sys

import streamlit as st

# Allow the app to run directly from the repository without packaging/installing DataPulse.
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from datapulse.ingestion import (  # noqa: E402
    DatasetReadError,
    iter_dataset_chunks,
    load_preview,
    save_uploaded_file,
)


st.set_page_config(
    page_title="DataPulse | Dataset Quality Platform",
    page_icon="📊",
    layout="wide",
)

st.title("DataPulse")
st.caption("Dataset Quality & Preparation Platform")
st.write(
    "Upload a tabular dataset to begin. DataPulse will preserve the original file "
    "and let you inspect a preview before we add profiling and quality checks."
)

uploaded_file = st.file_uploader(
    "Upload a dataset",
    type=["csv", "json", "jsonl", "ndjson"],
    help="CSV and JSON Lines are recommended. Regular JSON arrays are also supported for smaller files.",
)

if uploaded_file is not None:
    try:
        file_content = uploaded_file.getvalue()
        upload_signature = hashlib.sha256(file_content).hexdigest()

        # Streamlit reruns the script after interactions. Reuse the same saved
        # upload instead of creating a new raw copy on every rerun.
        if st.session_state.get("upload_signature") != upload_signature:
            saved_path = save_uploaded_file(uploaded_file.name, file_content)
            st.session_state["upload_signature"] = upload_signature
            st.session_state["saved_upload_path"] = str(saved_path)
        else:
            saved_path = Path(st.session_state["saved_upload_path"])

        st.success(f"Original file saved safely as: {saved_path.name}")

        preview = load_preview(saved_path)
        st.subheader("Dataset preview")
        st.dataframe(preview, use_container_width=True, hide_index=True)

        with st.expander("Initial file details", expanded=True):
            col1, col2, col3 = st.columns(3)
            col1.metric("Preview rows", f"{len(preview):,}")
            col2.metric("Columns", f"{len(preview.columns):,}")
            col3.metric("File size", f"{len(file_content) / 1024:,.1f} KB")

        st.subheader("Reader check")
        if st.button("Read dataset in chunks", type="primary"):
            total_rows = 0
            chunk_count = 0
            for chunk in iter_dataset_chunks(saved_path, chunk_size=10_000):
                total_rows += len(chunk)
                chunk_count += 1

            st.success(
                f"Successfully read {total_rows:,} rows across {chunk_count:,} chunk(s)."
            )
    except DatasetReadError as exc:
        st.error(str(exc))
    except OSError as exc:
        st.error(f"File operation failed: {exc}")

st.divider()
st.caption("DataPulse · Milestone 1: safe upload, preview and chunked reading")
