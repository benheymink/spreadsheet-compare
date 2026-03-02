import io
from datetime import datetime

import pandas as pd
import streamlit as st
try:
    from fast_levenshtein import levenshtein as levenshtein_distance

    LEVENSHTEIN_BACKEND = "fast-levenshtein"
except ImportError:
    from Levenshtein import distance as levenshtein_distance

    LEVENSHTEIN_BACKEND = "python-Levenshtein"

st.set_page_config(page_title="Spreadsheet Comparator", layout="wide")

st.title("Spreadsheet Comparator")
st.write(
    "Upload two spreadsheets, run a comparison, and download a generated workbook. "
    "Comparison rules are easy to extend once you share your exact logic."
)

SUPPORTED_EXTENSIONS = {"csv", "xlsx", "xlsm"}


def _extension(filename: str) -> str:
    return filename.rsplit(".", 1)[-1].lower() if "." in filename else ""


@st.cache_data(show_spinner=False)
def get_sheet_names(file_bytes: bytes, filename: str) -> list[str]:
    ext = _extension(filename)
    if ext == "csv":
        return ["CSV"]

    with pd.ExcelFile(io.BytesIO(file_bytes)) as workbook:
        return workbook.sheet_names


@st.cache_data(show_spinner=False)
def read_spreadsheet(file_bytes: bytes, filename: str, sheet_name: str | None) -> pd.DataFrame:
    ext = _extension(filename)
    if ext == "csv":
        return pd.read_csv(io.BytesIO(file_bytes))

    return pd.read_excel(io.BytesIO(file_bytes), sheet_name=sheet_name)


def normalize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.copy()
    cleaned.columns = [str(col).strip() for col in cleaned.columns]
    return cleaned


def _prepare_comparison_frames(
    df1: pd.DataFrame, df2: pd.DataFrame, key_columns: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    left = normalize_dataframe(df1)
    right = normalize_dataframe(df2)

    all_columns = sorted(set(left.columns).union(set(right.columns)))
    non_key_columns = [col for col in all_columns if col not in key_columns]

    for col in non_key_columns:
        if col not in left.columns:
            left[col] = pd.NA
        if col not in right.columns:
            right[col] = pd.NA

    left = left[key_columns + non_key_columns]
    right = right[key_columns + non_key_columns]
    return left, right, non_key_columns


def _build_summary(
    left: pd.DataFrame,
    right: pd.DataFrame,
    left_only: pd.DataFrame,
    right_only: pd.DataFrame,
    differing_rows: pd.DataFrame,
    matching_rows: pd.DataFrame,
    matching_mode: str,
    fuzzy_relaxation: int | None,
    fuzzy_backend: str | None,
) -> pd.DataFrame:
    metrics = [
        "Matching mode",
        "Rows in file 1",
        "Rows in file 2",
        "Rows only in file 1",
        "Rows only in file 2",
        "Rows with differences",
        "Rows matching",
    ]
    values = [
        matching_mode,
        len(left),
        len(right),
        len(left_only),
        len(right_only),
        len(differing_rows),
        len(matching_rows),
    ]
    if fuzzy_relaxation is not None:
        metrics.append("Fuzzy relaxation (0 strict, 10 relaxed)")
        values.append(fuzzy_relaxation)
    if fuzzy_backend is not None:
        metrics.append("Levenshtein backend")
        values.append(fuzzy_backend)

    return pd.DataFrame({"Metric": metrics, "Value": values})


def _compare_exact(
    df1: pd.DataFrame,
    df2: pd.DataFrame,
    key_columns: list[str],
) -> dict[str, object]:
    left = normalize_dataframe(df1)
    right = normalize_dataframe(df2)

    used_key_columns = key_columns.copy()
    if not used_key_columns:
        # Fallback mode: compare row 1 vs row 1, row 2 vs row 2, etc.
        left.insert(0, "_row_number", range(1, len(left) + 1))
        right.insert(0, "_row_number", range(1, len(right) + 1))
        used_key_columns = ["_row_number"]

    left, right, non_key_columns = _prepare_comparison_frames(left, right, used_key_columns)

    merged = left.merge(
        right,
        on=used_key_columns,
        how="outer",
        suffixes=("_file1", "_file2"),
        indicator=True,
    )

    left_only = merged.loc[
        merged["_merge"] == "left_only",
        used_key_columns + [f"{col}_file1" for col in non_key_columns],
    ].rename(columns={f"{col}_file1": col for col in non_key_columns})

    right_only = merged.loc[
        merged["_merge"] == "right_only",
        used_key_columns + [f"{col}_file2" for col in non_key_columns],
    ].rename(columns={f"{col}_file2": col for col in non_key_columns})

    both = merged.loc[merged["_merge"] == "both"].copy()

    if non_key_columns:
        differences = []
        for col in non_key_columns:
            left_col = both[f"{col}_file1"]
            right_col = both[f"{col}_file2"]
            equal_mask = left_col.eq(right_col) | (left_col.isna() & right_col.isna())
            differences.append(~equal_mask)
        row_diff_mask = pd.concat(differences, axis=1).any(axis=1)
    else:
        row_diff_mask = pd.Series(False, index=both.index)

    differing_rows = both.loc[
        row_diff_mask,
        used_key_columns
        + [
            merged_col
            for col in non_key_columns
            for merged_col in (f"{col}_file1", f"{col}_file2")
        ],
    ]

    matching_rows = both.loc[
        ~row_diff_mask,
        used_key_columns + [f"{col}_file1" for col in non_key_columns],
    ].rename(columns={f"{col}_file1": col for col in non_key_columns})

    summary = _build_summary(
        left=left,
        right=right,
        left_only=left_only,
        right_only=right_only,
        differing_rows=differing_rows,
        matching_rows=matching_rows,
        matching_mode="Exact",
        fuzzy_relaxation=None,
        fuzzy_backend=None,
    )

    return {
        "summary": summary,
        "left_only": left_only,
        "right_only": right_only,
        "differing_rows": differing_rows,
        "matching_rows": matching_rows,
        "used_key_columns": used_key_columns,
        "matching_mode": "Exact",
        "fuzzy_relaxation": None,
        "levenshtein_backend": None,
    }


def _combined_key_text(df: pd.DataFrame, key_columns: list[str]) -> pd.Series:
    return df[key_columns].fillna("").astype(str).apply(
        lambda row: " | ".join(part.strip().casefold() for part in row),
        axis=1,
    )


def _allowed_distance(key1: str, key2: str, fuzzy_relaxation: int) -> int:
    max_len = max(len(key1), len(key2))
    return round(max_len * (fuzzy_relaxation / 10))


def _compare_fuzzy(
    df1: pd.DataFrame,
    df2: pd.DataFrame,
    key_columns: list[str],
    fuzzy_relaxation: int,
) -> dict[str, object]:
    if not key_columns:
        raise ValueError("Fuzzy matching requires at least one key column.")

    left, right, non_key_columns = _prepare_comparison_frames(df1, df2, key_columns)
    left = left.reset_index(drop=True)
    right = right.reset_index(drop=True)

    left_keys = _combined_key_text(left, key_columns)
    right_keys = _combined_key_text(right, key_columns)

    remaining_right = set(right.index.tolist())
    matches: list[tuple[int, int, int, float]] = []

    for left_idx, left_key in left_keys.items():
        if not remaining_right:
            break

        best_right_idx = None
        best_distance = None

        for right_idx in remaining_right:
            distance = levenshtein_distance(left_key, right_keys[right_idx])
            if best_distance is None or distance < best_distance:
                best_distance = distance
                best_right_idx = right_idx

        if best_right_idx is None or best_distance is None:
            continue

        right_key = right_keys[best_right_idx]
        if best_distance <= _allowed_distance(left_key, right_key, fuzzy_relaxation):
            max_len = max(len(left_key), len(right_key), 1)
            similarity_pct = round((1 - (best_distance / max_len)) * 100, 2)
            matches.append((left_idx, best_right_idx, best_distance, similarity_pct))
            remaining_right.remove(best_right_idx)

    matched_left_indices = [match[0] for match in matches]
    matched_right_indices = [match[1] for match in matches]
    matched_distances = [match[2] for match in matches]
    matched_scores = [match[3] for match in matches]

    left_only = left.loc[~left.index.isin(matched_left_indices), key_columns + non_key_columns].copy()
    right_only = right.loc[~right.index.isin(matched_right_indices), key_columns + non_key_columns].copy()

    matched_left = left.loc[matched_left_indices, key_columns + non_key_columns].reset_index(drop=True)
    matched_right = right.loc[matched_right_indices, key_columns + non_key_columns].reset_index(drop=True)

    comparison_columns = (
        key_columns
        + [f"{col}_file2" for col in key_columns]
        + [merged_col for col in non_key_columns for merged_col in (f"{col}_file1", f"{col}_file2")]
        + ["_match_distance", "_match_similarity_pct"]
    )
    both = pd.DataFrame(columns=comparison_columns)

    if not matched_left.empty:
        for col in key_columns:
            both[col] = matched_left[col]
            both[f"{col}_file2"] = matched_right[col]

        for col in non_key_columns:
            both[f"{col}_file1"] = matched_left[col]
            both[f"{col}_file2"] = matched_right[col]

        both["_match_distance"] = matched_distances
        both["_match_similarity_pct"] = matched_scores

        differences = []
        for col in key_columns:
            left_col = matched_left[col]
            right_col = matched_right[col]
            equal_mask = left_col.eq(right_col) | (left_col.isna() & right_col.isna())
            differences.append(~equal_mask)

        for col in non_key_columns:
            left_col = matched_left[col]
            right_col = matched_right[col]
            equal_mask = left_col.eq(right_col) | (left_col.isna() & right_col.isna())
            differences.append(~equal_mask)

        row_diff_mask = pd.concat(differences, axis=1).any(axis=1)
    else:
        row_diff_mask = pd.Series(dtype=bool)

    differing_rows = both.loc[
        row_diff_mask,
        key_columns
        + [f"{col}_file2" for col in key_columns]
        + [merged_col for col in non_key_columns for merged_col in (f"{col}_file1", f"{col}_file2")]
        + ["_match_distance", "_match_similarity_pct"],
    ]

    matching_rows = matched_left.loc[~row_diff_mask, key_columns + non_key_columns].copy()
    if not matching_rows.empty:
        matching_rows["_match_distance"] = pd.Series(matched_distances).loc[~row_diff_mask].values
        matching_rows["_match_similarity_pct"] = pd.Series(matched_scores).loc[~row_diff_mask].values

    summary = _build_summary(
        left=left,
        right=right,
        left_only=left_only,
        right_only=right_only,
        differing_rows=differing_rows,
        matching_rows=matching_rows,
        matching_mode="Fuzzy Matching",
        fuzzy_relaxation=fuzzy_relaxation,
        fuzzy_backend=LEVENSHTEIN_BACKEND,
    )

    return {
        "summary": summary,
        "left_only": left_only,
        "right_only": right_only,
        "differing_rows": differing_rows,
        "matching_rows": matching_rows,
        "used_key_columns": key_columns,
        "matching_mode": "Fuzzy Matching",
        "fuzzy_relaxation": fuzzy_relaxation,
        "levenshtein_backend": LEVENSHTEIN_BACKEND,
    }


def compare_dataframes(
    df1: pd.DataFrame,
    df2: pd.DataFrame,
    key_columns: list[str],
    matching_mode: str,
    fuzzy_relaxation: int,
) -> dict[str, object]:
    if matching_mode == "Fuzzy Matching":
        return _compare_fuzzy(
            df1=df1,
            df2=df2,
            key_columns=key_columns,
            fuzzy_relaxation=fuzzy_relaxation,
        )
    return _compare_exact(df1=df1, df2=df2, key_columns=key_columns)


def build_output_workbook(results: dict[str, object]) -> bytes:
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        results["summary"].to_excel(writer, sheet_name="Summary", index=False)
        results["left_only"].to_excel(writer, sheet_name="Only_in_File_1", index=False)
        results["right_only"].to_excel(writer, sheet_name="Only_in_File_2", index=False)
        results["differing_rows"].to_excel(writer, sheet_name="Differences", index=False)
        results["matching_rows"].to_excel(writer, sheet_name="Matches", index=False)

    output.seek(0)
    return output.getvalue()


col1, col2 = st.columns(2)
with col1:
    file1 = st.file_uploader("Upload file 1", type=sorted(SUPPORTED_EXTENSIONS), key="file1")
with col2:
    file2 = st.file_uploader("Upload file 2", type=sorted(SUPPORTED_EXTENSIONS), key="file2")

if "comparison_results" not in st.session_state:
    st.session_state.comparison_results = None
    st.session_state.output_bytes = None
    st.session_state.output_name = None

if file1 and file2:
    ext1 = _extension(file1.name)
    ext2 = _extension(file2.name)

    if ext1 not in SUPPORTED_EXTENSIONS or ext2 not in SUPPORTED_EXTENSIONS:
        st.error("Unsupported file type. Please use CSV, XLSX, or XLSM files.")
        st.stop()

    file1_bytes = file1.getvalue()
    file2_bytes = file2.getvalue()

    try:
        file1_sheets = get_sheet_names(file1_bytes, file1.name)
        file2_sheets = get_sheet_names(file2_bytes, file2.name)
    except Exception as exc:
        st.error(f"Unable to read one of the files: {exc}")
        st.stop()

    sheet_col1, sheet_col2 = st.columns(2)
    with sheet_col1:
        sheet1 = st.selectbox(
            "Sheet in file 1",
            options=file1_sheets,
            disabled=len(file1_sheets) == 1,
            help="CSV files have one implicit sheet.",
        )
    with sheet_col2:
        sheet2 = st.selectbox(
            "Sheet in file 2",
            options=file2_sheets,
            disabled=len(file2_sheets) == 1,
            help="CSV files have one implicit sheet.",
        )

    try:
        df1 = read_spreadsheet(file1_bytes, file1.name, None if ext1 == "csv" else sheet1)
        df2 = read_spreadsheet(file2_bytes, file2.name, None if ext2 == "csv" else sheet2)
    except Exception as exc:
        st.error(f"Unable to parse sheet data: {exc}")
        st.stop()

    st.caption(
        f"File 1: {len(df1):,} rows, {len(df1.columns)} columns | "
        f"File 2: {len(df2):,} rows, {len(df2.columns)} columns"
    )

    common_columns = sorted(set(map(str, df1.columns)).intersection(set(map(str, df2.columns))))
    key_columns = st.multiselect(
        "Key columns (used to match rows across files)",
        options=common_columns,
        help="Leave blank only for Exact mode (row-order fallback). Fuzzy mode requires key columns.",
    )

    matching_mode = st.radio(
        "Matching mode",
        options=["Exact", "Fuzzy Matching"],
        horizontal=True,
    )
    fuzzy_relaxation = 0
    if matching_mode == "Fuzzy Matching":
        slider_col, _ = st.columns([1, 4])
        with slider_col:
            fuzzy_relaxation = st.slider(
                "Fuzzy matching looseness",
                min_value=0,
                max_value=10,
                value=3,
                step=1,
                help="0 = strict (exact match), 10 = most relaxed.",
            )

    run_compare = st.button("Run comparison", type="primary")

    if run_compare:
        if matching_mode == "Fuzzy Matching" and not key_columns:
            st.error("Select at least one key column for fuzzy matching.")
            st.stop()

        with st.spinner("Comparing spreadsheets..."):
            results = compare_dataframes(
                df1=df1,
                df2=df2,
                key_columns=key_columns,
                matching_mode=matching_mode,
                fuzzy_relaxation=fuzzy_relaxation,
            )
            output_bytes = build_output_workbook(results)

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_name = f"comparison_result_{ts}.xlsx"

        st.session_state.comparison_results = results
        st.session_state.output_bytes = output_bytes
        st.session_state.output_name = output_name

if st.session_state.comparison_results is not None:
    results = st.session_state.comparison_results

    st.success("Comparison complete.")
    st.write(f"Matching mode: `{results['matching_mode']}`")
    if results["matching_mode"] == "Fuzzy Matching":
        st.write(f"Fuzzy relaxation: `{results['fuzzy_relaxation']}`")
        st.write(f"Levenshtein backend: `{results['levenshtein_backend']}`")
    st.write(f"Comparison keys used: `{', '.join(results['used_key_columns'])}`")

    st.download_button(
        "Download comparison workbook",
        data=st.session_state.output_bytes,
        file_name=st.session_state.output_name,
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )

    st.subheader("Results preview")
    st.dataframe(results["summary"], use_container_width=True)

    tab1, tab2, tab3, tab4 = st.tabs(
        ["Rows only in file 1", "Rows only in file 2", "Differences", "Matches"]
    )

    with tab1:
        st.dataframe(results["left_only"], use_container_width=True)

    with tab2:
        st.dataframe(results["right_only"], use_container_width=True)

    with tab3:
        st.dataframe(results["differing_rows"], use_container_width=True)

    with tab4:
        st.dataframe(results["matching_rows"], use_container_width=True)
else:
    st.info("Upload both files to begin.")
