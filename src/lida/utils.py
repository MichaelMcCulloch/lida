import json
import logging
import sqlite3
from typing import Any, Dict, List, Type, TypeVar
import pandas as pd
import re

logger = logging.getLogger("lida")

T = TypeVar("T")

SQLITE_MAGIC = b"SQLite format 3\x00"
SQLITE_EXTENSIONS = (".db", ".sqlite", ".sqlite3")
GZIP_MAGIC = b"\x1f\x8b"
TAR_MAGIC_OFFSET = 257
TAR_MAGIC = b"ustar"





def clean_column_name(col_name: str) -> str:
    """
    Clean a single column name by replacing special characters and spaces with underscores.

    :param col_name: The name of the column to be cleaned.
    :return: A sanitized string valid as a column name.
    """
    return re.sub(r"[^0-9a-zA-Z_]", "_", col_name)


def clean_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean all column names in the given DataFrame.

    :param df: The DataFrame with possibly dirty column names.
    :return: A copy of the DataFrame with clean column names.
    """
    cleaned_df = df.copy()
    cleaned_df.columns = [clean_column_name(col) for col in cleaned_df.columns]
    return cleaned_df


def read_dataframe(file_location: str, encoding: str = "utf-8") -> pd.DataFrame:
    """
    Read a dataframe from a given file location.
    It samples down to 4500 rows if the data exceeds that limit and cleans column names.

    :param file_location: The path to the file containing the data.
    :param encoding: Encoding to use for the file reading.
    :return: A cleaned and sampled DataFrame.
    """
    file_extension = file_location.split(".")[-1]

    # Handle GZIP compressed files
    if file_extension == "gz":
        file_extension = file_location.split(".")[-2]

    read_funcs = {
        "json": lambda: pd.read_json(file_location, orient="records", encoding=encoding, compression="infer"),
        "csv": lambda: pd.read_csv(file_location, encoding=encoding, compression="infer"),
        "xls": lambda: pd.read_excel(file_location),
        "xlsx": lambda: pd.read_excel(file_location),
        "parquet": pd.read_parquet,
        "feather": pd.read_feather,
        "tsv": lambda: pd.read_csv(file_location, sep="	", encoding=encoding, compression="infer"),
    }

    if file_extension not in read_funcs:
        raise ValueError(f"Unsupported file type: {file_extension}")

    try:
        df = read_funcs[file_extension]()
    except Exception as e:
        logger.error(f"Failed to read file: {file_location}. Error: {e}")
        raise

    # Clean column names
    df = clean_column_names(df)

    # Sample down to 4500 rows if necessary
    if len(df) > 4500:
        logger.info(f"Dataframe has more than 4500 rows ({len(df)}). Sampling down to 4500 rows.")
        df = df.sample(4500, random_state=42)

    return df


def is_sqlite_file(file_location: str) -> bool:
    """Detect SQLite databases via file magic; falls back to extension if unreadable."""
    try:
        with open(file_location, "rb") as f:
            return f.read(len(SQLITE_MAGIC)) == SQLITE_MAGIC
    except OSError:
        return file_location.lower().endswith(SQLITE_EXTENSIONS)


def is_gzip_file(file_location: str) -> bool:
    """Detect gzip-wrapped uploads via the 0x1f 0x8b magic bytes."""
    try:
        with open(file_location, "rb") as f:
            return f.read(len(GZIP_MAGIC)) == GZIP_MAGIC
    except OSError:
        return False


def is_tar_archive(file_location: str) -> bool:
    """Detect POSIX tar archives via the 'ustar' magic at offset 257."""
    try:
        with open(file_location, "rb") as f:
            f.seek(TAR_MAGIC_OFFSET)
            return f.read(len(TAR_MAGIC)) == TAR_MAGIC
    except OSError:
        return False


def list_sqlite_tables(file_location: str) -> List[str]:
    """Return the user-defined table names in a SQLite database (sqlite_* internals excluded)."""
    with sqlite3.connect(f"file:{file_location}?mode=ro", uri=True) as conn:
        cur = conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name")
        return [row[0] for row in cur.fetchall()]


def read_sqlite_foreign_keys(file_location: str) -> Dict[str, List[Dict[str, str]]]:
    """Return outgoing foreign-key declarations per user-defined SQLite table.

    Maps ``table_name`` → list of FK records, each shaped as:
    ``{"from": <cleaned_local_column>, "to_table": <raw_referenced_table>,
       "to_column": <cleaned_referenced_column>}``. Column names go through
    ``clean_column_name`` so they line up with the DataFrames produced by
    ``read_sqlite_tables``. Tables with no foreign keys are omitted.
    """
    fks: Dict[str, List[Dict[str, str]]] = {}
    with sqlite3.connect(f"file:{file_location}?mode=ro", uri=True) as conn:
        for name in list_sqlite_tables(file_location):
            # PRAGMA foreign_key_list returns rows of
            # (id, seq, table, from, to, on_update, on_delete, match).
            rows = conn.execute(f'PRAGMA foreign_key_list("{name}")').fetchall()
            if not rows:
                continue
            records: List[Dict[str, str]] = []
            for r in rows:
                local_col, ref_table, ref_col = r[3], r[2], r[4]
                if not local_col or not ref_table:
                    continue
                records.append(
                    {
                        "from": clean_column_name(local_col),
                        "to_table": ref_table,
                        "to_column": clean_column_name(ref_col) if ref_col else "",
                    }
                )
            if records:
                fks[name] = records
    return fks


def read_sqlite_tables(file_location: str) -> Dict[str, pd.DataFrame]:
    """Load every user table in a SQLite database into a dict of DataFrames (cleaned & sampled).

    BLOB columns are omitted entirely — declared-type BLOBs are never selected,
    so binary payloads (images, embeddings, serialized objects) don't reach the
    summarizer or downstream LLM calls.
    """
    tables: Dict[str, pd.DataFrame] = {}
    with sqlite3.connect(f"file:{file_location}?mode=ro", uri=True) as conn:
        for name in list_sqlite_tables(file_location):
            # PRAGMA table_info returns (cid, name, type, notnull, dflt_value, pk).
            cols = conn.execute(f'PRAGMA table_info("{name}")').fetchall()
            non_blob = [c[1] for c in cols if "BLOB" not in (c[2] or "").upper()]
            skipped = [c[1] for c in cols if "BLOB" in (c[2] or "").upper()]
            if skipped:
                logger.info(f"Omitting BLOB columns from table '{name}': {skipped}")
            if not non_blob:
                logger.info(f"Skipping table '{name}': all columns are BLOB.")
                continue
            column_list = ", ".join(f'"{c}"' for c in non_blob)
            df = pd.read_sql_query(f'SELECT {column_list} FROM "{name}"', conn)
            df = clean_column_names(df)
            if len(df) > 4500:
                logger.info(f"Sampling table '{name}' down from {len(df)} to 4500 rows.")
                df = df.sample(4500, random_state=42)
            tables[name] = df
    return tables











def clean_code_snippet(code_string):
    # Extract code snippet using regex
    cleaned_snippet = re.search(r"```(?:\w+)?\s*([\s\S]*?)\s*```", code_string)

    if cleaned_snippet:
        cleaned_snippet = cleaned_snippet.group(1)
    else:
        cleaned_snippet = code_string

    # remove non-printable characters
    # cleaned_snippet = re.sub(r'[ - ]+', ' ', cleaned_snippet)

    return cleaned_snippet


def parse_llm_json(text: str, context: str = "data") -> List[Dict[str, Any]]:
    """Parse JSON from an LLM text response, normalising single objects to lists.

    Returns a list of dicts. Raises ``ValueError`` with a user-facing message
    when the response is not valid JSON.
    """
    json_str = clean_code_snippet(text)
    try:
        result = json.loads(json_str)
    except json.JSONDecodeError:
        logger.error("Failed to parse JSON %s; preview: %r", context, text[:200])
        raise ValueError(
            f"The model did not return valid JSON while generating {context}. "
            "Consider using a larger model with a higher max token length."
        ) from None
    return [result] if isinstance(result, dict) else result
