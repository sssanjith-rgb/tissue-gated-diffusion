#!/usr/bin/env python3
# This file fetches real public drug and gene data and shapes it into four plain tables.
# Those tables feed the same test as the fake data so real and fake results can be compared.
"""
prepare_real_data.py
Fetch real LINCS L1000, DepMap CCLE and STRING v12.0 data and export
the exact same 4 standardized CSVs used by the synthetic pipeline:

  adj_978.csv                  978 x 978 symmetric adjacency, weights in [0, 1]
  baseline_cells.csv           978 x C normalized baseline expression
  perturbation_responses.csv   978 x N ground-truth Z-score responses
  metadata.csv                 N rows: Exp_ID,Drug_ID,Cell_Line,Cell_Idx,Organ_System

Cell lines and organs (same order everywhere):
  A549 Lung, MCF7 Breast, PC3 Prostate, HL60 Blood, A375 Skin,
  HEPG2 Liver, HT29 Colon, HA1E Kidney, NPC Brain

How to run:
  python3 prepare_real_data.py
  python3 prepare_real_data.py --out data_real --lincs-gctx raw/GSE92742_Level5.gctx

Data sources (all free and public):
  STRING v12.0 links:
    https://stringdb-downloads.org/download/protein.links.v12.0/9606.protein.links.v12.0.txt.gz
    https://stringdb-downloads.org/download/protein.info.v12.0/9606.protein.info.v12.0.txt.gz
  DepMap CCLE expression (TPM log1p, protein-coding genes):
    DepMap portal download page, file OmicsExpressionProteinCodingGenesTPMLogp1.csv
    Direct API form used here:
    https://depmap.org/portal/download/api/download?file_name=public%2Fdepmap-public-release-24q2%2Fexpression%2FOmicsExpressionProteinCodingGenesTPMLogp1.csv
    If that release path changes, download the same filename from
    https://depmap.org/portal/download/all/ and place it in raw/.
  LINCS L1000 Level 5 consensus signatures:
    GEO GSE92742 and GSE70138, iLINCS portal, or Harmonizome.
    The script tries the Harmonizome download first, then looks for a
    local GCTX file supplied with --lincs-gctx. If neither works it
    stops with exact manual download steps instead of inventing data.

Only numpy, pandas and requests are needed, plus h5py for GCTX files:
  pip install numpy pandas requests h5py
No paid data, no API keys.
"""

# The lines below load the tools this file needs to fetch files and work with tables.
import argparse
import os
import shutil
import sys
import urllib.request

import numpy as np
import pandas as pd

# These nine cell lines and their body parts are used in the same order everywhere.
CELL_LINES = ["A549", "MCF7", "PC3", "HL60", "A375", "HEPG2", "HT29", "HA1E", "NPC"]
ORGANS = ["Lung", "Breast", "Prostate", "Blood", "Skin", "Liver", "Colon", "Kidney", "Brain"]
CELL_TO_ORGAN = dict(zip(CELL_LINES, ORGANS))

STRING_LINKS = "https://stringdb-downloads.org/download/protein.links.v12.0/9606.protein.links.v12.0.txt.gz"
STRING_INFO = "https://stringdb-downloads.org/download/protein.info.v12.0/9606.protein.info.v12.0.txt.gz"
DEPMAP_URL = (
    "https://depmap.org/portal/download/api/download?"
    "file_name=public%2Fdepmap-public-release-24q2%2Fexpression%2FOmicsExpressionProteinCodingGenesTPMLogp1.csv"
)
HARMONIZOME_URLS = [
    "https://maayanlab.cloud/Harmonizome/api/1.0/download/dataset/LINCS+L1000+CMAP+Signatures+of+Differentially+Expressed+Genes+for+Small+Molecules",
    "https://maayanlab.cloud/Harmonizome/dataset/LINCS+L1000+CMAP+Signatures+of+Differentially+Expressed+Genes+for+Small+Molecules",
]
GENE_INFO_URL = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE92nnn/GSE92742/suppl/GSE92742_Broad_LINCS_gene_info.txt.gz"


def download_file(url, dest):
    """Download url to dest, skipping if dest already exists and is non-empty."""
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        print(f"Found existing {dest}, skipping download")
        return dest
    print(f"Downloading {url}\n  -> {dest}")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(dest, "wb") as out:
        shutil.copyfileobj(resp, out)
    print(f"Saved {dest} ({os.path.getsize(dest)} bytes)")
    return dest


def try_download_any(urls, dest):
    """Try each url in turn, return dest on first success, else None."""
    for url in urls:
        try:
            return download_file(url, dest)
        except Exception as exc:  # noqa: BLE001 - report and try next source
            print(f"Download failed for {url}: {exc}")
    return None


# This step builds the gene link map from the public STRING protein data.
# Only strong links are kept and weak ones are dropped.
def build_string_adjacency(raw_dir, landmark_genes):
    """Build 978 x 978 STRING adjacency, combined_score >= 700, weights in [0, 1]."""
    links_path = os.path.join(raw_dir, "9606.protein.links.v12.0.txt.gz")
    info_path = os.path.join(raw_dir, "9606.protein.info.v12.0.txt.gz")
    download_file(STRING_LINKS, links_path)
    download_file(STRING_INFO, info_path)

    print("Reading STRING protein info for ENSP to gene symbol mapping")
    # STRING v12.0 protein.info dropped protein_external_id. Its first column
    # #string_protein_id holds the same 9606.ENSP ids the links file uses.
    info = pd.read_csv(info_path, sep="\t", compression="gzip", usecols=["#string_protein_id", "preferred_name"])
    ensp_to_gene = dict(zip(info["#string_protein_id"], info["preferred_name"]))

    print("Reading STRING links and filtering to combined_score >= 700")
    links = pd.read_csv(links_path, sep=" ", compression="gzip")
    links = links[links["combined_score"] >= 700].copy()
    links["gene_a"] = links["protein1"].map(ensp_to_gene)
    links["gene_b"] = links["protein2"].map(ensp_to_gene)
    links = links.dropna(subset=["gene_a", "gene_b"])
    links = links[links["gene_a"].isin(landmark_genes) & links["gene_b"].isin(landmark_genes)]

    gene_to_idx = {g: i for i, g in enumerate(landmark_genes)}
    n = len(landmark_genes)
    adj = np.zeros((n, n), dtype=float)
    a_idx = links["gene_a"].map(gene_to_idx).to_numpy()
    b_idx = links["gene_b"].map(gene_to_idx).to_numpy()
    weights = links["combined_score"].to_numpy(dtype=float) / 1000.0
    adj[a_idx, b_idx] = np.maximum(adj[a_idx, b_idx], weights)
    adj[b_idx, a_idx] = np.maximum(adj[b_idx, a_idx], weights)
    np.fill_diagonal(adj, 0.0)
    adj = np.clip(adj, 0.0, 1.0)
    print(f"STRING adjacency: {int(np.count_nonzero(adj) // 2)} edges, density {100 * np.count_nonzero(adj) / (n * n):.3f}%")
    return adj


def _norm_line(name):
    """Normalize a cell line name for matching: upper case, drop every non-alphanumeric, so PC-3 matches PC3 and Hep G2 matches HEPG2."""
    return "".join(ch for ch in str(name).upper() if ch.isalnum())


def load_gene_info(raw_dir):
    """Load the GEO GSE92742 gene info table (pr_gene_id, pr_gene_symbol).

    This is the authoritative LINCS gene table: it pairs every gene in
    the GCTX file with its Entrez ID and the symbol used when the
    landmark list was made. It is what bridges the old landmark
    symbols (EPRS, IKBKAP, HIST1H2BK and 26 more, all renamed in
    current HGNC) to the current symbols DepMap uses, because the
    Entrez ID is the same on both sides. Downloads the small file
    when it is not already in raw/. Returns (entrez_to_symbol, symbol_to_entrez).
    """
    info_path = os.path.join(raw_dir, "GSE92742_Broad_LINCS_gene_info.txt.gz")
    if not os.path.exists(info_path):
        print("Gene info file not found locally, downloading from GEO")
        try:
            download_file(GENE_INFO_URL, info_path)
        except Exception as exc:  # noqa: BLE001
            print(f"Gene info download failed: {exc}")
            sys.exit(1)
    info = pd.read_csv(info_path, sep="\t", compression="gzip", usecols=["pr_gene_id", "pr_gene_symbol"], dtype={"pr_gene_id": str})
    entrez_to_symbol = {str(r).strip(): s for r, s in zip(info["pr_gene_id"], info["pr_gene_symbol"])}
    symbol_to_entrez = {s: str(r).strip() for r, s in zip(info["pr_gene_id"], info["pr_gene_symbol"])}
    print(f"Gene info: {len(entrez_to_symbol)} genes, {len(symbol_to_entrez)} symbols")
    return entrez_to_symbol, symbol_to_entrez


def build_entrez_to_symbol_map(raw_dir):
    """Map Entrez gene IDs to symbols from the GEO gene info table.

    The LINCS GCTX row ids are Entrez IDs, so this map is what aligns
    GCTX rows to gene symbols. It comes from the GEO table, not the
    CCLE header, because the CCLE header uses current HGNC symbols
    and misses 29 landmark genes that were renamed since the landmark
    list was made. Returns a dict of str(Entrez) -> symbol.
    """
    entrez_to_symbol, _ = load_gene_info(raw_dir)
    return entrez_to_symbol


def depmap_line_names(raw_dir):
    """Normalized DepMap cell line names from Model.csv, or an empty set when no sample-info file is present."""
    for cand in ["Model.csv", "sample_info.csv", "DepMap_sample_info.csv", "model.csv"]:
        cand_path = os.path.join(raw_dir, cand)
        if not os.path.exists(cand_path):
            continue
        info = pd.read_csv(cand_path, low_memory=False)
        name_col = None
        for cand_name in ["CellLineName", "StrippedCellLineName", "cell_line_name", "stripped_cell_line_name", "cell_line", "Cell_Line"]:
            if cand_name in info.columns:
                name_col = cand_name
                break
        if name_col is None:
            return set()
        return {_norm_line(v) for v in info[name_col].astype(str)}
    return set()


def npc_dmso_baseline(gctx_path, landmark_genes, entrez_to_symbol):
    """NPC baseline from its LINCS DMSO control signatures.

    NPC is a LINCS neural progenitor line with no DepMap CCLE row.
    Its DMSO columns in the GCTX are its measured resting expression,
    so their mean is the honest baseline for NPC. Min-maxed to [0, 1]
    exactly like the CCLE columns. Returns a 978-vector, or None when
    no NPC DMSO columns exist.
    """
    try:
        import h5py
    except ImportError:
        print("h5py is needed to read a GCTX file: pip install h5py")
        return None
    with h5py.File(gctx_path, "r") as f:
        row_ids = [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in f["0"]["META"]["ROW"]["id"][:]]
        col_ids = [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in f["0"]["META"]["COL"]["id"][:]]
        dset = f["0"]["DATA"]["0"]["matrix"]
        row_symbols = [entrez_to_symbol.get(r) for r in row_ids]
        row_to_idx = {g: i for i, g in enumerate(row_symbols) if g is not None}
        keep_rows = [row_to_idx[g] for g in landmark_genes if g in row_to_idx]
        if len(keep_rows) != len(landmark_genes):
            print(f"NPC DMSO baseline: only {len(keep_rows)} of {len(landmark_genes)} landmark genes found in GCTX rows.")
            return None
        dmso_cols = []
        for i, s in enumerate(col_ids):
            parts = s.split(":")
            head = parts[0].split("_")
            cell = head[1] if len(head) > 1 else ""
            tok = parts[1] if len(parts) > 1 else ""
            if cell == "NPC" and tok.startswith("DMSO"):
                dmso_cols.append(i)
        if not dmso_cols:
            print("NPC DMSO baseline: no NPC DMSO columns in the GCTX file.")
            return None
        print(f"NPC DMSO baseline: averaging {len(dmso_cols)} NPC DMSO columns")
        # h5py allows only one fancy index vector per selection, so read
        # the DMSO columns in full and pick the landmark rows in numpy.
        if dset.shape[1] == len(row_ids):
            data = dset[dmso_cols, :][:, keep_rows].T
        else:
            data = dset[:, dmso_cols][keep_rows, :]
        vec = np.asarray(data, dtype=float).mean(axis=1)
        lo, hi = float(vec.min()), float(vec.max())
        if hi > lo:
            vec = (vec - lo) / (hi - lo)
        return vec


# This step builds the resting gene levels for each cell line from the public DepMap data.
# Each line is scaled the same way so the lines can be compared.
def build_baseline_ccle(raw_dir, landmark_genes, npc_fallback=None):
    """Build 978 x C baseline from DepMap CCLE TPM log1p, min-max per cell line."""
    ccle_path = os.path.join(raw_dir, "OmicsExpressionProteinCodingGenesTPMLogp1.csv")
    if not os.path.exists(ccle_path):
        print("CCLE file not found locally, trying DepMap download")
        try:
            download_file(DEPMAP_URL, ccle_path)
        except Exception as exc:  # noqa: BLE001
            print(f"DepMap download failed: {exc}")
            print("Download OmicsExpressionProteinCodingGenesTPMLogp1.csv by hand from")
            print("  https://depmap.org/portal/download/all/")
            print(f"and place it at {ccle_path}, then re-run this script.")
            sys.exit(1)

    print("Reading CCLE expression, this file is large so only needed columns are kept")
    # First column is the DepMap cell line ID, gene columns are ENSG IDs with symbol in parentheses in the header file.
    # Read the header first to find columns matching the landmark genes.
    header = pd.read_csv(ccle_path, nrows=0)
    cols = list(header.columns)
    # Match CCLE columns to landmarks by Entrez ID, not by symbol.
    # DepMap 24Q2 headers look like "TSPAN6 (7105)", symbol first and
    # Entrez ID in parentheses. 29 landmark symbols were renamed in
    # current HGNC (EPRS is now EPRS1, IKBKAP is now ELP1 and so on),
    # so symbol matching misses them even though the genes are present.
    # The Entrez ID is the same on both sides, so it is the bridge.
    _, symbol_to_entrez = load_gene_info(raw_dir)
    landmark_entrez = {symbol_to_entrez[g] for g in landmark_genes if g in symbol_to_entrez}
    entrez_to_landmark = {symbol_to_entrez[g]: g for g in landmark_genes if g in symbol_to_entrez}
    col_to_gene = {}
    for col in cols[1:]:
        gene = None
        if "(" in col and ")" in col:
            inside = col.split("(")[-1].split(")")[0].strip()
            before = col.split("(")[0].strip()
            if inside in landmark_entrez:
                gene = entrez_to_landmark[inside]
            elif inside in landmark_genes:
                gene = inside
            elif before in landmark_genes:
                gene = before
        else:
            gene = col.strip()
        if gene in landmark_genes:
            col_to_gene[col] = gene
    print(f"Matched {len(col_to_gene)} of {len(landmark_genes)} landmark genes in CCLE")

    # The first column holds DepMap IDs like ACH-000001. Map them to cell line names
    # with the DepMap sample info file if present, else match by cell line name in the ID column.
    usecols = [cols[0]] + list(col_to_gene.keys())
    df = pd.read_csv(ccle_path, usecols=usecols)
    id_col = cols[0]
    df[id_col] = df[id_col].astype(str)

    # DepMap IDs look like ACH-000001 and do not contain the line name,
    # so matching by substring on the ID column finds nothing. Map IDs
    # to line names with a DepMap sample-info file if one is present in
    # raw/, for example Model.csv, sample_info.csv or
    # DepMap_sample_info.csv, which carries DepMap_ID and a cell line
    # name column. If no mapping file is present, stop loudly instead
    # of writing a zero column, since a zero baseline is invented data.
    id_to_line = {}
    for cand in ["Model.csv", "sample_info.csv", "DepMap_sample_info.csv", "model.csv"]:
        cand_path = os.path.join(raw_dir, cand)
        if not os.path.exists(cand_path):
            continue
        info = pd.read_csv(cand_path, low_memory=False)
        id_col_info = "DepMap_ID" if "DepMap_ID" in info.columns else info.columns[0]
        name_col = None
        for cand_name in ["CellLineName", "StrippedCellLineName", "cell_line_name", "stripped_cell_line_name", "cell_line", "Cell_Line"]:
            if cand_name in info.columns:
                name_col = cand_name
                break
        if name_col is None:
            print(f"Sample-info file {cand} has no recognised cell line name column, columns are {list(info.columns)[:8]}")
            continue
        for dep_id, line_name in zip(info[id_col_info].astype(str), info[name_col].astype(str)):
            id_to_line[dep_id] = line_name.strip()
        print(f"Loaded DepMap ID mapping from {cand}, {len(id_to_line)} rows")
        break
    baseline = np.zeros((len(landmark_genes), len(CELL_LINES)), dtype=float)
    found = []
    for j, line in enumerate(CELL_LINES):
        row = None
        if id_to_line:
            ids_for_line = [k for k, v in id_to_line.items() if _norm_line(v) == _norm_line(line)]
            if ids_for_line:
                match = df[df[id_col].astype(str).isin(ids_for_line)]
                if not match.empty:
                    row = match.iloc[0]
        if row is None and line == "NPC" and npc_fallback is not None:
            # NPC is a LINCS neural progenitor line with no DepMap CCLE
            # row. Use its measured LINCS DMSO mean (min-maxed to [0, 1]
            # exactly like the CCLE columns) as the baseline instead of
            # a proxy line or a zero column. Disclosed in the run log.
            print("No CCLE row for NPC, using its LINCS DMSO mean baseline")
            baseline[:, j] = npc_fallback
            found.append(line)
            continue
        if row is None:
            print(f"No CCLE row matched {line}. Place a DepMap sample-info file")
            print("  (Model.csv from the DepMap portal download page) in raw/")
            print("  and re-run. The script stops here instead of writing zeros.")
            sys.exit(1)
        for col, gene in col_to_gene.items():
            i = landmark_genes.index(gene)
            baseline[i, j] = float(row[col])
        found.append(line)
    if np.any(np.all(baseline == 0, axis=0)):
        print("Baseline has an all-zero column, which means a cell line was not matched. Stopping, no files written.")
        sys.exit(1)
    # Min-max normalize each cell line column to [0, 1].
    for j in range(baseline.shape[1]):
        col = baseline[:, j]
        lo, hi = float(col.min()), float(col.max())
        if hi > lo:
            baseline[:, j] = (col - lo) / (hi - lo)
    return baseline


# This step reads the list of 978 genes from a LINCS drug data file.
# It turns the file gene codes into gene names the rest of the script can use.
def parse_gctx_landmark_genes(gctx_path):
    """Read gene symbols (row ids) from a LINCS Level 5 GCTX file.

    GCTX is HDF5. This needs h5py, installed with `pip install h5py`.
    Returns the list of 978 landmark gene symbols in file order.
    """
    try:
        import h5py
    except ImportError:
        print("h5py is needed to read a GCTX file: pip install h5py")
        sys.exit(1)
    import h5py as _h5py

    with _h5py.File(gctx_path, "r") as f:
        # Row ids live under /0/META/ROW/id in Broad LINCS GCTX files.
        row_ids = f["0"]["META"]["ROW"]["id"][:]
    genes = []
    for raw in row_ids:
        if isinstance(raw, bytes):
            genes.append(raw.decode("utf-8"))
        else:
            genes.append(str(raw))
    # Row ids are Entrez IDs in the GSE92742 Level 5 file, not symbols.
    # Map them through the CCLE header, which pairs each symbol with
    # its Entrez ID. The CCLE file sits in the same raw/ folder.
    raw_dir = os.path.dirname(gctx_path) or "raw"
    entrez_to_symbol = build_entrez_to_symbol_map(raw_dir)
    genes = [entrez_to_symbol.get(g) for g in genes]
    genes = [g for g in genes if g is not None]
    print(f"GCTX row genes: {len(genes)} mapped to symbols")
    return genes


def load_lincs_from_harmonizome(raw_dir, landmark_genes):
    """Try the Harmonizome LINCS L1000 small-molecule signatures download.

    Returns a DataFrame with columns Drug_ID, Cell_Line and one column
    per landmark gene holding Z-scores, or None if the download fails.
    The Harmonizome file format is checked at runtime and only the
    columns that match the landmark genes and the expected cell lines
    are kept, so a format change fails loudly instead of silently.
    """
    dest = os.path.join(raw_dir, "harmonizome_lincs_l1000.tsv.gz")
    got = try_download_any(HARMONIZOME_URLS, dest)
    if got is None:
        return None
    try:
        if dest.endswith(".gz"):
            df = pd.read_csv(dest, sep="\t", compression="gzip", low_memory=False)
        else:
            df = pd.read_csv(dest, sep="\t", low_memory=False)
    except Exception as exc:  # noqa: BLE001
        print(f"Could not parse Harmonizome download: {exc}")
        return None
    print(f"Harmonizome file columns: {list(df.columns)[:10]} ... ({len(df.columns)} total)")
    # Harmonizome gene-signature tables carry a gene column and one column per signature.
    # Keep only what this pipeline can use and report the rest, instead of guessing.
    gene_col = None
    for cand in ["Gene", "gene", "Gene Symbol", "gene_symbol"]:
        if cand in df.columns:
            gene_col = cand
            break
    if gene_col is None:
        print("Harmonizome file has no recognised gene column, manual LINCS load is needed.")
        return None
    df = df[df[gene_col].isin(landmark_genes)].copy()
    print(f"Harmonizome rows matching landmark genes: {len(df)}")
    return df


# Pulls the four data files together and writes the four standard CSVs.
# It stops with clear steps when a download fails, instead of writing partial files.
def main():
    parser = argparse.ArgumentParser(description="Build the 4 standardized CSVs from real public data")
    parser.add_argument("--out", default="data_real", help="Output folder for the 4 CSVs")
    parser.add_argument("--raw", default="raw", help="Folder for downloaded raw files")
    parser.add_argument("--lincs-gctx", default=None, help="Local LINCS Level 5 GCTX file, e.g. raw/GSE92742_Level5.gctx")
    parser.add_argument("--landmark-genes", default=None, help="Optional text file with one landmark gene symbol per line")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    os.makedirs(args.raw, exist_ok=True)

    # 1. Landmark genes: prefer an explicit list, else read them from the GCTX file.
# This step gets the list of 978 genes that every other step will use.
    if args.landmark_genes:
        with open(args.landmark_genes) as fh:
            landmark_genes = [line.strip() for line in fh if line.strip()]
    elif args.lincs_gctx:
        landmark_genes = parse_gctx_landmark_genes(args.lincs_gctx)
    else:
        print("No landmark gene list and no --lincs-gctx given.")
        print("Download a LINCS Level 5 GCTX file from GEO GSE92742 or GSE70138,")
        print("place it in raw/, and re-run with --lincs-gctx raw/<file>.gctx")
        print("GEO pages: https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE92742")
        print("           https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE70138")
        sys.exit(1)

    if len(landmark_genes) != 978:
        print(f"Warning: landmark gene list has {len(landmark_genes)} genes, expected 978. Continuing with that list.")
    print(f"Landmark genes: {len(landmark_genes)}, first 5 are {landmark_genes[:5]}")

    # 2. STRING adjacency and 3. CCLE baseline are built in memory
# This step builds the gene map and the resting levels in memory first.
# Nothing is saved yet so a later failure cannot leave half finished files behind.
    # first. Nothing is written yet, so a failure in the LINCS step
    # cannot leave a partial pair of files that look complete.
    adj = build_string_adjacency(args.raw, landmark_genes)
    # NPC has no DepMap row, so its baseline comes from its LINCS DMSO
    # mean when a GCTX file is given. Check the DepMap line names first.
    npc_fallback = None
    if "NPC" not in depmap_line_names(args.raw):
        if args.lincs_gctx:
            entrez_to_symbol = build_entrez_to_symbol_map(args.raw)
            npc_fallback = npc_dmso_baseline(args.lincs_gctx, landmark_genes, entrez_to_symbol)
            if npc_fallback is None:
                print("NPC is missing from DepMap and no NPC DMSO baseline could be built, stopping, no files written.")
                sys.exit(1)
        else:
            print("NPC is missing from DepMap and no --lincs-gctx was given, so no NPC baseline can be built.")
            sys.exit(1)
    baseline = build_baseline_ccle(args.raw, landmark_genes, npc_fallback=npc_fallback)

    # 4. LINCS perturbation responses.
# This step builds the drug response tables from the LINCS data.
# It is the last piece needed before anything is saved.
    # The Level 5 GCTX carries no pert_id or cell_id column metadata,
    # so load_lincs_gctx_signatures parses the COL/id strings and maps
    # the Entrez row ids to symbols through the CCLE header. The
    # Harmonizome path is tried only when the GCTX route returns
    # nothing, and is reported honestly when it does not carry the
    # needed drug and cell line labels.
    responses = None
    metadata = None
    if args.lincs_gctx:
        responses, metadata = load_lincs_gctx_signatures(args.lincs_gctx, landmark_genes, raw_dir=args.raw)
    if responses is None:
        harm = load_lincs_from_harmonizome(args.raw, landmark_genes)
        if harm is not None:
            print("Harmonizome download parsed, but it does not carry drug and cell line")
            print("labels in a form this script can turn into consensus signatures.")
            print("Use the GCTX route instead: --lincs-gctx raw/<file>.gctx")
        print("No perturbation responses were built. No files were written.")
        print("Responses and metadata need the GCTX route. See the notes above.")
        sys.exit(1)

# All four pieces are ready, so write them out together.
    np.savetxt(os.path.join(args.out, "adj_978.csv"), adj, delimiter=",", fmt="%.6f")
    np.savetxt(os.path.join(args.out, "baseline_cells.csv"), baseline, delimiter=",", fmt="%.6f")
    np.savetxt(os.path.join(args.out, "perturbation_responses.csv"), responses, delimiter=",", fmt="%.6f")
    metadata.to_csv(os.path.join(args.out, "metadata.csv"), index=False)
    print(f"Wrote 4 files to {args.out}/")
    print(f"Responses shape: {responses.shape}, experiments: {len(metadata)}")
    print(f"Cell lines in metadata: {sorted(metadata['Cell_Line'].unique())}")


def load_lincs_gctx_signatures(gctx_path, landmark_genes, raw_dir=None):
    """Build consensus drug signatures from a LINCS Level 5 GCTX file.

    The GSE92742 Level 5 file carries no pert_id or cell_id column
    metadata, only COL/id strings like
    CPC005_A375_6H:BRD-A85280935-003-01-7:10, which encode the cell
    line, the perturbagen and the dose. ROW/id holds Entrez gene IDs,
    not symbols, so rows are aligned through the CCLE header map.
    Only small-molecule compounds (BRD- tokens) in the 9 CELL_LINES
    are kept, and replicate signatures are averaged per drug and cell
    line pair. The matrix is read in contiguous blocks so the full
    submatrix never sits in memory at once. Returns the 978 x N
    response matrix plus the metadata table in the standard schema,
    or (None, None) when the file does not carry what is needed.
    """
    try:
        import h5py
    except ImportError:
        print("h5py is needed to read a GCTX file: pip install h5py")
        return None, None

    raw_dir = raw_dir or os.path.dirname(gctx_path) or "raw"
    entrez_to_symbol = build_entrez_to_symbol_map(raw_dir)

    with h5py.File(gctx_path, "r") as f:
        row_ids = [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in f["0"]["META"]["ROW"]["id"][:]]
        col_ids = [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in f["0"]["META"]["COL"]["id"][:]]
        dset = f["0"]["DATA"]["0"]["matrix"]
        n_cols = len(col_ids)

        # Align GCTX rows (Entrez IDs) to landmark symbols.
        row_symbols = [entrez_to_symbol.get(r) for r in row_ids]
        mapped = sum(1 for s in row_symbols if s is not None)
        print(f"GCTX rows: {len(row_ids)}, {mapped} map to a gene symbol")
        row_to_idx = {}
        for i, s in enumerate(row_symbols):
            if s is not None and s not in row_to_idx:
                row_to_idx[s] = i
        keep_rows = []
        missing = []
        for g in landmark_genes:
            if g in row_to_idx:
                keep_rows.append(row_to_idx[g])
            else:
                missing.append(g)
        if missing:
            print(f"GCTX rows are missing {len(missing)} landmark genes: {missing[:10]}")
            return None, None
        print(f"All {len(landmark_genes)} landmark genes found in GCTX rows")

        # Parse COL/id into cell line, perturbation class and drug key.
        # Compound ids look like BRD-A85280935-003-01-7, the drug is the
        # BRD base id BRD-A85280935. shRNA (TRCN, BRDN), DMSO and other
        # perturbagens are not drug signatures and are excluded.
        kept = []
        pert_ids = []
        cell_ids = []
        for i, s in enumerate(col_ids):
            parts = s.split(":")
            head = parts[0].split("_")
            cell = head[1] if len(head) > 1 else ""
            tok = parts[1] if len(parts) > 1 else ""
            if cell not in CELL_LINES:
                continue
            if not tok.startswith("BRD-"):
                continue
            drug = "BRD-" + tok.split("-")[1]
            kept.append(i)
            pert_ids.append(drug)
            cell_ids.append(cell)
        print(f"Keeping {len(kept)} compound columns in the 9 pipeline cell lines")
        if not kept:
            print("No compound columns in the 9 pipeline cell lines, cannot build drug signatures.")
            return None, None

        # Group kept columns by (drug, cell line).
        group_keys = sorted(set(zip(pert_ids, cell_ids)))
        key_to_gi = {key: gi for gi, key in enumerate(group_keys)}
        n_groups = len(group_keys)
        col_to_gi = {}
        for idx, (drug, cell) in enumerate(zip(pert_ids, cell_ids)):
            col_to_gi[kept[idx]] = key_to_gi[(drug, cell)]

        # Accumulate per-group sums in contiguous sample blocks, so the
        # full submatrix never sits in memory at once. float32 keeps the
        # sums small; the CSVs are written to 6 decimals either way.
        # h5py fancy indexing needs increasing indices, so read the
        # landmark rows in sorted GCTX order and permute the block back
        # to landmark order in numpy, which allows any order.
        keep_rows_sorted = sorted(keep_rows)
        pos = {row: j for j, row in enumerate(keep_rows_sorted)}
        perm = np.array([pos[r] for r in keep_rows], dtype=int)
        sums = np.zeros((len(landmark_genes), n_groups), dtype=np.float32)
        counts = np.zeros(n_groups, dtype=np.float32)
        genes_first = dset.shape[0] == len(row_ids)
        block = 5000
        for start in range(0, n_cols, block):
            end = min(start + block, n_cols)
            if genes_first:
                data = dset[keep_rows_sorted, start:end]
            else:
                data = dset[start:end, keep_rows_sorted].T
            data = np.asarray(data, dtype=np.float32)[perm, :]
            for k in range(end - start):
                gi = col_to_gi.get(start + k)
                if gi is None:
                    continue
                sums[:, gi] += data[:, k]
                counts[gi] += 1
        responses = (sums / counts[np.newaxis, :]).astype(np.float32)
        rows = []
        for gi, (drug, cell) in enumerate(group_keys):
            rows.append(
                {
                    "Exp_ID": f"EXP{gi + 1:04d}",
                    "Drug_ID": drug,
                    "Cell_Line": cell,
                    "Cell_Idx": CELL_LINES.index(cell) + 1,
                    "Organ_System": CELL_TO_ORGAN[cell],
                }
            )
        metadata = pd.DataFrame(rows, columns=["Exp_ID", "Drug_ID", "Cell_Line", "Cell_Idx", "Organ_System"])
        print(f"Built {len(rows)} consensus signatures from {len(group_keys)} drug and cell line pairs")
        return responses, metadata


if __name__ == "__main__":
    main()
