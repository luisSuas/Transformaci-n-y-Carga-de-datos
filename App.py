import os
import unicodedata
from flask import Flask, request, jsonify, render_template
import pandas as pd
import numpy as np
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from dotenv import load_dotenv
from werkzeug.exceptions import HTTPException

# ==== NUEVO: imports para generar Colab ====
from textwrap import dedent
import nbformat as nbf
# ==========================================

# ================== Config ==================
load_dotenv()
DATA_PATH = os.getenv("DATA_PATH", "data/")                # carpeta o archivo
SHEET_NAME = os.getenv("SHEET_NAME", None)
AGGREGATE_SIBLINGS = os.getenv("AGGREGATE_SIBLINGS", "1") == "1"
WHITELIST_ENFORCE = os.getenv("WHITELIST_ENFORCE", "0") == "1"  # si 1, nunca hace fallback

# ==== NUEVO: config Colab ====
GENERATE_COLABS = os.getenv("GENERATE_COLABS", "1") == "1"
COLAB_OUT_DIR = os.getenv("COLAB_OUT_DIR", "exports/colab")
# ============================

app = Flask(__name__)

# ========= Utilidades JSON seguras =========
def to_json_safe(v):
    if v is None or isinstance(v, (str, int, float, bool)):
        return v
    if isinstance(v, (date, datetime, time, timedelta)):
        return str(v)
    if isinstance(v, Decimal):
        return float(v)
    if isinstance(v, np.generic):
        return v.item()
    if pd.isna(v):
        return ""
    return str(v)

def json_safe_obj(obj):
    if isinstance(obj, dict):
        return {str(k): json_safe_obj(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe_obj(x) for x in obj]
    return to_json_safe(obj)

# ================== Lista blanca ==================
ALLOWED_FIELDS = [
    "semestre","jornada","edad","generp","departamento","estado_civil",
    "trabaja_actualmente","area_trabajo","año_inicio","cursos_repetidos",
    "repitio_cursos_indique_cuales","curso_dificil","curso_facil",
    "horario_preferido","horario_menos_preferido","expectativas",
    "tecnologia_aprender","tiempo_carrera","sabe_ingles","estudia_ingles",
    "utiliza_ai","ve_anime","genero_anime","juega_videojuegos","tipo_juego",
    "practica_deporte","deporte","lee_libros","genero_libro","genero_musica",
    "horas_descanso","vehiculo_propio","uso_parqueo","practica_actividad",
    "pareja_sentimental","area_tecnica","area_especializada",
    "realizar_certificaciones","salario_desable"
]

# ---- Normalización y reparación de encabezados ----
def _normalize(s: str) -> str:
    s = str(s).strip().lower()
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    for ch in "¿?¡!.,:;()/\\[]{}-":
        s = s.replace(ch, " ")
    s = "_".join(s.split())
    return s

def _demojibake_header(s: str) -> str:
    try:
        repaired = s.encode("latin-1").decode("utf-8")
        if ("Ã" in s or "Â" in s) and ("Ã" not in repaired and "Â" not in repaired):
            return repaired
    except Exception:
        pass
    return s

# ---- Palabras clave por campo para mapeo fuzzy ----
KEYS = {
    "edad": ["edad","años_tienes","cuantos_anos","años_tiene","años","años de edad"],
    "generp": ["genero","sexo"],
    "departamento": ["departamento","depto"],
    "estado_civil": ["estado civil","estado_civil","civil"],
    "trabaja_actualmente": ["trabaja actualmente","trabaja_actualmente","trabaja","empleo actual"],
    "area_trabajo": ["area de trabajo","área de trabajo","area_trabajo","en que area"],
    "año_inicio": ["año inicio","anio inicio","ano inicio","en que año","en que anio"],
    "cursos_repetidos": ["cursos repetidos","curso repetido","ha repetido cursos"],
    "repitio_cursos_indique_cuales": ["repitio cursos indique cuales","cuales cursos repitio","cuales repitio"],
    "curso_dificil": ["curso dificil","materia dificil","mas dificil"],
    "curso_facil": ["curso facil","materia facil","mas facil"],
    "horario_preferido": ["horario preferido","preferencia horaria","preferido"],
    "horario_menos_preferido": ["horario menos preferido","menos preferido"],
    "expectativas": ["expectativas","que esperas","objetivos"],
    "tecnologia_aprender": ["tecnologia aprender","tecnologias por aprender","que tecnologia"],
    "tiempo_carrera": ["tiempo carrera","cuanto tiempo llevara","años carrera"],
    "sabe_ingles": ["sabe ingles","nivel de ingles"],
    "estudia_ingles": ["estudia ingles","esta estudiando ingles"],
    "utiliza_ai": ["utiliza ia","usa ia","inteligencia artificial"],
    "ve_anime": ["ve anime","mira anime"],
    "genero_anime": ["genero anime","tipo de anime"],
    "juega_videojuegos": ["juega videojuegos","videojuegos","juego videojuegos"],
    "tipo_juego": ["tipo juego","genero juego"],
    "practica_deporte": ["practica deporte","hace deporte"],
    "deporte": ["deporte"],
    "lee_libros": ["lee libros","lee","lectura"],
    "genero_libro": ["genero libro","tipo libro"],
    "genero_musica": ["genero musica","tipo musica","musica"],
    "horas_descanso": ["horas descanso","duermes","horas duermes"],
    "vehiculo_propio": ["vehiculo propio","carro propio","moto propia"],
    "uso_parqueo": ["uso parqueo","parqueo"],
    "practica_actividad": ["practica actividad","actividad extracurricular","actividad recreativa"],
    "pareja_sentimental": ["pareja sentimental","tiene pareja"],
    "area_tecnica": ["area tecnica","tec area"],
    "area_especializada": ["area especializada","especialidad"],
    "realizar_certificaciones": ["realizar certificaciones","certificaciones"],
    "salario_desable": ["salario deseable","salario desable","sueldo esperado"]
}

def _best_match(field: str, col_norm: str) -> bool:
    """Devuelve True si col_norm contiene varias palabras clave del campo."""
    keys = [_normalize(k) for k in KEYS.get(field, [])]
    hit = 0
    for k in keys:
        if all(tok in col_norm for tok in k.split("_")):
            hit += 1
    return hit >= 1

def _clean_and_harmonize_headers(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    repaired = {c: _demojibake_header(str(c)) for c in df.columns}
    df = df.rename(columns=repaired)

    col_map = {}
    used_targets = set()
    for col in df.columns:
        norm = _normalize(col)
        chosen = None
        for field in ALLOWED_FIELDS:
            if _normalize(field) == norm:
                chosen = field
                break
        if not chosen:
            for field in ALLOWED_FIELDS:
                if _best_match(field, norm):
                    chosen = field
                    break
        if chosen and chosen not in used_targets:
            col_map[col] = chosen
            used_targets.add(chosen)
        else:
            col_map[col] = col
    return df.rename(columns=col_map)

# ================== Lectura ==================
DF_CACHE = pd.DataFrame()
FILES_LOADED = []

def _read_csv_resilient(path: str) -> pd.DataFrame:
    seps = [None, ",", ";", "\t", "|"]
    encs = ("utf-8", "utf-8-sig", "cp1252", "latin-1")
    last_err = None
    for sep in seps:
        for enc in encs:
            try:
                return pd.read_csv(path, encoding=enc, sep=sep, engine="python")
            except Exception as e:
                last_err = e
                continue
    try:
        return pd.read_csv(path, engine="python")
    except Exception as e:
        raise last_err or e

def _read_one(path: str) -> pd.DataFrame:
    low = path.lower()
    if low.endswith(".csv"):
        return _read_csv_resilient(path)
    elif low.endswith(".xlsx"):
        return pd.read_excel(path, sheet_name=SHEET_NAME if SHEET_NAME else 0, engine="openpyxl")
    elif low.endswith(".xls"):
        try:
            return pd.read_excel(path, sheet_name=0)
        except Exception as e:
            raise ValueError(f"No puedo leer .xls sin 'xlrd' instalado: {e}")
    else:
        raise ValueError(f"Formato no soportado: {path}")

def _looks_like_date(colname: str) -> bool:
    n = _normalize(colname)
    return any(k in n for k in ["fecha","date","dia","dia_","f_ingreso","f_nac","fech"])

def _looks_like_time(colname: str) -> bool:
    n = _normalize(colname)
    return any(k in n for k in ["hora","time"])

def _normalize_types(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    df = df.copy()
    for col in df.columns:
        if df[col].dtype == "object" and (_looks_like_date(col) or _looks_like_time(col)):
            parsed = pd.to_datetime(df[col], errors="coerce", dayfirst=True)
            valid_ratio = parsed.notna().mean()
            if valid_ratio >= 0.7:
                if (_looks_like_time(col)) and not (_looks_like_date(col)):
                    df[col] = parsed.dt.time.astype(str)
                elif (parsed.dt.time == datetime.min.time()).mean() >= 0.9:
                    df[col] = parsed.dt.date
                else:
                    df[col] = parsed
    return df

def _print_dataframe(df: pd.DataFrame, title: str):
    print("\n==================================================")
    print(f"📄 Archivo: {title} — AQUÍ ESTÁN SUS DATOS (filas={len(df)}, cols={len(df.columns)})")
    if df.empty:
        print("(vacío)")
        print("==================================================")
        return
    with pd.option_context("display.max_columns", None, "display.max_rows", None, "display.width", 0):
        print(df.to_string(index=False))
    print("==================================================")

def _debug_columns(df: pd.DataFrame, title: str):
    cols = [(c, _normalize(c)) for c in df.columns]
    print(f"[DEBUG] Columnas tras reparación ({title}):")
    for c, n in cols:
        print(f"   - {c}  ->  {n}")

def select_allowed_columns(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    df = _clean_and_harmonize_headers(df)

    allowed_norm = [_normalize(x) for x in ALLOWED_FIELDS]
    mapping = {}
    for col in df.columns:
        norm = _normalize(col)
        norm = norm.replace("salario_deseable", "salario_desable")
        if norm in allowed_norm and norm not in mapping:
            mapping[norm] = col

    keep_cols = [mapping[_normalize(n)] for n in ALLOWED_FIELDS if _normalize(n) in mapping]

    if not WHITELIST_ENFORCE and len(keep_cols) <= 2:
        print("[WARN] Pocas columnas de la lista blanca reconocidas. Mostrando TODAS las columnas (fallback).")
        _debug_columns(df, "fallback")
        return df

    missing = [n for n in ALLOWED_FIELDS if _normalize(n) not in mapping]
    if missing:
        print(f"[WARN] Columnas solicitadas no encontradas (modo whitelist): {missing}")

    return df[keep_cols] if keep_cols else df

# ============ NUEVO: generador de notebooks Colab ============

def _colab_cells_for_single(filename_hint: str):
    intro = nbf.v4.new_markdown_cell(dedent(f"""
    # 🔎 Limpieza y Exploración — **{filename_hint}**
    Notebook generado automáticamente.  
    **Paso 1:** Sube el archivo o monta Drive y ajusta `FILE_PATH`.
    """))

    upload = nbf.v4.new_code_cell(dedent("""
    # Opción A: Subir archivo (Colab)
    try:
        from google.colab import files  # noqa
        print("→ Usa el botón para subir tu CSV/XLS/XLSX.")
        uploaded = files.upload()
        if uploaded:
            FILE_PATH = list(uploaded.keys())[0]
            print("Archivo subido:", FILE_PATH)
    except Exception:
        print("Upload de Colab no disponible aquí.")

    # Opción B: Montar Drive y usar ruta
    # from google.colab import drive
    # drive.mount('/content/drive')
    # FILE_PATH = '/content/drive/MyDrive/.../tu_archivo.csv'
    """))

    utils = nbf.v4.new_code_cell(dedent(r"""
    import unicodedata, pandas as pd, numpy as np
    from datetime import date, datetime

    ALLOWED_FIELDS = [
        "semestre","jornada","edad","generp","departamento","estado_civil",
        "trabaja_actualmente","area_trabajo","año_inicio","cursos_repetidos",
        "repitio_cursos_indique_cuales","curso_dificil","curso_facil",
        "horario_preferido","horario_menos_preferido","expectativas",
        "tecnologia_aprender","tiempo_carrera","sabe_ingles","estudia_ingles",
        "utiliza_ai","ve_anime","genero_anime","juega_videojuegos","tipo_juego",
        "practica_deporte","deporte","lee_libros","genero_libro","genero_musica",
        "horas_descanso","vehiculo_propio","uso_parqueo","practica_actividad",
        "pareja_sentimental","area_tecnica","area_especializada",
        "realizar_certificaciones","salario_desable"
    ]

    def _normalize(s: str) -> str:
        s = str(s).strip().lower()
        s = unicodedata.normalize("NFKD", s)
        s = "".join(ch for ch in s if not unicodedata.combining(ch))
        for ch in "¿?¡!.,:;()/\\[]{}-":
            s = s.replace(ch, " ")
        s = "_".join(s.split())
        return s

    def _demojibake_header(s: str) -> str:
        try:
            repaired = s.encode("latin-1").decode("utf-8")
            if ("Ã" in s or "Â" in s) and ("Ã" not in repaired and "Â" not in repaired):
                return repaired
        except Exception:
            pass
        return s

    KEYS = {
        "edad": ["edad","cuantos anos","años tienes","años de edad"],
        "generp": ["genero","sexo"],
        "departamento": ["departamento","depto"],
        "estado_civil": ["estado civil","estado_civil","civil"],
        "trabaja_actualmente": ["trabaja actualmente","trabaja_actualmente","empleo actual","trabaja"],
        "area_trabajo": ["area de trabajo","área de trabajo","area_trabajo","en que area"],
        "año_inicio": ["año inicio","anio inicio","ano inicio","en que año","en que anio"],
        "cursos_repetidos": ["cursos repetidos","curso repetido","ha repetido cursos"],
        "repitio_cursos_indique_cuales": ["repitio cursos indique cuales","cuales cursos repitio","cuales repitio"],
        "curso_dificil": ["curso dificil","materia dificil","mas dificil"],
        "curso_facil": ["curso facil","materia facil","mas facil"],
        "horario_preferido": ["horario preferido","preferencia horaria","preferido"],
        "horario_menos_preferido": ["horario menos preferido","menos preferido"],
        "expectativas": ["expectativas","que esperas","objetivos"],
        "tecnologia_aprender": ["tecnologia aprender","tecnologias por aprender","que tecnologia"],
        "tiempo_carrera": ["tiempo carrera","cuanto tiempo llevara","años carrera"],
        "sabe_ingles": ["sabe ingles","nivel de ingles"],
        "estudia_ingles": ["estudia ingles","esta estudiando ingles"],
        "utiliza_ai": ["utiliza ia","usa ia","inteligencia artificial"],
        "ve_anime": ["ve anime","mira anime"],
        "genero_anime": ["genero anime","tipo de anime"],
        "juega_videojuegos": ["juega videojuegos","videojuegos","juego videojuegos"],
        "tipo_juego": ["tipo juego","genero juego"],
        "practica_deporte": ["practica deporte","hace deporte"],
        "deporte": ["deporte"],
        "lee_libros": ["lee libros","lee","lectura"],
        "genero_libro": ["genero libro","tipo libro"],
        "genero_musica": ["genero musica","tipo musica","musica"],
        "horas_descanso": ["horas descanso","duermes","horas duermes"],
        "vehiculo_propio": ["vehiculo propio","carro propio","moto propia"],
        "uso_parqueo": ["uso parqueo","parqueo"],
        "practica_actividad": ["practica actividad","actividad extracurricular","actividad recreativa"],
        "pareja_sentimental": ["pareja sentimental","tiene pareja"],
        "area_tecnica": ["area tecnica","tec area"],
        "area_especializada": ["area especializada","especialidad"],
        "realizar_certificaciones": ["realizar certificaciones","certificaciones"],
        "salario_desable": ["salario deseable","salario desable","sueldo esperado"],
        "semestre": ["semestre"],
        "jornada": ["jornada"]
    }

    def _best_match(field: str, col_norm: str) -> bool:
        for raw in KEYS.get(field, []):
            k = _normalize(raw)
            if all(tok in col_norm for tok in k.split("_")):
                return True
        return False

    def clean_headers(df: pd.DataFrame) -> pd.DataFrame:
        if df.empty: return df
        df = df.rename(columns={c: _demojibake_header(str(c)) for c in df.columns})
        col_map, used = {}, set()
        for col in df.columns:
            norm = _normalize(col)
            chosen = None
            for field in ALLOWED_FIELDS:
                if _normalize(field) == norm:
                    chosen = field; break
            if not chosen:
                for field in ALLOWED_FIELDS:
                    if _best_match(field, norm):
                        chosen = field; break
            if chosen and chosen not in used:
                col_map[col] = chosen; used.add(chosen)
            else:
                col_map[col] = col
        return df.rename(columns=col_map)

    def read_resilient(path: str) -> pd.DataFrame:
        import pandas as pd
        low = path.lower()
        if low.endswith(".csv"):
            seps = [None, ",", ";", "\\t", "|"]
            encs = ("utf-8","utf-8-sig","cp1252","latin-1")
            for sep in seps:
                for enc in encs:
                    try:
                        return pd.read_csv(path, encoding=enc, sep=sep, engine="python")
                    except Exception:
                        pass
            return pd.read_csv(path, engine="python")
        elif low.endswith(".xlsx"):
            return pd.read_excel(path, engine="openpyxl")
        elif low.endswith(".xls"):
            return pd.read_excel(path)
        else:
            raise ValueError("Formato no soportado")

    def normalize_types(df: pd.DataFrame) -> pd.DataFrame:
        if df.empty: return df
        df = df.copy()
        def looks_date(n):
            n=_normalize(n); return any(k in n for k in ["fecha","date","dia","f_ingreso","f_nac","fech"])
        def looks_time(n):
            n=_normalize(n); return any(k in n for k in ["hora","time"])
        for col in df.columns:
            if df[col].dtype=="object" and (looks_date(col) or looks_time(col)):
                parsed = pd.to_datetime(df[col], errors="coerce", dayfirst=True)
                if parsed.notna().mean()>=0.7:
                    if looks_time(col) and not looks_date(col):
                        df[col] = parsed.dt.time.astype(str)
                    elif (parsed.dt.time==datetime.min.time()).mean()>=0.9:
                        df[col] = parsed.dt.date
                    else:
                        df[col] = parsed
        return df

    def select_allowed(df: pd.DataFrame, enforce=False) -> pd.DataFrame:
        if df.empty: return df
        allowed_norm = [_normalize(x) for x in ALLOWED_FIELDS]
        mapping={}
        for col in df.columns:
            norm=_normalize(col)
            norm=norm.replace("salario_deseable","salario_desable")
            if norm in allowed_norm and norm not in mapping:
                mapping[norm]=col
        keep=[mapping[_normalize(n)] for n in ALLOWED_FIELDS if _normalize(n) in mapping]
        if not enforce and len(keep)<=2:
            print("[WARN] Pocas columnas coinciden con la lista blanca → mostrando todas (fallback).")
            return df
        if not keep:
            return df
        return df[keep]
    """))

    read = nbf.v4.new_code_cell(dedent(f"""
    # Si subiste este mismo archivo, descomenta la línea de abajo:
    # FILE_PATH = "{filename_hint}"

    assert 'FILE_PATH' in globals(), "Define FILE_PATH (sube archivo o monta Drive y asigna ruta)."

    raw = read_resilient(FILE_PATH)
    df  = clean_headers(raw)
    df  = normalize_types(df)
    df  = select_allowed(df, enforce=False)

    print("Filas:", len(df), "| Columnas:", len(df.columns))
    df.head(10)
    """))

    metrics = nbf.v4.new_code_cell(dedent("""
    import matplotlib.pyplot as plt
    import pandas as pd

    print("➤ KPIs  | filas =", len(df), "| columnas =", len(df.columns))
    num_cols = df.select_dtypes(include=["number","float64","int64"]).columns.tolist()
    if num_cols:
        sums = df[num_cols].sum(numeric_only=True)
        means= df[num_cols].mean(numeric_only=True)
        display(pd.DataFrame({"sum":sums, "mean":means}))

    cat_col = None
    for c in df.columns:
        if df[c].dtype=="object" and 0 < df[c].nunique(dropna=True) <= 50:
            cat_col=c; break

    if cat_col:
        vc = df[cat_col].astype(str).value_counts().head(15)
        display(vc.to_frame("conteos"))
        plt.figure(figsize=(8,4))
        vc.plot(kind="bar")
        plt.title(f"Top 15 - {cat_col}")
        plt.xlabel(cat_col); plt.ylabel("Conteos")
        plt.tight_layout(); plt.show()
    """))

    return [intro, upload, utils, read, metrics]

def _save_notebook(cells, title, out_path):
    nb = nbf.v4.new_notebook()
    nb["cells"] = cells
    nb["metadata"]["colab"] = {"name": title}
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        nbf.write(nb, f)

def _generate_colab_for_file(filepath: str):
    name = os.path.basename(filepath)
    title = f"Colab - {name}"
    cells = _colab_cells_for_single(name)
    out = os.path.join(COLAB_OUT_DIR, f"{os.path.splitext(name)[0]}.ipynb")
    _save_notebook(cells, title, out)
    return out

# ========= REEMPLAZADO: COMBINADO con alineación + sin NaN + cobertura =========
def _generate_colab_combined(filepaths: list[str]):
    title = "Colab - COMBINADO (todos los archivos)"
    intro = nbf.v4.new_markdown_cell(dedent("""
    ## 📦 Modo combinado
    Sube **varios** archivos o monta Drive, y el notebook:
    - concatenará todos,
    - aplicará limpieza/mapeo,
    - **alineará columnas** al esquema canónico y **evitará NaN**,
    - mostrará KPIs y una gráfica categórica,
    - e imprimirá un **reporte de cobertura** por archivo/columna.
    """))

    utils = _colab_cells_for_single("combined")[2]  # reutilizamos utilidades

    read = nbf.v4.new_code_cell(dedent("""
    from io import BytesIO
    import numpy as np
    import pandas as pd

    frames = []
    names  = []
    try:
        from google.colab import files  # noqa
        print("→ Sube varios archivos (Ctrl/Cmd + click).")
        uploaded = files.upload()
        for name, data in uploaded.items():
            open(name, "wb").write(data)
            tmp = read_resilient(name)
            tmp = clean_headers(tmp)
            tmp = normalize_types(tmp)
            # Recupera lo que se pueda (no estricto)
            tmp = select_allowed(tmp, enforce=False)
            # Alinear al esquema canónico y evitar NaN desde el origen
            tmp = tmp.reindex(columns=ALLOWED_FIELDS, fill_value="")
            frames.append(tmp)
            names.append(name)
    except Exception:
        print("Upload Colab no disponible. Alternativa: monta Drive y usa 'paths'.")

    # Alternativa con Drive:
    # from google.colab import drive
    # drive.mount('/content/drive')
    # paths = ['/content/drive/MyDrive/a.csv', '/content/drive/MyDrive/b.xlsx']
    # for p in paths:
    #     tmp = read_resilient(p); tmp = clean_headers(tmp); tmp = normalize_types(tmp)
    #     tmp = select_allowed(tmp, enforce=False)
    #     tmp = tmp.reindex(columns=ALLOWED_FIELDS, fill_value="")
    #     frames.append(tmp); names.append(p)

    assert frames, "No se cargaron archivos. Usa subida múltiple o Drive."

    # 🧾 Reporte de cobertura por archivo/columna
    cov_rows = []
    for df_i, nm in zip(frames, names):
        coverage = {c: bool(df_i[c].astype(str).replace('', np.nan).dropna().size) for c in ALLOWED_FIELDS}
        coverage["archivo"] = nm
        cov_rows.append(coverage)
    coverage_df = pd.DataFrame(cov_rows).set_index("archivo")
    print("Cobertura por columna (True = columna con datos en el archivo):")
    display(coverage_df)

    # 🔗 Concatenar ya alineados y limpiar NaN residuales
    df = pd.concat(frames, ignore_index=True, sort=False)
    df = df.reindex(columns=ALLOWED_FIELDS, fill_value="")
    df = df.replace({np.nan: ""})

    print("Filas:", len(df), "| Columnas:", len(df.columns))
    df.head(20)
    """))

    metrics = _colab_cells_for_single("combined")[-1]  # misma celda de métricas

    out = os.path.join(COLAB_OUT_DIR, "COMBINADO.ipynb")
    _save_notebook([intro, utils, read, metrics], title, out)
    return out

# ===========================================================

def load_data():
    """Lee un archivo o concatena todos los CSV/XLS de una carpeta. Imprime por archivo."""
    global DF_CACHE, FILES_LOADED
    p = DATA_PATH
    FILES_LOADED, frames = [], []

    generated_notebooks = []  # NUEVO: track para Colabs

    def _read_and_collect(fp: str):
        raw = _read_one(fp)
        raw = _clean_and_harmonize_headers(raw)
        norm = _normalize_types(raw)
        sel  = select_allowed_columns(norm)
        frames.append(sel)
        _print_dataframe(sel, os.path.basename(fp))

        # ==== NUEVO: generar un Colab por archivo ====
        if GENERATE_COLABS:
            try:
                nb = _generate_colab_for_file(fp)
                generated_notebooks.append(nb)
            except Exception as e:
                print(f"[WARN] No se pudo generar Colab para {fp}: {e}")

    if os.path.isdir(p):
        files = [os.path.join(p, f) for f in os.listdir(p)
                 if f.lower().endswith((".csv", ".xlsx", ".xls"))]
        FILES_LOADED = sorted(files)
        for fp in FILES_LOADED:
            try:
                _read_and_collect(fp)
            except Exception as e:
                print(f"[WARN] Error leyendo {fp}: {e}")
        DF_CACHE = pd.concat(frames, ignore_index=True, sort=False) if frames else pd.DataFrame()
    else:
        if os.path.exists(p):
            abs_file = os.path.abspath(p)
            try:
                _read_and_collect(abs_file)
                FILES_LOADED.append(abs_file)
            except Exception as e:
                print(f"[WARN] Error leyendo {abs_file}: {e}")
            if AGGREGATE_SIBLINGS:
                folder = os.path.dirname(abs_file) or "."
                siblings = [os.path.join(folder, f) for f in os.listdir(folder)
                            if f.lower().endswith((".csv", ".xlsx", ".xls"))]
                for fp in sorted(set(os.path.abspath(s) for s in siblings) - {abs_file}):
                    try:
                        _read_and_collect(fp)
                        FILES_LOADED.append(fp)
                    except Exception as e:
                        print(f"[WARN] Error leyendo {fp}: {e}")
            DF_CACHE = pd.concat(frames, ignore_index=True, sort=False) if frames else pd.DataFrame()
        else:
            DF_CACHE = pd.DataFrame()

    # ==== NUEVO: Colab combinado ====
    if GENERATE_COLABS and FILES_LOADED:
        try:
            nb = _generate_colab_combined(FILES_LOADED)
            generated_notebooks.append(nb)
        except Exception as e:
            print(f"[WARN] No se pudo generar Colab combinado: {e}")

    print("────────────────────────────────────────")
    print(f"[DATA] Origen: {DATA_PATH} {'(carpeta)' if os.path.isdir(DATA_PATH) else '(archivo)'}")
    if FILES_LOADED:
        print(f"[DATA] Archivos leídos ({len(FILES_LOADED)}):")
        for fp in sorted(set(FILES_LOADED)):
            print(f"   • {os.path.basename(fp)}")
    else:
        print("[DATA] No se encontraron archivos compatibles.")
    print(f"[DATA] DF global → Filas: {len(DF_CACHE)} | Columnas: {len(DF_CACHE.columns)}")
    if not DF_CACHE.empty:
        print(f"[DATA] Columnas activas: {list(DF_CACHE.columns)}")
    # ==== NUEVO: log Colabs generados ====
    if GENERATE_COLABS:
        print(f"[COLAB] Notebooks generados en: {os.path.abspath(COLAB_OUT_DIR)}")
    print("────────────────────────────────────────")

# ================== Métricas y API ==================
def choose_categorical_column(df: pd.DataFrame):
    for c in ["categoria", "estado", "area", "Área", "Categoria", "Categoría"]:
        if c in df.columns:
            return c
    candidates = [c for c in df.columns if df[c].dtype == "object"]
    for c in candidates:
        u = df[c].nunique(dropna=True)
        if 0 < u <= 50:
            return c
    return candidates[0] if candidates else None

def build_summary(df: pd.DataFrame):
    if df.empty:
        return {"kpis": {"rows": 0, "columns": 0},
                "numeric_summaries": [], "category_breakdown": None,
                "columns": [], "preview_rows": []}
    display = df.copy()
    for c in display.columns:
        display[c] = display[c].map(to_json_safe)

    numeric_cols = df.select_dtypes(include=["number", "float64", "int64"]).columns.tolist()
    chosen_cat   = choose_categorical_column(display)
    total_rows = int(len(df)); total_cols = int(df.shape[1])

    numeric_summaries = []
    if numeric_cols:
        sums  = df[numeric_cols].sum(numeric_only=True)
        means = df[numeric_cols].mean(numeric_only=True)
        for c in numeric_cols:
            s, m = sums.get(c, float("nan")), means.get(c, float("nan"))
            numeric_summaries.append({
                "column": str(c),
                "sum": None if pd.isna(s) else float(s),
                "mean": None if pd.isna(m) else float(m)
            })

    category_breakdown = None
    if chosen_cat is not None:
        counts = display[chosen_cat].astype(str).value_counts()
        total = counts.sum()
        labels = counts.index.tolist()
        values = counts.values.tolist()
        percentages = [(v/total)*100 if total else 0 for v in values]
        category_breakdown = {"column": str(chosen_cat),
                              "labels": labels,
                              "counts": [int(v) for v in values],
                              "percentages": [round(p, 2) for p in percentages]}

    # ====== LÍNEA AJUSTADA: evitar NaN en la vista previa ======
    preview_rows = display.fillna("").head(10).to_dict(orient="records")
    # ===========================================================

    columns = [str(c) for c in display.columns.tolist()]

    return {"kpis": {"rows": total_rows, "columns": total_cols},
            "numeric_summaries": numeric_summaries,
            "category_breakdown": category_breakdown,
            "columns": columns,
            "preview_rows": preview_rows}

def _first_date_col(df: pd.DataFrame):
    for c in df.columns:
        if "fecha" in str(c).lower():
            return c
    for c in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[c]):
            return c
    return None

def _parse_front_date(s):
    if not s:
        return None
    try:
        return pd.to_datetime(s).date()
    except Exception:
        pass
    try:
        return pd.to_datetime(s, dayfirst=True).date()
    except Exception:
        return None

def apply_filters(df: pd.DataFrame, start=None, end=None, area=None, categoria=None):
    if df.empty:
        return df
    out = df.copy()
    date_col = _first_date_col(out)
    area_col = "area" if "area" in out.columns else None
    cat_col  = "categoria" if "categoria" in out.columns else None

    sdate = _parse_front_date(start); edate = _parse_front_date(end)
    if date_col and (sdate or edate):
        def _as_date(x):
            if isinstance(x, date):
                return x
            try:
                return pd.to_datetime(x, dayfirst=True).date()
            except Exception:
                return None
        if sdate:
            out = out[out[date_col].apply(_as_date) >= sdate]
        if edate:
            out = out[out[date_col].apply(_as_date) <= edate]

    if area and area_col and area_col in out.columns:
        out = out[out[area_col].astype(str) == str(area)]
    if categoria and cat_col and cat_col in out.columns:
        out = out[out[cat_col].astype(str) == str(categoria)]
    return out

# ------------------- Rutas -------------------
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/reload", methods=["POST"])
def api_reload():
    try:
        load_data()
        return jsonify({"ok": True, "rows": int(len(DF_CACHE))})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/options")
def api_options():
    df = DF_CACHE
    areas = []; categorias = []
    if not df.empty:
        if "area" in df.columns:
            areas = df["area"].dropna().astype(str).sort_values().unique().tolist()
        if "categoria" in df.columns:
            categorias = df["categoria"].dropna().astype(str).sort_values().unique().tolist()
    return jsonify(json_safe_obj({"areas": areas, "categorias": categorias}))

@app.route("/api/metrics")
def api_metrics():
    try:
        start = request.args.get("start"); end = request.args.get("end")
        area  = request.args.get("area") or None
        cat   = request.args.get("categoria") or None

        df = apply_filters(DF_CACHE, start, end, area, cat)
        df = select_allowed_columns(df)
        summary = build_summary(df)

        print("────────────────────────────────────────")
        print("[QUERY] /api/metrics")
        print(f"        filtros → start={start}  end={end}  area={area}  categoria={cat}")
        print(f"        filas={summary['kpis']['rows']}  columnas={summary['kpis']['columns']}")
        if summary["category_breakdown"]:
            print(f"        categórica: {summary['category_breakdown']['column']}")
        if summary["numeric_summaries"]:
            head = summary["numeric_summaries"][:5]
            print(f"        num cols (top5): {[x['column'] for x in head]}")
        print("────────────────────────────────────────")

        return jsonify(json_safe_obj(summary))
    except Exception as e:
        return jsonify({"error": str(e)}), 400

# ---- Handlers globales ----
@app.errorhandler(HTTPException)
def handle_http_exc(e):
    if request.path.startswith("/api/"):
        return jsonify({"error": e.description, "code": e.code}), e.code
    return e

@app.errorhandler(Exception)
def handle_uncaught_exc(e):
    if request.path.startswith("/api/"):
        return jsonify({"error": str(e), "code": 500}), 500
    raise e

if __name__ == "__main__":
    print(f"→ Cargando datos desde: {DATA_PATH} "
          f"{'(carpeta)' if os.path.isdir(DATA_PATH) else '(archivo)'} | Hoja: {SHEET_NAME or '[primera]'}")
    if not os.path.isdir(DATA_PATH) and not AGGREGATE_SIBLINGS:
        print("→ Consejo: AGGREGATE_SIBLINGS=1 para leer también los archivos vecinos del mismo folder.")
    load_data()
    app.run(host="0.0.0.0", port=8000, debug=True)
