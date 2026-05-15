# =============================================================================
#  Distribuidor automático y equitativo de guardias médicas
#  --------------------------------------------------------------------------
#  Aplicación Streamlit con optimización CP-SAT (Google OR-Tools).
#
#  Pensada para un servicio hospitalario real, con múltiples especialidades
#  y necesidad de reparto justo, transparente y reproducible.
#
#  Autor: generado para uso clínico (Streamlit Cloud compatible).
# =============================================================================

import streamlit as st
import pandas as pd
import numpy as np
from datetime import date, timedelta, datetime
from io import BytesIO
from collections import defaultdict
import calendar as pycal

import plotly.express as px
import plotly.graph_objects as go

from ortools.sat.python import cp_model


# =============================================================================
#  CONFIGURACIÓN GLOBAL DE LA PÁGINA
# =============================================================================
st.set_page_config(
    page_title="Distribuidor de Guardias Médicas",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =============================================================================
#  ESTILOS CSS
# =============================================================================
CUSTOM_CSS = """
<style>
:root {
    --primary: #4F6BED;
    --primary-dark: #3852C4;
    --accent: #7C5CFF;
    --soft-bg: #F6F8FC;
    --card-bg: #FFFFFF;
    --text-muted: #6C7A93;
    --border: #E3E8F3;
    --success: #16A34A;
    --warning: #F59E0B;
    --danger:  #DC2626;
}

/* Cabecera principal */
.app-header {
    background: linear-gradient(135deg, #4F6BED 0%, #7C5CFF 100%);
    padding: 1.6rem 2rem;
    border-radius: 14px;
    color: white;
    margin-bottom: 1.4rem;
    box-shadow: 0 6px 18px rgba(79, 107, 237, 0.25);
}
.app-header h1 { color: white; margin: 0; font-size: 1.8rem; }
.app-header p  { color: #E0E6FF; margin: 0.3rem 0 0 0; font-size: 0.95rem; }

/* Tarjetas KPI */
.kpi-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
    gap: 0.9rem;
    margin-bottom: 1rem;
}
.kpi-card {
    background: var(--card-bg);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1rem 1.2rem;
    box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
    border-left: 4px solid var(--primary);
}
.kpi-card .kpi-label {
    color: var(--text-muted);
    font-size: 0.78rem;
    text-transform: uppercase;
    letter-spacing: 0.5px;
    margin: 0;
}
.kpi-card .kpi-value {
    color: #1E293B;
    font-size: 1.6rem;
    font-weight: 700;
    margin: 0.2rem 0 0 0;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] { gap: 6px; }
.stTabs [data-baseweb="tab"] {
    background-color: #EEF1FA;
    border-radius: 10px 10px 0 0;
    padding: 8px 18px;
    font-weight: 500;
}
.stTabs [aria-selected="true"] {
    background-color: var(--primary) !important;
    color: white !important;
}

/* Avisos */
.alert {
    padding: 0.9rem 1.1rem;
    border-radius: 10px;
    margin: 0.6rem 0;
    border-left: 4px solid var(--primary);
    background: #EEF1FA;
}
.alert.warning { border-left-color: var(--warning); background: #FFF7E6; }
.alert.success { border-left-color: var(--success); background: #E6F7EC; }
.alert.danger  { border-left-color: var(--danger);  background: #FDECEC; }

/* Calendario */
.calendar-wrap { overflow-x: auto; }
.calendar-table {
    width: 100%;
    border-collapse: separate;
    border-spacing: 4px;
    table-layout: fixed;
}
.calendar-table th {
    background: var(--primary);
    color: white;
    padding: 8px;
    border-radius: 6px;
    font-weight: 600;
    font-size: 0.85rem;
}
.calendar-table td {
    background: white;
    border: 1px solid var(--border);
    border-radius: 8px;
    min-height: 92px;
    height: 92px;
    vertical-align: top;
    padding: 6px;
    font-size: 0.78rem;
    position: relative;
}
.cal-empty   { background: #FAFBFE !important; border-style: dashed !important; }
.cal-day-num {
    font-weight: 700;
    color: #1E293B;
    font-size: 0.92rem;
    display: inline-block;
    margin-bottom: 4px;
}
.cal-badge {
    display: inline-block;
    font-size: 0.62rem;
    padding: 1px 5px;
    border-radius: 4px;
    margin-left: 4px;
    color: white;
    vertical-align: middle;
}
.badge-fri { background: #F59E0B; }
.badge-wkd { background: #7C5CFF; }
.badge-hol { background: #DC2626; }
.cal-name {
    display: block;
    margin-top: 2px;
    padding: 2px 4px;
    background: #EEF1FA;
    border-radius: 4px;
    font-size: 0.72rem;
    color: #1E293B;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
}

/* Pequeños retoques */
section[data-testid="stSidebar"] { background: var(--soft-bg); }
hr { margin: 1rem 0 !important; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# =============================================================================
#  CONSTANTES
# =============================================================================
WEEKDAY_SHORT_ES = ["Lun", "Mar", "Mié", "Jue", "Vie", "Sáb", "Dom"]
WEEKDAY_FULL_ES  = ["Lunes", "Martes", "Miércoles", "Jueves",
                    "Viernes", "Sábado", "Domingo"]
MONTH_NAMES_ES = ["Enero", "Febrero", "Marzo", "Abril", "Mayo", "Junio",
                  "Julio", "Agosto", "Septiembre", "Octubre",
                  "Noviembre", "Diciembre"]

DAY_TYPES = ["weekday", "friday", "weekend", "holiday"]
DAY_TYPE_LABELS = {
    "weekday": "Laborable (L–J)",
    "friday":  "Viernes",
    "weekend": "Fin de semana",
    "holiday": "Festivo",
}
DAY_TYPE_BADGE_CLASS = {
    "weekday": None,
    "friday":  "badge-fri",
    "weekend": "badge-wkd",
    "holiday": "badge-hol",
}
DAY_TYPE_BADGE_TEXT = {
    "friday":  "VIE",
    "weekend": "FDS",
    "holiday": "FEST",
}


# =============================================================================
#  FUNCIONES AUXILIARES
# =============================================================================
def classify_day(d: date, holidays: set) -> str:
    """Clasifica un día en una de las 4 categorías.
    Prioridad: festivo > fin de semana > viernes > laborable.
    """
    if d in holidays:
        return "holiday"
    wd = d.weekday()
    if wd in (5, 6):
        return "weekend"
    if wd == 4:
        return "friday"
    return "weekday"


def parse_dates_string(s: str) -> set:
    """Convierte una cadena en un conjunto de fechas.
    Acepta:
      - Fechas sueltas:           2025-01-15
      - Rangos con dos puntos:    2025-01-15:2025-01-20
      - Combinadas con comas:     2025-01-15,2025-02-01:2025-02-05
    """
    if not s or not str(s).strip() or str(s).lower() == "nan":
        return set()
    out = set()
    for part in str(s).replace(" ", "").split(","):
        if not part:
            continue
        try:
            if ":" in part:
                a, b = part.split(":")
                d0 = datetime.strptime(a, "%Y-%m-%d").date()
                d1 = datetime.strptime(b, "%Y-%m-%d").date()
                if d0 > d1:
                    d0, d1 = d1, d0
                d = d0
                while d <= d1:
                    out.add(d)
                    d += timedelta(days=1)
            else:
                out.add(datetime.strptime(part, "%Y-%m-%d").date())
        except ValueError:
            # se ignoran las fechas mal escritas
            continue
    return out


def dates_to_string(dates_set: set) -> str:
    """Serializa un conjunto de fechas a cadena `YYYY-MM-DD,YYYY-MM-DD,...`."""
    if not dates_set:
        return ""
    return ",".join(d.isoformat() for d in sorted(dates_set))


def build_period_days(start: date, end: date, holidays: set,
                      guards_weekday: int, guards_friday: int,
                      guards_weekend: int, guards_holiday: int) -> list:
    """Genera la lista de días del periodo con su tipo y nº de adjuntos requeridos."""
    days = []
    needed_by_type = {
        "weekday": guards_weekday,
        "friday":  guards_friday,
        "weekend": guards_weekend,
        "holiday": guards_holiday,
    }
    d = start
    while d <= end:
        dtype = classify_day(d, holidays)
        days.append({
            "date":          d,
            "type":          dtype,
            "weekday":       d.weekday(),
            "guards_needed": needed_by_type[dtype],
        })
        d += timedelta(days=1)
    return days


def fortnight_index(d: date, period_start: date, period_end: date) -> int:
    """Devuelve 0 (primera quincena) o 1 (segunda quincena) según el día del periodo."""
    total = (period_end - period_start).days + 1
    pos   = (d - period_start).days
    return 0 if pos < total / 2 else 1


# =============================================================================
#  ESTADO DE SESIÓN
# =============================================================================
def init_session_state():
    """Inicializa el estado de sesión con valores por defecto."""
    if "physicians_df" not in st.session_state:
        st.session_state.physicians_df = pd.DataFrame(
            [
                {"Nombre": "Dr. García", "Especialidad": "Cardiología",
                 "Vacaciones": "", "Guardias_Deseadas": 5},
                {"Nombre": "Dra. López", "Especialidad": "Medicina Interna",
                 "Vacaciones": "", "Guardias_Deseadas": 5},
                {"Nombre": "Dr. Martínez", "Especialidad": "Neumología",
                 "Vacaciones": "", "Guardias_Deseadas": 5},
                {"Nombre": "Dra. Pérez", "Especialidad": "Medicina Interna",
                 "Vacaciones": "", "Guardias_Deseadas": 5},
                {"Nombre": "Dr. Sánchez", "Especialidad": "Endocrinología",
                 "Vacaciones": "", "Guardias_Deseadas": 5},
                {"Nombre": "Dra. Ramírez", "Especialidad": "Cardiología",
                 "Vacaciones": "", "Guardias_Deseadas": 5},
            ]
        )
    if "holidays" not in st.session_state:
        st.session_state.holidays = []
    if "solution" not in st.session_state:
        st.session_state.solution = None
    if "solution_meta" not in st.session_state:
        st.session_state.solution_meta = None


init_session_state()


# =============================================================================
#  CABECERA
# =============================================================================
st.markdown(
    """
    <div class="app-header">
        <h1>🏥 Distribuidor de Guardias Médicas</h1>
        <p>Reparto justo, transparente y reproducible mediante optimización CP-SAT (OR-Tools)</p>
    </div>
    """,
    unsafe_allow_html=True,
)


# =============================================================================
#  SIDEBAR: PARÁMETROS DEL PERIODO Y DE LA OPTIMIZACIÓN
# =============================================================================
with st.sidebar:
    st.header("⚙️ Parámetros")

    st.subheader("📅 Periodo")
    today = date.today()
    default_start = date(today.year, today.month, 1)
    # último día del mes actual
    last_day = pycal.monthrange(today.year, today.month)[1]
    default_end = date(today.year, today.month, last_day)

    period_start = st.date_input(
        "Fecha de inicio", value=default_start, format="YYYY-MM-DD")
    period_end = st.date_input(
        "Fecha de fin",    value=default_end,   format="YYYY-MM-DD")

    if period_end < period_start:
        st.error("La fecha final debe ser posterior a la inicial.")

    st.subheader("👥 Cobertura diaria")
    guards_weekday = st.number_input(
        "Adjuntos por guardia (L–J)", min_value=1, max_value=10, value=1, step=1)
    guards_friday = st.number_input(
        "Adjuntos por guardia (Viernes)", min_value=1, max_value=10, value=1, step=1)
    guards_weekend = st.number_input(
        "Adjuntos por guardia (Sáb–Dom)", min_value=1, max_value=10, value=1, step=1)
    guards_holiday = st.number_input(
        "Adjuntos por guardia (Festivos)", min_value=1, max_value=10, value=1, step=1)

    st.subheader("🔒 Restricciones")
    min_rest = st.number_input(
        "Días mínimos de descanso entre guardias",
        min_value=0, max_value=10, value=2, step=1,
        help="Si pones 2, entre dos guardias del mismo adjunto habrá al menos 2 días libres.")
    max_guards_per_phys = st.number_input(
        "Máx. guardias por adjunto en el periodo",
        min_value=1, max_value=31, value=8, step=1)
    no_same_specialty = st.checkbox(
        "Impedir que coincidan adjuntos de la misma especialidad",
        value=False)

    st.subheader("🧮 Pesos del objetivo (avanzado)")
    w_total    = st.slider("Equilibrio total de guardias",       1, 200, 100)
    w_weekend  = st.slider("Equilibrio finde / festivo",         1, 200,  80)
    w_friday   = st.slider("Equilibrio viernes",                 1, 200,  50)
    w_weekday  = st.slider("Equilibrio laborables",              1, 200,  30)
    w_fortn    = st.slider("Equilibrio entre quincenas",         1, 200,  40)
    w_desired  = st.slider("Adherencia a guardias deseadas",     0, 200,  30)

    st.subheader("⏱️ Solver")
    time_limit = st.slider(
        "Tiempo máximo de búsqueda (segundos)",
        min_value=5, max_value=180, value=30, step=5)
    n_workers = st.slider(
        "Núcleos de búsqueda paralela", min_value=1, max_value=8, value=4)

    st.divider()
    st.caption("💡 Edita los adjuntos y festivos en las pestañas de la derecha.")


# =============================================================================
#  CUERPO PRINCIPAL — TABS
# =============================================================================
tab_phys, tab_holidays, tab_run, tab_dash, tab_export = st.tabs(
    ["👥 Adjuntos", "🎉 Festivos", "🚀 Optimizar",
     "📊 Dashboard", "📤 Exportar"])


# -----------------------------------------------------------------------------
#  TAB 1 – ADJUNTOS
# -----------------------------------------------------------------------------
with tab_phys:
    st.subheader("Plantilla de adjuntos")
    st.markdown(
        """
        Puedes **introducir los adjuntos manualmente** en la tabla, o
        **subir un Excel** con el formato sugerido.
        El campo *Vacaciones* admite fechas sueltas separadas por comas y rangos con `:`
        (p. ej. `2025-08-01:2025-08-15,2025-12-24`).
        """
    )

    col_up1, col_up2 = st.columns([1, 1])
    with col_up1:
        uploaded = st.file_uploader(
            "📂 Subir Excel de adjuntos",
            type=["xlsx", "xls"],
            help="Hoja con columnas: Nombre, Especialidad, Vacaciones, Guardias_Deseadas")
        if uploaded is not None:
            try:
                df_up = pd.read_excel(uploaded)
                required_cols = {"Nombre", "Especialidad"}
                if not required_cols.issubset(df_up.columns):
                    st.error(
                        f"El archivo debe contener al menos las columnas: {required_cols}")
                else:
                    if "Vacaciones" not in df_up.columns:
                        df_up["Vacaciones"] = ""
                    if "Guardias_Deseadas" not in df_up.columns:
                        df_up["Guardias_Deseadas"] = 5
                    df_up["Vacaciones"] = df_up["Vacaciones"].fillna("").astype(str)
                    df_up["Guardias_Deseadas"] = pd.to_numeric(
                        df_up["Guardias_Deseadas"], errors="coerce").fillna(5).astype(int)
                    st.session_state.physicians_df = df_up[
                        ["Nombre", "Especialidad", "Vacaciones", "Guardias_Deseadas"]
                    ].reset_index(drop=True)
                    st.success(f"✅ Cargados {len(df_up)} adjuntos.")
            except Exception as e:
                st.error(f"Error leyendo el archivo: {e}")

    with col_up2:
        # Plantilla descargable
        template_df = pd.DataFrame({
            "Nombre": ["Dr. Ejemplo Uno", "Dra. Ejemplo Dos"],
            "Especialidad": ["Cardiología", "Medicina Interna"],
            "Vacaciones": ["2025-01-05:2025-01-12,2025-02-10", ""],
            "Guardias_Deseadas": [5, 4],
        })
        buf = BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as writer:
            template_df.to_excel(writer, index=False, sheet_name="Adjuntos")
            pd.DataFrame({"Fecha": ["2025-01-01", "2025-01-06"]}).to_excel(
                writer, index=False, sheet_name="Festivos")
        st.download_button(
            "📥 Descargar plantilla Excel",
            data=buf.getvalue(),
            file_name="plantilla_adjuntos.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True)

    st.markdown("---")

    edited = st.data_editor(
        st.session_state.physicians_df,
        num_rows="dynamic",
        use_container_width=True,
        column_config={
            "Nombre":            st.column_config.TextColumn(required=True),
            "Especialidad":      st.column_config.TextColumn(required=True),
            "Vacaciones":        st.column_config.TextColumn(
                help="YYYY-MM-DD separadas por comas, o rangos con ':'"),
            "Guardias_Deseadas": st.column_config.NumberColumn(
                min_value=0, max_value=31, step=1,
                help="Número objetivo de guardias en el periodo"),
        },
        key="phys_editor",
    )
    st.session_state.physicians_df = edited

    # --- Vista rápida de vacaciones por adjunto ---
    with st.expander("🗓️ Vista previa de vacaciones detectadas"):
        for _, row in edited.iterrows():
            dates = parse_dates_string(row.get("Vacaciones", ""))
            if dates:
                st.write(
                    f"**{row['Nombre']}** ({row['Especialidad']}): "
                    f"{len(dates)} días bloqueados → "
                    f"{', '.join(d.isoformat() for d in sorted(dates))}")
            else:
                st.write(f"**{row['Nombre']}** ({row['Especialidad']}): sin vacaciones definidas.")


# -----------------------------------------------------------------------------
#  TAB 2 – FESTIVOS
# -----------------------------------------------------------------------------
with tab_holidays:
    st.subheader("Festivos del periodo")
    st.markdown(
        "Añade los días que se contabilizan como **festivo**. "
        "Un viernes festivo se clasifica como *festivo* (la categoría más restrictiva)."
    )

    col_h1, col_h2 = st.columns([1, 1])
    with col_h1:
        new_holiday = st.date_input(
            "Añadir festivo concreto", value=period_start,
            min_value=period_start, max_value=period_end,
            format="YYYY-MM-DD", key="new_holiday_input")
        if st.button("➕ Añadir festivo", use_container_width=True):
            if new_holiday not in st.session_state.holidays:
                st.session_state.holidays.append(new_holiday)
                st.success(f"Añadido: {new_holiday.isoformat()}")
            else:
                st.info("Ese día ya estaba marcado como festivo.")

    with col_h2:
        holiday_text = st.text_area(
            "O pegar varias fechas (una por línea o coma-separadas)",
            placeholder="2025-01-01\n2025-01-06,2025-04-18",
            height=120)
        if st.button("📋 Importar lista", use_container_width=True):
            text_clean = holiday_text.replace("\n", ",")
            parsed = parse_dates_string(text_clean)
            added = 0
            for d in parsed:
                if d not in st.session_state.holidays:
                    st.session_state.holidays.append(d)
                    added += 1
            st.success(f"Añadidos {added} festivos nuevos.")

    if st.session_state.holidays:
        st.markdown("**Festivos definidos:**")
        hcols = st.columns(4)
        for i, h in enumerate(sorted(st.session_state.holidays)):
            with hcols[i % 4]:
                if st.button(f"❌ {h.isoformat()}", key=f"del_h_{h}"):
                    st.session_state.holidays.remove(h)
                    st.rerun()
    else:
        st.info("Aún no hay festivos definidos.")


# =============================================================================
#  MODELO DE OPTIMIZACIÓN
# =============================================================================
def solve_guard_schedule(physicians, days, params):
    """Resuelve el problema de asignación con CP-SAT.

    Parámetros
    ----------
    physicians : list[dict]
        Cada dict con keys: name, specialty, unavailable (set[date]),
        desired_guards (int|None).
    days : list[dict]
        Cada dict con keys: date, type, guards_needed.
    params : dict
        min_rest, max_guards, no_same_specialty, time_limit, n_workers
        y los pesos del objetivo: w_total, w_weekend, w_friday, w_weekday,
        w_fortn, w_desired.

    Devuelve
    --------
    dict con keys:
        status, status_str, solver, assignments (dict[date, list[str]]),
        diagnostics (list[str])
    """
    model = cp_model.CpModel()

    n_phys = len(physicians)
    n_days = len(days)

    # -------------------------------------------------------------------
    # Variables de decisión
    # -------------------------------------------------------------------
    x = {}
    for d in range(n_days):
        for p in range(n_phys):
            x[d, p] = model.NewBoolVar(f"x_d{d}_p{p}")

    # -------------------------------------------------------------------
    # RESTRICCIONES DURAS
    # -------------------------------------------------------------------

    # H1. Cobertura exacta diaria
    for d in range(n_days):
        model.Add(sum(x[d, p] for p in range(n_phys)) == days[d]["guards_needed"])

    # H2. No asignar en días de vacaciones / bloqueos
    for p in range(n_phys):
        unavailable = physicians[p]["unavailable"]
        for d in range(n_days):
            if days[d]["date"] in unavailable:
                model.Add(x[d, p] == 0)

    # H3. Descanso mínimo entre guardias
    min_rest = max(0, int(params.get("min_rest", 0)))
    window = min_rest + 1
    if window >= 2:
        for p in range(n_phys):
            for d in range(n_days - window + 1):
                model.Add(sum(x[d + k, p] for k in range(window)) <= 1)

    # H4. Tope máximo de guardias por adjunto en el periodo
    max_guards = int(params.get("max_guards", n_days))
    for p in range(n_phys):
        model.Add(sum(x[d, p] for d in range(n_days)) <= max_guards)

    # H5. Incompatibilidad por especialidad (si está activada)
    if params.get("no_same_specialty", False):
        spec_groups = defaultdict(list)
        for p in range(n_phys):
            spec_groups[physicians[p]["specialty"]].append(p)
        for spec, phys_list in spec_groups.items():
            if len(phys_list) > 1:
                for d in range(n_days):
                    model.Add(sum(x[d, p] for p in phys_list) <= 1)

    # -------------------------------------------------------------------
    # RESTRICCIONES BLANDAS – Términos del objetivo
    # -------------------------------------------------------------------
    objective_terms = []

    # Total de guardias por adjunto
    total_per_phys = [sum(x[d, p] for d in range(n_days)) for p in range(n_phys)]

    # S1. Equilibrio total → minimizar (max - min)
    total_max = model.NewIntVar(0, n_days, "total_max")
    total_min = model.NewIntVar(0, n_days, "total_min")
    for p in range(n_phys):
        model.Add(total_per_phys[p] <= total_max)
        model.Add(total_per_phys[p] >= total_min)
    objective_terms.append(int(params["w_total"]) * (total_max - total_min))

    # S2. Equilibrio por tipo de día (laborable, viernes, finde, festivo)
    type_indices = {dt: [d for d in range(n_days) if days[d]["type"] == dt]
                    for dt in DAY_TYPES}
    type_weight = {
        "weekday": int(params["w_weekday"]),
        "friday":  int(params["w_friday"]),
        "weekend": int(params["w_weekend"]),
        "holiday": int(params["w_weekend"]),  # festivos pesan como finde
    }
    for dt in DAY_TYPES:
        if not type_indices[dt]:
            continue
        counts = [sum(x[d, p] for d in type_indices[dt]) for p in range(n_phys)]
        tmax = model.NewIntVar(0, n_days, f"max_{dt}")
        tmin = model.NewIntVar(0, n_days, f"min_{dt}")
        for p in range(n_phys):
            model.Add(counts[p] <= tmax)
            model.Add(counts[p] >= tmin)
        objective_terms.append(type_weight[dt] * (tmax - tmin))

    # S3. Equilibrio entre quincenas (primera vs segunda mitad del periodo)
    mid = n_days // 2
    if mid > 0 and mid < n_days:
        for p in range(n_phys):
            q1 = sum(x[d, p] for d in range(mid))
            q2 = sum(x[d, p] for d in range(mid, n_days))
            diff = model.NewIntVar(-n_days, n_days, f"qdiff_{p}")
            model.Add(diff == q1 - q2)
            absd = model.NewIntVar(0, n_days, f"qabs_{p}")
            model.AddAbsEquality(absd, diff)
            objective_terms.append(int(params["w_fortn"]) * absd)

    # S4. Adherencia a guardias deseadas por adjunto
    if int(params["w_desired"]) > 0:
        for p in range(n_phys):
            desired = physicians[p].get("desired_guards")
            if desired is None:
                continue
            diff = model.NewIntVar(-n_days, n_days, f"ddiff_{p}")
            model.Add(diff == total_per_phys[p] - int(desired))
            absd = model.NewIntVar(0, n_days, f"dabs_{p}")
            model.AddAbsEquality(absd, diff)
            objective_terms.append(int(params["w_desired"]) * absd)

    model.Minimize(sum(objective_terms))

    # -------------------------------------------------------------------
    # Resolver
    # -------------------------------------------------------------------
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(params.get("time_limit", 30))
    solver.parameters.num_search_workers = int(params.get("n_workers", 4))

    status = solver.Solve(model)
    status_str = solver.StatusName(status)

    assignments = {}
    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        for d in range(n_days):
            assigned = [physicians[p]["name"] for p in range(n_phys)
                        if solver.Value(x[d, p]) == 1]
            assignments[days[d]["date"]] = assigned

    return {
        "status":      status,
        "status_str":  status_str,
        "solver":      solver,
        "assignments": assignments,
        "objective":   solver.ObjectiveValue() if status in (
            cp_model.OPTIMAL, cp_model.FEASIBLE) else None,
    }


def diagnose_infeasibility(physicians, days, params):
    """Genera mensajes diagnósticos cuando no se encuentra solución."""
    msgs = []
    n_phys = len(physicians)
    n_days = len(days)

    total_guards_needed = sum(d["guards_needed"] for d in days)
    max_capacity = n_phys * int(params["max_guards"])
    if total_guards_needed > max_capacity:
        msgs.append(
            f"❗ El total de guardias requeridas ({total_guards_needed}) supera "
            f"la capacidad máxima del equipo "
            f"({n_phys} adjuntos × {params['max_guards']} guardias = {max_capacity}). "
            "Aumenta el máximo por adjunto o incorpora más adjuntos.")

    # Cobertura mínima posible por día (descontando vacaciones)
    for d in days:
        available = sum(
            1 for p in physicians if d["date"] not in p["unavailable"])
        if available < d["guards_needed"]:
            msgs.append(
                f"❗ El día {d['date'].isoformat()} requiere {d['guards_needed']} "
                f"adjuntos pero solo {available} están disponibles "
                f"(el resto está de vacaciones).")

    # Incompatibilidad por especialidad
    if params.get("no_same_specialty", False):
        specs_per_phys = defaultdict(int)
        for p in physicians:
            specs_per_phys[p["specialty"]] += 1
        for d in days:
            available_specs = set()
            for p in physicians:
                if d["date"] not in p["unavailable"]:
                    available_specs.add(p["specialty"])
            if len(available_specs) < d["guards_needed"]:
                msgs.append(
                    f"❗ El día {d['date'].isoformat()} se necesitan "
                    f"{d['guards_needed']} adjuntos de especialidades distintas, "
                    f"pero solo hay {len(available_specs)} especialidades "
                    "disponibles. Desactiva la incompatibilidad de especialidad "
                    "o añade adjuntos de otras especialidades.")
                break

    # Descanso mínimo demasiado alto
    if params["min_rest"] > 0:
        max_possible = (n_days // (params["min_rest"] + 1)) + 1
        if total_guards_needed > n_phys * max_possible:
            msgs.append(
                f"❗ Con {params['min_rest']} días de descanso mínimo, cada adjunto "
                f"solo puede hacer ~{max_possible} guardias en este periodo. "
                "Reduce el descanso mínimo o el número de adjuntos por día.")

    if not msgs:
        msgs.append(
            "ℹ️ El modelo no encontró solución en el tiempo asignado. "
            "Prueba a aumentar el tiempo máximo del solver, relajar restricciones "
            "(descanso mínimo, incompatibilidad de especialidad) o ampliar el "
            "máximo de guardias por adjunto.")
    return msgs


# -----------------------------------------------------------------------------
#  TAB 3 – EJECUTAR OPTIMIZACIÓN
# -----------------------------------------------------------------------------
with tab_run:
    st.subheader("Ejecutar la optimización")

    # Resumen de configuración
    n_days_period = (period_end - period_start).days + 1
    n_phys_input  = len(st.session_state.physicians_df)
    holidays_set  = set(st.session_state.holidays)

    days = build_period_days(
        period_start, period_end, holidays_set,
        guards_weekday, guards_friday, guards_weekend, guards_holiday)

    total_required = sum(d["guards_needed"] for d in days)

    cols = st.columns(4)
    cols[0].metric("Días del periodo",   n_days_period)
    cols[1].metric("Adjuntos",           n_phys_input)
    cols[2].metric("Festivos",           len(holidays_set))
    cols[3].metric("Guardias totales",   total_required)

    st.markdown("---")

    # Validaciones previas
    can_run = True
    if n_phys_input < 2:
        st.error("Necesitas al menos 2 adjuntos para repartir guardias.")
        can_run = False
    if period_end < period_start:
        can_run = False
    if st.session_state.physicians_df["Nombre"].duplicated().any():
        st.warning("⚠️ Hay nombres duplicados en la lista de adjuntos.")

    # Botón de ejecución
    if st.button("🚀 Generar planificación óptima",
                 type="primary", use_container_width=True,
                 disabled=not can_run):

        with st.spinner("Construyendo el modelo y resolviendo… ⏳"):
            # Preparar los datos
            physicians = []
            for _, row in st.session_state.physicians_df.iterrows():
                name = str(row["Nombre"]).strip()
                spec = str(row["Especialidad"]).strip() or "Sin especialidad"
                vac  = parse_dates_string(row.get("Vacaciones", ""))
                des  = int(row.get("Guardias_Deseadas", 5)) if not pd.isna(
                    row.get("Guardias_Deseadas", 5)) else 5
                if not name:
                    continue
                physicians.append({
                    "name": name,
                    "specialty": spec,
                    "unavailable": vac,
                    "desired_guards": des,
                })

            params = {
                "min_rest":          int(min_rest),
                "max_guards":        int(max_guards_per_phys),
                "no_same_specialty": bool(no_same_specialty),
                "time_limit":        int(time_limit),
                "n_workers":         int(n_workers),
                "w_total":           int(w_total),
                "w_weekend":         int(w_weekend),
                "w_friday":          int(w_friday),
                "w_weekday":         int(w_weekday),
                "w_fortn":           int(w_fortn),
                "w_desired":         int(w_desired),
            }

            result = solve_guard_schedule(physicians, days, params)

        if result["status"] in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            st.session_state.solution = result["assignments"]
            st.session_state.solution_meta = {
                "physicians":   physicians,
                "days":         days,
                "params":       params,
                "period_start": period_start,
                "period_end":   period_end,
                "holidays":     holidays_set,
                "status_str":   result["status_str"],
                "objective":    result["objective"],
                "wall_time":    result["solver"].WallTime(),
            }
            if result["status"] == cp_model.OPTIMAL:
                st.success(
                    f"✅ Solución **óptima** encontrada en "
                    f"{result['solver'].WallTime():.2f} s. "
                    "Revisa la pestaña *Dashboard*.")
            else:
                st.success(
                    f"✅ Solución **factible** encontrada en "
                    f"{result['solver'].WallTime():.2f} s "
                    "(no se garantiza óptima por el tiempo límite). "
                    "Revisa la pestaña *Dashboard*.")
        else:
            st.session_state.solution = None
            st.session_state.solution_meta = None
            st.error(f"❌ No se encontró solución. Estado del solver: "
                     f"`{result['status_str']}`")
            st.markdown("### Posibles causas")
            diag = diagnose_infeasibility(physicians, days, params)
            for m in diag:
                st.markdown(f"- {m}")


# =============================================================================
#  FUNCIONES PARA EL DASHBOARD
# =============================================================================
def build_summary_df(assignments, physicians, days, period_start, period_end):
    """Construye el resumen por adjunto con distintos cortes."""
    rows = []
    days_by_date = {d["date"]: d for d in days}

    for p in physicians:
        name = p["name"]
        counts = {
            "Total": 0, "Laborables": 0, "Viernes": 0,
            "Findes": 0, "Festivos": 0,
            "Quincena 1": 0, "Quincena 2": 0,
        }
        for d, assigned in assignments.items():
            if name not in assigned:
                continue
            counts["Total"] += 1
            dt = days_by_date[d]["type"]
            if dt == "weekday": counts["Laborables"] += 1
            elif dt == "friday":  counts["Viernes"]    += 1
            elif dt == "weekend": counts["Findes"]     += 1
            elif dt == "holiday": counts["Festivos"]   += 1
            q = fortnight_index(d, period_start, period_end)
            if q == 0: counts["Quincena 1"] += 1
            else:      counts["Quincena 2"] += 1

        rows.append({
            "Adjunto":            name,
            "Especialidad":       p["specialty"],
            "Total":              counts["Total"],
            "Deseadas":           p.get("desired_guards"),
            "Desviación":         counts["Total"] - (p.get("desired_guards") or counts["Total"]),
            "Laborables":         counts["Laborables"],
            "Viernes":            counts["Viernes"],
            "Findes":             counts["Findes"],
            "Festivos":           counts["Festivos"],
            "Quincena 1":         counts["Quincena 1"],
            "Quincena 2":         counts["Quincena 2"],
        })

    df = pd.DataFrame(rows).sort_values("Adjunto").reset_index(drop=True)
    return df


def render_calendar_html(assignments, period_start, period_end, holidays):
    """Renderiza el calendario mensual como tabla HTML estilizada."""
    cal_start = period_start - timedelta(days=period_start.weekday())
    cal_end   = period_end + timedelta(days=(6 - period_end.weekday()))

    html = ['<div class="calendar-wrap"><table class="calendar-table">']
    html.append("<tr>" + "".join(f"<th>{n}</th>" for n in WEEKDAY_SHORT_ES) + "</tr>")

    d = cal_start
    while d <= cal_end:
        html.append("<tr>")
        for _ in range(7):
            if d < period_start or d > period_end:
                html.append('<td class="cal-empty"></td>')
            else:
                dtype = classify_day(d, holidays)
                badge_cls = DAY_TYPE_BADGE_CLASS.get(dtype)
                badge_txt = DAY_TYPE_BADGE_TEXT.get(dtype, "")
                badge_html = (f'<span class="cal-badge {badge_cls}">{badge_txt}</span>'
                              if badge_cls else "")
                names = assignments.get(d, [])
                names_html = "".join(
                    f'<span class="cal-name" title="{n}">{n}</span>' for n in names)
                html.append(
                    f'<td><span class="cal-day-num">{d.day}</span>'
                    f'{badge_html}{names_html}</td>')
            d += timedelta(days=1)
        html.append("</tr>")

    html.append("</table></div>")
    return "".join(html)


def fig_total_guards(df):
    fig = px.bar(
        df.sort_values("Total", ascending=True),
        x="Total", y="Adjunto", orientation="h",
        color="Especialidad",
        title="Guardias totales por adjunto",
        text="Total",
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(
        height=max(300, 38 * len(df)),
        margin=dict(l=10, r=10, t=50, b=10),
        plot_bgcolor="white",
    )
    return fig


def fig_breakdown_by_type(df):
    melted = df.melt(
        id_vars=["Adjunto"],
        value_vars=["Laborables", "Viernes", "Findes", "Festivos"],
        var_name="Tipo de día", value_name="Guardias")
    fig = px.bar(
        melted, x="Adjunto", y="Guardias",
        color="Tipo de día", barmode="stack",
        title="Desglose por tipo de día",
        color_discrete_map={
            "Laborables": "#4F6BED",
            "Viernes":    "#F59E0B",
            "Findes":     "#7C5CFF",
            "Festivos":   "#DC2626",
        })
    fig.update_layout(
        height=420, margin=dict(l=10, r=10, t=50, b=10),
        plot_bgcolor="white")
    return fig


def fig_fortnights(df):
    melted = df.melt(
        id_vars=["Adjunto"], value_vars=["Quincena 1", "Quincena 2"],
        var_name="Quincena", value_name="Guardias")
    fig = px.bar(
        melted, x="Adjunto", y="Guardias",
        color="Quincena", barmode="group",
        title="Distribución por quincena",
        color_discrete_map={
            "Quincena 1": "#4F6BED",
            "Quincena 2": "#7C5CFF",
        })
    fig.update_layout(
        height=420, margin=dict(l=10, r=10, t=50, b=10),
        plot_bgcolor="white")
    return fig


# -----------------------------------------------------------------------------
#  TAB 4 – DASHBOARD
# -----------------------------------------------------------------------------
with tab_dash:
    st.subheader("Resultados de la planificación")

    if st.session_state.solution is None:
        st.info("Aún no has generado una planificación. Ve a la pestaña *Optimizar*.")
    else:
        meta = st.session_state.solution_meta
        assignments = st.session_state.solution
        physicians  = meta["physicians"]
        days        = meta["days"]
        ps, pe      = meta["period_start"], meta["period_end"]
        holidays    = meta["holidays"]

        df_summary = build_summary_df(assignments, physicians, days, ps, pe)

        # ---- KPIs ----
        total_assigned = int(df_summary["Total"].sum())
        max_load       = int(df_summary["Total"].max())
        min_load       = int(df_summary["Total"].min())
        spread         = max_load - min_load

        st.markdown(
            f"""
            <div class="kpi-grid">
              <div class="kpi-card"><p class="kpi-label">Adjuntos</p>
                <p class="kpi-value">{len(physicians)}</p></div>
              <div class="kpi-card"><p class="kpi-label">Días planificados</p>
                <p class="kpi-value">{len(days)}</p></div>
              <div class="kpi-card"><p class="kpi-label">Guardias asignadas</p>
                <p class="kpi-value">{total_assigned}</p></div>
              <div class="kpi-card"><p class="kpi-label">Máx · Mín · Δ</p>
                <p class="kpi-value">{max_load} · {min_load} · {spread}</p></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # ---- Alertas de sobrecarga ----
        avg = df_summary["Total"].mean()
        overloaded = df_summary[df_summary["Total"] > avg + 1.5]
        if len(overloaded):
            names = ", ".join(overloaded["Adjunto"].tolist())
            st.markdown(
                f'<div class="alert warning">'
                f'⚠️ <b>Posible sobrecarga</b>: {names} están claramente '
                f'por encima de la media ({avg:.1f}).'
                f'</div>', unsafe_allow_html=True)
        # ---- Alerta de quincenas desequilibradas ----
        df_summary["Δ Q1-Q2"] = (df_summary["Quincena 1"] - df_summary["Quincena 2"]).abs()
        unbalanced = df_summary[df_summary["Δ Q1-Q2"] >= 3]
        if len(unbalanced):
            names = ", ".join(unbalanced["Adjunto"].tolist())
            st.markdown(
                f'<div class="alert warning">'
                f'⚠️ <b>Desequilibrio entre quincenas</b>: {names} tienen '
                f'más de 2 guardias de diferencia entre Q1 y Q2.'
                f'</div>', unsafe_allow_html=True)

        st.markdown("---")

        # ---- Calendario ----
        st.markdown("### 🗓️ Calendario de guardias")
        st.markdown(
            render_calendar_html(assignments, ps, pe, holidays),
            unsafe_allow_html=True)

        st.markdown("---")

        # ---- Tabla resumen ----
        st.markdown("### 📋 Resumen por adjunto")
        st.dataframe(
            df_summary.drop(columns=["Δ Q1-Q2"]),
            use_container_width=True, hide_index=True)

        # ---- Gráficos ----
        st.markdown("### 📈 Gráficos comparativos")
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(fig_total_guards(df_summary), use_container_width=True)
        with c2:
            st.plotly_chart(fig_breakdown_by_type(df_summary), use_container_width=True)

        st.plotly_chart(fig_fortnights(df_summary), use_container_width=True)

        # ---- Información técnica del solver ----
        with st.expander("🔧 Detalle técnico de la optimización"):
            st.write(f"**Estado del solver:** `{meta['status_str']}`")
            st.write(f"**Valor objetivo:** {meta['objective']}")
            st.write(f"**Tiempo de cálculo:** {meta['wall_time']:.2f} s")
            st.write("**Parámetros usados:**")
            st.json(meta["params"])


# =============================================================================
#  FUNCIONES DE EXPORTACIÓN
# =============================================================================
def build_calendar_df(assignments, days):
    """DataFrame con el calendario en formato largo (1 fila por día)."""
    max_g = max((len(v) for v in assignments.values()), default=1)
    rows = []
    for d in days:
        assigned = assignments.get(d["date"], [])
        row = {
            "Fecha":     d["date"].isoformat(),
            "Día":       WEEKDAY_FULL_ES[d["weekday"]],
            "Tipo":      DAY_TYPE_LABELS[d["type"]],
            "Cobertura": d["guards_needed"],
        }
        for i in range(max_g):
            row[f"Adjunto {i + 1}"] = assigned[i] if i < len(assigned) else ""
        rows.append(row)
    return pd.DataFrame(rows)


def to_excel_bytes(calendar_df, summary_df):
    """Genera el Excel con dos hojas: Calendario y Resumen."""
    buf = BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        calendar_df.to_excel(writer, index=False, sheet_name="Calendario")
        summary_df.to_excel(writer, index=False, sheet_name="Resumen_por_adjunto")
    return buf.getvalue()


# -----------------------------------------------------------------------------
#  TAB 5 – EXPORTAR
# -----------------------------------------------------------------------------
with tab_export:
    st.subheader("Exportar la planificación")

    if st.session_state.solution is None:
        st.info("Genera primero una planificación en la pestaña *Optimizar*.")
    else:
        meta = st.session_state.solution_meta
        df_summary = build_summary_df(
            st.session_state.solution, meta["physicians"],
            meta["days"], meta["period_start"], meta["period_end"])
        df_calendar = build_calendar_df(st.session_state.solution, meta["days"])

        st.markdown("### Vista previa del calendario exportable")
        st.dataframe(df_calendar, use_container_width=True, hide_index=True)

        col_e1, col_e2, col_e3 = st.columns(3)

        with col_e1:
            xlsx_bytes = to_excel_bytes(df_calendar, df_summary)
            st.download_button(
                "📊 Descargar Excel completo",
                data=xlsx_bytes,
                file_name=f"guardias_{meta['period_start']}_{meta['period_end']}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True)

        with col_e2:
            csv_cal = df_calendar.to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                "📄 CSV — Calendario",
                data=csv_cal,
                file_name=f"calendario_{meta['period_start']}_{meta['period_end']}.csv",
                mime="text/csv",
                use_container_width=True)

        with col_e3:
            csv_sum = df_summary.to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                "📄 CSV — Resumen",
                data=csv_sum,
                file_name=f"resumen_{meta['period_start']}_{meta['period_end']}.csv",
                mime="text/csv",
                use_container_width=True)


# =============================================================================
#  PIE DE PÁGINA
# =============================================================================
st.markdown("---")
st.caption(
    "Aplicación basada en Streamlit + Google OR-Tools (CP-SAT). "
    "Reparto justo, transparente y reproducible para servicios hospitalarios."
)
