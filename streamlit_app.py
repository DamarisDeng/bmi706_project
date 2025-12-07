# Breast Cancer Clinical Trials Dashboard
# Interactive Streamlit application for analyzing breast cancer clinical trial data

import altair as alt
import pandas as pd
import streamlit as st
import numpy as np
from vega_datasets import data

# Page configuration
st.set_page_config(
    layout="wide",
    page_title="Breast Cancer Clinical Trials Dashboard",
    page_icon="🎗️"
)

# Disable Altair max rows limit
alt.data_transformers.disable_max_rows()


@st.cache_data
def load_and_process_data():
    """
    Load and process the breast cancer clinical trials data.
    Applies all transformations from the Jupyter notebook.
    """
    # Load raw data with proper encoding
    breast_data = pd.read_csv('bmi706_cece_project_fix2/data/breast_cancer.csv', encoding='utf-8', encoding_errors='ignore')

    # Add country column (separate 'site_countries')
    breast_data = (
        breast_data
        .dropna(subset=['site_countries'])
        .assign(
            country=lambda c: c['site_countries'].str.split(r"\s*\|\s*")
        )
        .explode('country')
        .assign(country=lambda c: c['country'].str.strip())
    )

    # Investigate which countries only have one case per study status
    studyStatus_count = (
        breast_data
        .groupby(['country', 'study_status_grouped'])['nct_id']
        .nunique()
        .reset_index(name='n_trials')
    )

    # Identify countries with more than one case in all study statuses
    min_studyStatus_count = (
        studyStatus_count
        .groupby('country')['n_trials']
        .min()
    )
    countries_keep = min_studyStatus_count[min_studyStatus_count >= 2].index

    # Keep only countries in countries_keep
    breast_data = breast_data[breast_data['country'].isin(countries_keep)]

    # Convert to correct data type
    cat_vars = [
        'study_status_grouped',
        'source_class',
        'has_drug',
        'has_behavioral',
        'has_procedure',
        'has_device',
        'has_biological',
        'has_dmc_clean',
        'country'
    ]
    breast_data[cat_vars] = breast_data[cat_vars].astype('category')
    breast_data['start_year'] = pd.to_numeric(breast_data['start_year'], errors='coerce')

    # Remove nan, 2026, and 2027
    breast_data = breast_data[
        breast_data['start_year'].notna() &
        ~breast_data['start_year'].isin([2026, 2027])
    ]

    # Load coordinate data with proper encoding
    coord_data = pd.read_csv('bmi706_cece_project_fix2/data/world_coord.csv', encoding='utf-8', encoding_errors='ignore')
    coord_data = coord_data.drop(
        columns=['usa_state_code', 'usa_state_latitude', 'usa_state_longitude', 'usa_state']
    )

    # Add missing coordinate data
    missing_coord = pd.DataFrame({
        'country': [
            'Turkey (Türkiye)',
            'Czechia',
            'North Macedonia',
            'The Bahamas',
            "Côte d'Ivoire",
            'Republic of the Congo',
            'U.S. Minor Outlying Islands'
        ],
        'latitude': [
            38.9637,
            49.8175,
            41.6086,
            25.0343,
            7.5400,
            -0.66,
            19.2823,
        ],
        'longitude': [
            35.2433,
            15.4730,
            21.7453,
            -77.3963,
            -5.55,
            14.93,
            166.6470
        ]
    })
    missing_coord['country_code'] = np.nan

    # Add to coordinate dataframe
    coord_data = pd.concat([coord_data, missing_coord], ignore_index=True)

    # Merge coordinate data with breast cancer dataframe
    df = breast_data.merge(coord_data, on='country', how='left')

    return df


@st.cache_data
def prepare_intervention_data(df):
    """
    Prepare intervention data in long format for visualization.
    """
    # Get intervention columns
    intervention_cols = [col for col in df.columns if col.startswith('has')]
    intervention_cols.remove('has_dmc_clean')

    other_cols = [col for col in df.columns if col not in intervention_cols]

    # Melt to long format
    df_intervention_long = df.melt(
        id_vars=other_cols,
        value_vars=intervention_cols,
        var_name='intervention_type',
        value_name='has_intervention'
    )

    # Rename intervention types
    intervention_map = {
        'has_drug': 'Drug',
        'has_behavioral': 'Behavioral',
        'has_procedure': 'Procedure',
        'has_device': 'Device',
        'has_biological': 'Biological'
    }
    df_intervention_long['intervention_type'] = (
        df_intervention_long['intervention_type'].map(intervention_map)
    )

    # Remove rows where has_intervention == 0
    df_intervention_long = df_intervention_long[
        df_intervention_long['has_intervention'] == 1
    ]

    # Calculate max days based on year range
    max_days = (
        df_intervention_long['start_year'].max() -
        df_intervention_long['start_year'].min()
    ) * 365.25

    # Filter study duration
    df_intervention_long = df_intervention_long[
        (df_intervention_long['study_duration_days'].notna()) &
        (df_intervention_long['study_duration_days'] <= max_days)
    ]

    # Convert study duration to years
    df_intervention_long['study_duration_years'] = (
        df_intervention_long['study_duration_days'] / 365.25
    )

    # Define bins and labels for duration groups
    bins = [0, 1, 6, 11, 16, 21, 26, 31, 36, 41, 46, 51, 56, np.inf]
    labels = [
        "<1 year", "1-5 years", "6-10 years", "11-15 years",
        "16-20 years", "21-25 years", "26-30 years", "31-35 years",
        "36-40 years", "41-45 years", "46-50 years", "51-55 years", ">55 years"
    ]

    # Assign categories
    df_intervention_long['duration_year_group'] = pd.cut(
        df_intervention_long['study_duration_years'],
        bins=bins,
        labels=labels,
        right=True,
        include_lowest=True
    )

    # Order categories
    df_intervention_long['duration_year_group'] = pd.Categorical(
        df_intervention_long['duration_year_group'],
        categories=labels,
        ordered=True
    )

    return df_intervention_long


def get_available_countries(df, selected_status):
    """Get list of countries that have data for the selected status."""
    if selected_status == "All":
        return sorted(df['country'].unique())
    else:
        filtered = df[df['study_status_grouped'] == selected_status]
        return sorted(filtered['country'].unique())


def get_available_statuses(df, selected_country):
    """Get list of statuses that have data for the selected country."""
    if selected_country == "All":
        return sorted(df['study_status_grouped'].unique())
    else:
        filtered = df[df['country'] == selected_country]
        return sorted(filtered['study_status_grouped'].unique())


# ============================================================================
# MAIN APPLICATION
# ============================================================================

# Load data
df = load_and_process_data()
df_intervention = prepare_intervention_data(df)

# Title and description
st.title("🎗️ Breast Cancer Clinical Trials Dashboard")
st.markdown(
    "Interactive analysis of breast cancer clinical trial trends, "
    "geographic distribution, and research characteristics"
)

# Sidebar with global filters
with st.sidebar:
    st.header("🔍 Filters")

    # Initialize session state for filters if not exists
    if 'selected_status' not in st.session_state:
        st.session_state.selected_status = "All"
    if 'selected_country' not in st.session_state:
        st.session_state.selected_country = "All"

    # Study status selector
    available_statuses = get_available_statuses(df, st.session_state.selected_country)
    selected_status = st.selectbox(
        "Study Status",
        ["All"] + available_statuses,
        index=0
    )
    st.session_state.selected_status = selected_status

    # Country selector
    available_countries = get_available_countries(df, selected_status)
    selected_country = st.selectbox(
        "Country",
        ["All"] + available_countries,
        index=0
    )
    st.session_state.selected_country = selected_country

    st.markdown("---")
    st.markdown(
        "**Year Selection**: Use the brush tool on the temporal trends chart "
        "to select a year range"
    )
    st.markdown("---")
    st.info(
        "💡 Tip: All charts respond to the filters and year brush selection. "
        "Drag across the temporal trends chart to filter by year range."
    )


# Create Altair parameter bindings for filters
country_dropdown = alt.param(
    name='country',
    value=selected_country,
)

status_dropdown = alt.param(
    name='status',
    value=selected_status,
)

# Year brush selection
year_brush = alt.selection_interval(
    name='year',
    encodings=['x']
)


# ============================================================================
# TASK 1: TEMPORAL TRENDS LINE CHART
# ============================================================================

trial_lineChart = (
    alt.Chart(df, title='Temporal Trends in Breast Cancer Trials')
    .transform_filter(
        f"'{selected_country}' == 'All' || datum.country == '{selected_country}'"
    )
    .transform_filter(
        f"'{selected_status}' == 'All' || datum.study_status_grouped == '{selected_status}'"
    )
    .transform_aggregate(
        num_trial='count()',
        groupby=['start_year', 'study_status_grouped']
    )
    .mark_line(point=True)
    .encode(
        x=alt.X(
            'start_year:Q',
            title='Start Year',
            axis=alt.Axis(labelAngle=45, grid=False, format='d')
        ),
        y=alt.Y(
            'num_trial:Q',
            title='Number of Trials'
        ),
        color=alt.Color(
            'study_status_grouped:N',
            title='Study Status',
            scale=alt.Scale(scheme='category10')
        ),
        tooltip=[
            alt.Tooltip('start_year:Q', title='Year', format='d'),
            alt.Tooltip('study_status_grouped:N', title='Study Status'),
            alt.Tooltip('num_trial:Q', title='Trial Count')
        ]
    )
    .add_params(year_brush)
    .properties(width=600, height=300)
)


# ============================================================================
# TASK 2: GEOGRAPHIC DISTRIBUTION MAP (OPTIMIZED)
# ============================================================================

# Load world map
world = alt.topo_feature(data.world_110m.url, 'countries')

# Background map
background = (
    alt.Chart(world)
    .mark_geoshape(fill='lightgray', stroke='white')
    .properties(width=600, height=300)
    .project('equirectangular')
)

# Points layer - OPTIMIZED to show one circle per country
point = (
    alt.Chart(df, title='Geographic Distribution of Trials')
    .transform_filter(
        f"'{selected_country}' == 'All' || datum.country == '{selected_country}'"
    )
    .transform_filter(
        f"'{selected_status}' == 'All' || datum.study_status_grouped == '{selected_status}'"
    )
    .transform_aggregate(
        num_trial='count()',
        latitude='mean(latitude)',
        longitude='mean(longitude)',
        groupby=['start_year', 'country']
    )
    .transform_filter(year_brush)
    .transform_aggregate(
        latitude='mean(latitude)',
        longitude='mean(longitude)',
        num_trial='sum(num_trial)',
        groupby=['country']
    )
    .mark_circle(opacity=0.6, color='steelblue')
    .encode(
        latitude='latitude:Q',
        longitude='longitude:Q',
        size=alt.Size(
            'num_trial:Q',
            title='Trial Count',
            scale=alt.Scale(range=[10, 1000])
        ),
        tooltip=[
            alt.Tooltip('country:N', title='Country'),
            alt.Tooltip('num_trial:Q', title='Trial Count')
        ]
    )
    .add_params(year_brush)
)

# Combine map layers
trial_mapChart = (background + point).properties(width=600, height=300)


# ============================================================================
# TASK 3: INTERVENTION TYPE VISUALIZATIONS
# ============================================================================

# Line chart - Temporal trends by intervention type
intervention_lineChart = (
    alt.Chart(df_intervention, title='Temporal Trends in Intervention Types')
    .transform_filter(
        f"'{selected_country}' == 'All' || datum.country == '{selected_country}'"
    )
    .transform_filter(
        f"'{selected_status}' == 'All' || datum.study_status_grouped == '{selected_status}'"
    )
    .transform_filter(year_brush)
    .transform_aggregate(
        num_trial='count()',
        groupby=['start_year', 'intervention_type']
    )
    .mark_line(point=True)
    .encode(
        x=alt.X(
            'start_year:Q',
            title='Year',
            axis=alt.Axis(labelAngle=45, grid=False, format='d')
        ),
        y=alt.Y(
            'num_trial:Q',
            title='Number of Trials'
        ),
        color=alt.Color(
            'intervention_type:N',
            title='Intervention Type',
            scale=alt.Scale(scheme='category10')
        ),
        tooltip=[
            alt.Tooltip('start_year:Q', title='Year', format='d'),
            alt.Tooltip('intervention_type:N', title='Intervention Type'),
            alt.Tooltip('num_trial:Q', title='Trial Count')
        ]
    )
    .add_params(year_brush)
    .properties(width=600, height=300)
)

# Stacked bar chart - Intervention composition by study duration
stackedBar_Chart = (
    alt.Chart(df_intervention, title='Intervention Type Composition vs Study Duration')
    .transform_filter(
        f"'{selected_country}' == 'All' || datum.country == '{selected_country}'"
    )
    .transform_filter(
        f"'{selected_status}' == 'All' || datum.study_status_grouped == '{selected_status}'"
    )
    .transform_filter(year_brush)
    .transform_aggregate(
        num_trial='count()',
        groupby=['duration_year_group', 'intervention_type']
    )
    .transform_joinaggregate(
        total_trial='sum(num_trial)',
        groupby=['duration_year_group']
    )
    .transform_calculate(
        prop='datum.num_trial / datum.total_trial'
    )
    .mark_bar()
    .encode(
        x=alt.X(
            'duration_year_group:O',
            axis=alt.Axis(labelAngle=45),
            title='Study Duration (Years)'
        ),
        y=alt.Y(
            'num_trial:Q',
            stack='normalize',
            title='Proportion of Trials'
        ),
        color=alt.Color(
            'intervention_type:N',
            title='Intervention Type',
            scale=alt.Scale(scheme='category10')
        ),
        tooltip=[
            alt.Tooltip('duration_year_group:O', title='Study Duration'),
            alt.Tooltip('intervention_type:N', title='Intervention Type'),
            alt.Tooltip('num_trial:Q', title='Trial Count'),
            alt.Tooltip('prop:Q', title='Proportion', format='.1%')
        ]
    )
    .add_params(year_brush)
    .properties(width=600, height=300)
)


# ============================================================================
# TASK 4: SPONSOR TYPE PIE CHART
# ============================================================================

pie_Chart = (
    alt.Chart(df, title='Sponsor Type Composition')
    .transform_filter(
        f"'{selected_country}' == 'All' || datum.country == '{selected_country}'"
    )
    .transform_filter(
        f"'{selected_status}' == 'All' || datum.study_status_grouped == '{selected_status}'"
    )
    .transform_filter('datum.source_class != null')
    .transform_filter(year_brush)
    .transform_aggregate(
        num_trial='count()',
        groupby=['source_class']
    )
    .transform_joinaggregate(
        total_trial='sum(num_trial)'
    )
    .transform_calculate(
        prop='datum.num_trial / datum.total_trial'
    )
    .mark_arc()
    .encode(
        theta=alt.Theta(
            'num_trial:Q',
            stack=True,
            title='Number of Trials'
        ),
        color=alt.Color(
            'source_class:N',
            title='Sponsor Type',
            scale=alt.Scale(scheme='category10')
        ),
        tooltip=[
            alt.Tooltip('source_class:N', title='Sponsor Type'),
            alt.Tooltip('num_trial:Q', title='Trial Count'),
            alt.Tooltip('prop:Q', title='Proportion', format='.1%')
        ]
    )
    .add_params(year_brush)
    .properties(width=400, height=300)
)


# ============================================================================
# DASHBOARD LAYOUT
# ============================================================================

# Main layout: Large map on left, charts on right
col_left, col_right = st.columns([1.2, 1])

# LEFT COLUMN: Large Map (Task 2)
with col_left:
    st.subheader("🗺️ Geographic Distribution")
    st.altair_chart(trial_mapChart, use_container_width=True)

    st.markdown("---")
    # Task 1: Temporal Trends
    st.subheader("📈 Temporal Trends by Study Status")
    st.altair_chart(trial_lineChart, use_container_width=True)
# RIGHT COLUMN: All other visualizations stacked
with col_right:
    

    

    # Task 3: Intervention Type Charts
    st.subheader("💊 Intervention Type Analysis")

    # Intervention temporal trends
    st.markdown("**Temporal Trends**")
    st.altair_chart(intervention_lineChart, use_container_width=True)

    # Intervention duration composition
    st.markdown("**Composition by Study Duration**")
    st.altair_chart(stackedBar_Chart, use_container_width=True)

    st.markdown("---")

    # Task 4: Sponsor Type Composition
    st.subheader("🏢 Sponsor Type Composition")
    st.altair_chart(pie_Chart, use_container_width=True)

    # Sponsor type explanatory text
    with st.expander("ℹ️ About Sponsor Types", expanded=False):
        st.markdown("""
        **INDUSTRY (20%)**: Pharmaceutical and biotech companies

        **OTHER (72%)**: Universities, academic medical centers,
        non-profit hospitals, and cancer research organizations

        **NIH (3.5%)**: US National Institutes of Health agencies

        **NETWORK (2%)**: Research consortia and cooperative groups

        **OTHER_GOV (2%)**: Non-US government hospitals and health agencies

        **FED (0.1%)**: US Federal government agencies excluding NIH

        **INDIV (<0.1%)**: Individual physician investigators
        """)

# Footer
st.markdown("---")
st.caption(
    "Data source: Breast Cancer Clinical Trials Database | "
    "Dashboard created with Streamlit and Altair"
)
