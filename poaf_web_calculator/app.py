from __future__ import annotations

import warnings
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.exceptions import InconsistentVersionWarning

from utils.prediction import predict_patient
from utils.preprocessing import MODEL_FILENAME, feature_means, load_model_bundle
from utils.shap_utils import (
    compute_individual_shap,
    contribution_bar_figure,
    top_contributors,
    waterfall_figure,
)
from utils.ui_components import (
    FEATURE_METADATA,
    GROUP_ORDER,
    feature_information_table,
    feature_label,
    format_percent,
    inject_css,
    render_metric_card,
    render_risk_badge,
)


warnings.filterwarnings("ignore", category=InconsistentVersionWarning)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / MODEL_FILENAME


st.set_page_config(
    page_title="POAF Risk Calculator",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="collapsed",
)


@st.cache_resource(show_spinner=False)
def get_bundle():
    return load_model_bundle(MODEL_PATH)


def risk_gauge(probability: float, threshold: float, color: str):
    threshold_pct = threshold * 100
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=probability * 100,
            number={"suffix": "%", "font": {"size": 38, "color": "#0f172a"}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#64748b"},
                "bar": {"color": color, "thickness": 0.24},
                "bgcolor": "white",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 10], "color": "#dcfce7"},
                    {"range": [10, threshold_pct], "color": "#fef3c7"},
                    {"range": [threshold_pct, 100], "color": "#fee2e2"},
                ],
                "threshold": {
                    "line": {"color": "#0f172a", "width": 4},
                    "thickness": 0.78,
                    "value": threshold_pct,
                },
            },
        )
    )
    fig.update_layout(
        height=250,
        margin={"l": 20, "r": 20, "t": 20, "b": 10},
        paper_bgcolor="rgba(0,0,0,0)",
        font={"family": "Arial"},
    )
    return fig


def render_inputs(bundle: dict) -> tuple[bool, dict]:
    means = feature_means(bundle)
    selected = list(bundle["selected_features"])
    patient_inputs: dict[str, float] = {}

    with st.form("poaf_input_form"):
        st.markdown("#### Patient variables")
        for group in GROUP_ORDER:
            group_features = [feature for feature in selected if FEATURE_METADATA.get(feature, {}).get("group") == group]
            if not group_features:
                continue
            with st.expander(group, expanded=True):
                for feature in group_features:
                    meta = FEATURE_METADATA.get(feature, {})
                    if meta.get("unit") == "No / Yes":
                        value = st.selectbox(
                            meta.get("label", feature),
                            options=[0, 1],
                            format_func=lambda item: "No" if item == 0 else "Yes",
                            help=meta.get("help", ""),
                            key=f"input_{feature}",
                        )
                        patient_inputs[feature] = float(value)
                    else:
                        default = float(means.get(feature, 0.0))
                        min_value = float(meta.get("min", 0.0))
                        max_value = float(meta.get("max", max(default * 2, 1.0)))
                        default = min(max(default, min_value), max_value)
                        label = f"{meta.get('label', feature)} ({meta.get('unit', '')})"
                        patient_inputs[feature] = float(
                            st.number_input(
                                label,
                                min_value=min_value,
                                max_value=max_value,
                                value=default,
                                step=float(meta.get("step", 1.0)),
                                help=meta.get("help", ""),
                                key=f"input_{feature}",
                            )
                        )

        submitted = st.form_submit_button("Calculate Risk", type="primary", use_container_width=True)
    return submitted, patient_inputs


def render_contributor_table(df: pd.DataFrame) -> None:
    if df.empty:
        st.caption("No contributors in this direction for the current patient.")
        return
    table = df[["Feature", "Input value", "SHAP value"]].copy()
    table["Feature"] = table["Feature"].map(feature_label)
    table["SHAP value"] = table["SHAP value"].map(lambda value: f"{value:+.4f}")
    st.dataframe(table, hide_index=True, use_container_width=True)


def main() -> None:
    inject_css(BASE_DIR / "assets" / "style.css")

    try:
        bundle = get_bundle()
    except Exception as exc:
        st.error("The POAF model could not be loaded.")
        st.info(str(exc))
        st.stop()

    selected = list(bundle["selected_features"])
    threshold = float(bundle.get("final_threshold", 0.30))
    model_name = bundle.get("best_model_name", "Model")

    st.markdown(
        """
        <section class="hero">
            <div class="hero-kicker">Interpretable clinical machine learning</div>
            <h1>Valve Surgery POAF Risk Calculator</h1>
            <p>An interpretable machine learning-based prediction tool for new-onset postoperative atrial fibrillation after valve surgery.</p>
        </section>
        """,
        unsafe_allow_html=True,
    )

    input_col, result_col = st.columns([0.92, 1.08], gap="large")

    with input_col:
        st.markdown('<div class="panel-title">Patient input</div>', unsafe_allow_html=True)
        submitted, patient_inputs = render_inputs(bundle)

        st.markdown("#### Model inputs")
        st.caption("The web calculator uses the final feature order saved in the exported model bundle.")
        st.dataframe(feature_information_table(selected), hide_index=True, use_container_width=True)

    if submitted:
        try:
            st.session_state["prediction_result"] = predict_patient(patient_inputs, bundle)
            st.session_state["patient_inputs"] = patient_inputs
            st.session_state["prediction_error"] = None
        except Exception as exc:
            st.session_state["prediction_error"] = str(exc)
            st.session_state.pop("prediction_result", None)

    result = st.session_state.get("prediction_result")
    error = st.session_state.get("prediction_error")

    with result_col:
        st.markdown('<div class="panel-title">Prediction dashboard</div>', unsafe_allow_html=True)
        if error:
            st.error(error)
        elif not result:
            render_metric_card(
                "Predicted POAF risk",
                "--",
                "Enter patient variables and click Calculate Risk.",
                color="#2563eb",
            )
            st.info("Prediction results and individual SHAP explanations will appear here.")
        else:
            probability = result["probability"]
            category = result["category"]
            render_metric_card(
                "Predicted POAF risk",
                format_percent(probability),
                f"Model: {model_name} with LR probability calibration",
                color=str(category["color"]),
            )
            render_risk_badge(str(category["label"]), str(category["color"]))
            st.plotly_chart(risk_gauge(probability, threshold, str(category["color"])), use_container_width=True)

            st.markdown("#### Clinical interpretation")
            st.markdown(
                f"""
                <div class="clinical-note">
                    {category["interpretation"]}<br>
                    The high-risk boundary uses the model-derived Youden threshold of <b>{format_percent(threshold)}</b>.
                </div>
                """,
                unsafe_allow_html=True,
            )

    if result:
        st.markdown("### Individual SHAP explanation")
        st.markdown(
            """
            <div class="section-note">
                SHAP values explain the locked base model before logistic probability calibration, consistent with the original modeling workflow.
            </div>
            """,
            unsafe_allow_html=True,
        )
        try:
            raw_values = st.session_state.get("patient_inputs", {})
            shap_result = compute_individual_shap(bundle, result["selected_scaled_df"], raw_values)
            contribution_table = shap_result["table"]
            positive, negative = top_contributors(contribution_table)

            c1, c2 = st.columns([1.05, 0.95], gap="large")
            with c1:
                st.markdown("#### SHAP waterfall plot")
                st.pyplot(waterfall_figure(shap_result["explanation"]), clear_figure=True)
            with c2:
                st.markdown("#### Top contributing predictors")
                st.pyplot(contribution_bar_figure(contribution_table), clear_figure=True)

            p_col, n_col = st.columns(2, gap="large")
            with p_col:
                st.markdown("#### Top risk-increasing factors")
                render_contributor_table(positive)
            with n_col:
                st.markdown("#### Top risk-decreasing factors")
                render_contributor_table(negative)
        except Exception as exc:
            st.warning(f"Prediction was completed, but SHAP visualization failed: {exc}")

    with st.expander("Model notes, variable explanation, and disclaimer", expanded=False):
        st.markdown(
            f"""
            **Model artifact:** `{MODEL_PATH.name}`  
            **Final algorithm:** `{model_name}`  
            **Selected feature count:** `{len(selected)}`  
            **Final threshold:** `{format_percent(threshold)}`

            This tool is intended for research use only and should not replace clinical judgement.
            Do not enter identifiable patient information into public deployments.
            """
        )
        st.dataframe(feature_information_table(selected), hide_index=True, use_container_width=True)

    st.markdown(
        """
        <footer>
            Model developed for research use. Not intended as a standalone clinical decision-making tool.
        </footer>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
