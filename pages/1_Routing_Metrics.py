"""Static worked example for routing cost metrics."""

import pandas as pd
import streamlit as st

st.set_page_config(page_title="Routing Metrics", page_icon="📊", layout="wide")
st.title("How routing can reduce model cost")
st.caption("A worked example using 100 questions")

# Fixed example values. These are assumptions for the arithmetic below.
question_count = 100
vision_calls_always = 100
vision_calls_routed = 35
text_calls_routed = question_count - vision_calls_routed
vision_cost_per_call = 0.003
text_cost_per_call = 0.0005

cost_always = vision_calls_always * vision_cost_per_call
cost_routed = (
    vision_calls_routed * vision_cost_per_call
    + text_calls_routed * text_cost_per_call
)
money_saved = cost_always - cost_routed
cost_saved_percent = money_saved / cost_always * 100
vision_calls_saved = vision_calls_always - vision_calls_routed
vision_calls_saved_percent = vision_calls_saved / vision_calls_always * 100

st.markdown(
    "Compare sending every question to the vision model with routing text questions "
    "to the cheaper text model and keeping vision for questions that need images."
)

st.subheader("Example model calls")
left, right = st.columns(2)
with left:
    st.markdown("#### Always use vision")
    st.metric("Vision model calls", f"{vision_calls_always}")
    st.metric("Text model calls", "0")
with right:
    st.markdown("#### Route by question")
    st.metric("Vision model calls", f"{vision_calls_routed}", delta=f"{vision_calls_saved_percent:.0f}% fewer")
    st.metric("Text model calls", f"{text_calls_routed}")

st.subheader("Cost assumptions for this example")
st.markdown(
    f"Assume one vision-model call costs **${vision_cost_per_call:.4f}** and one "
    f"text-model call costs **${text_cost_per_call:.4f}**. These are example values "
    "used to show the calculation."
)

comparison = pd.DataFrame([
    {
        "Approach": "Always use vision",
        "Calculation": f"100 × ${vision_cost_per_call:.4f}",
        "Total for 100 questions": cost_always,
        "Average per question": cost_always / question_count,
    },
    {
        "Approach": "Route by question",
        "Calculation": f"35 × ${vision_cost_per_call:.4f} + 65 × ${text_cost_per_call:.4f}",
        "Total for 100 questions": cost_routed,
        "Average per question": cost_routed / question_count,
    },
])
st.dataframe(
    comparison.style.format({
        "Total for 100 questions": "${:.4f}",
        "Average per question": "${:.5f}",
    }),
    use_container_width=True,
    hide_index=True,
)

st.subheader("Example savings")
savings_col, reduction_col, calls_col = st.columns(3)
savings_col.metric("Money saved per 100 questions", f"${money_saved:.4f}")
reduction_col.metric("Lower total cost", f"{cost_saved_percent:.1f}%")
calls_col.metric("Fewer vision calls", f"{vision_calls_saved} ({vision_calls_saved_percent:.0f}%)")
st.caption(
    f"Math: ${cost_always:.4f} − ${cost_routed:.4f} = ${money_saved:.4f} saved. "
    f"The cost reduction is {cost_saved_percent:.1f}%; the vision-call reduction is "
    f"{vision_calls_saved_percent:.0f}%. They differ because text-model calls also have a cost."
)

chart_col1, chart_col2 = st.columns(2)
with chart_col1:
    st.subheader("Total cost")
    st.bar_chart(comparison.set_index("Approach")[["Total for 100 questions"]])
with chart_col2:
    st.subheader("Number of model calls")
    calls = pd.DataFrame([
        {"Approach": "Always use vision", "Text calls": 0, "Vision calls": vision_calls_always},
        {"Approach": "Route by question", "Text calls": text_calls_routed, "Vision calls": vision_calls_routed},
    ]).set_index("Approach")
    st.bar_chart(calls)
