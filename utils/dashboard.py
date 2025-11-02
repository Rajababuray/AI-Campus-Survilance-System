import pandas as pd
import plotly.express as px
import time

def update_dashboard(env_box, fps_box, chart_box, class_counter, fps, history):
    """Update the Streamlit dashboard."""
    total_objects = sum(class_counter.values())
    fire_count = class_counter.get("fire", 0) + class_counter.get("smoke", 0)
    fight_count = class_counter.get("fight", 0)

    safety = "🟢 SAFE"
    if fire_count > 0:
        safety = "🔴 FIRE ALERT"
    elif fight_count > 0:
        safety = "🟠 FIGHT ALERT"
    elif total_objects > 50:
        safety = "🟡 CROWD ALERT"

    env_html = f"""
    <div style='background-color:#1e222a;padding:15px;border-radius:10px;margin-top:5px;'>
        <div style='display:flex;justify-content:space-between;'>
            <div><b>📦 Total Detections:</b> {total_objects}</div>
            <div><b>🔥 Fire/Smoke:</b> {fire_count}</div>
        </div>
        <div style='display:flex;justify-content:space-between;margin-top:8px;'>
            <div><b>🥊 Fights:</b> {fight_count}</div>
            <div><b>🛡️ Safety:</b> {safety}</div>
        </div>
    </div>
    """
    env_box.markdown(env_html, unsafe_allow_html=True)
    fps_box.metric("⚙️ FPS", f"{fps:.2f}")

    row = {"time": time.time()}
    row.update(class_counter)
    history.append(row)
    if len(history) > 10:
        df = pd.DataFrame(history[-40:]).fillna(0)
        melted = df.melt(id_vars="time", var_name="class", value_name="count")
        chart_box.plotly_chart(
            px.line(melted, x="time", y="count", color="class", title="📈 Activity Trends"),
            use_container_width=True,
            key=str(time.time())
        )
