"""
app.py
======
Streamlit front-end for the Coalition Search-and-Rescue (CoSAR-TS) POC,
inspired by Bradshaw, Feltovich, Johnson, Bunch et al., "Intelligent Agents
for Coalition Search and Rescue Task Support" (AAAI-04).

Two scenarios are available from the sidebar:
  1. Single Incident      -- capability matchmaking + KAoS-style policy
                              enforcement + hospital routing (the paper's
                              core Binni scenario).
  2. Multi-Casualty        -- two simultaneous casualties contending for
     Contention               the same scarce coalition helicopter,
                              resolved via a Contract-Net-style priority
                              negotiation.

Run with:
    streamlit run app.py
"""

import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from models import Incident, LatLon, Nation, PolicyEffect
from data import (
    default_resources, default_hospitals, default_policies,
    default_incident, default_multi_incident_scenario,
)
from agents import (
    MessageBus, ResourceMatchmakerAgent, PolicyAgent, HospitalInfoAgent,
    NotificationAgent, CoordinatorAgent, MultiIncidentCoordinatorAgent,
)

st.set_page_config(page_title="CoSAR-TS Multi-Agent POC", page_icon="🚁", layout="wide")

KIND_ICON = {"info": "🔹", "warning": "⚠️", "decision": "✅", "notify": "📣"}
STATUS_ICON = {"done": "✅", "in_progress": "🔄", "blocked": "⛔", "pending": "⏳"}


def render_message_log(bus, caption):
    st.caption(caption)
    for m in bus.messages:
        icon = KIND_ICON.get(m.kind, "🔹")
        st.markdown(f"**[{m.timestamp}] {icon} `{m.sender}`**  \n{m.text}")


def render_task_plan(task):
    st.subheader(task.title)
    st.markdown("**Issues**")
    for i in task.issues:
        mark = "✅" if i.resolved else "🟡"
        extra = f" — *{i.resolution}*" if i.resolution else ""
        st.write(f"{mark} {i.text}{extra}")

    st.markdown("**Activity Nodes**")
    for n in task.nodes:
        icon = STATUS_ICON.get(n.status, "⏳")
        line = f"{icon} **{n.name}**"
        if n.assigned_to:
            line += f" → {n.assigned_to}"
        if n.detail:
            line += f"  \n&nbsp;&nbsp;&nbsp;&nbsp;_{n.detail}_"
        st.markdown(line)

    st.markdown("**Constraints**")
    for c in task.constraints:
        st.write(f"- {c.text}" + ("" if c.satisfied is None else f" ({'satisfied' if c.satisfied else 'violated'})"))

    st.markdown("**Annotations**")
    for a in task.annotations:
        st.write(f"> _{a.author}_: {a.text}")


def render_map(resources, hospitals, incidents):
    st.caption(
        "Illustrative diagram only — positions are on a fictional coastline "
        "(Bradshaw et al.'s 'Binni' / Gaoan / Arabello scenario) and are "
        "**not** real-world coordinates, even though lat/lon-shaped numbers "
        "are used internally to compute distance and ETA."
    )
    fig, ax = plt.subplots(figsize=(9, 5))

    style = {
        "resource": dict(marker="^", color="#1f77b4", label="Rescue resource"),
        "hospital": dict(marker="P", color="#2ca02c", label="Hospital"),
        "incident": dict(marker="*", color="#d62728", label="Incident / casualty"),
    }
    seen_labels = set()

    def plot_group(items, kind, get_name, get_lat, get_lon):
        s = style[kind]
        for item in items:
            label = s["label"] if s["label"] not in seen_labels else None
            seen_labels.add(s["label"])
            x, y = get_lon(item), get_lat(item)
            ax.scatter(x, y, marker=s["marker"], color=s["color"], s=220 if kind == "incident" else 160,
                       edgecolor="black", linewidth=0.6, label=label, zorder=3)
            ax.annotate(get_name(item), (x, y), textcoords="offset points", xytext=(8, 6), fontsize=9)

    plot_group(resources, "resource", lambda r: r.name.split("'")[0].strip(),
                lambda r: r.location.lat, lambda r: r.location.lon)
    plot_group(hospitals, "hospital", lambda h: h.name,
                lambda h: h.location.lat, lambda h: h.location.lon)
    plot_group(incidents, "incident", lambda i: i.callsign,
                lambda i: i.location.lat, lambda i: i.location.lon)

    ax.set_xlabel("Fictional east–west position")
    ax.set_ylabel("Fictional north–south position")
    ax.set_title("Coalition SAR scenario layout (illustrative, not a real map)")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="upper left", fontsize=9, framealpha=0.9)
    fig.tight_layout()
    st.pyplot(fig)

    rows = []
    for r in resources:
        rows.append({"name": r.name, "nation": r.nation.value, "type": "resource"})
    for h in hospitals:
        rows.append({"name": h.name, "nation": h.nation.value, "type": "hospital"})
    for inc in incidents:
        rows.append({"name": inc.callsign, "nation": inc.location_nation.value, "type": "incident"})
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# Header (shared)
# ---------------------------------------------------------------------------
st.title("🚁 Coalition Search & Rescue — Multi-Agent Coordination POC")
st.markdown(
    "A working reconstruction of the multi-agent architecture from "
    "**Bradshaw et al., *Intelligent Agents for Coalition Search and Rescue "
    "Task Support*, AAAI-04 (CoSAR-TS)** — capability matchmaking, "
    "KAoS-style coalition policy enforcement, hospital routing, "
    "multi-casualty negotiation, and explainable, shared task plans "
    "(I-N-C-A), reimplemented as an auditable Python multi-agent pipeline."
)

with st.expander("📄 How this maps to the paper"):
    st.markdown(
        """
| Paper concept | This POC |
|---|---|
| I-X / I-Plan shared task representation (Issues, Nodes, Constraints, Annotations) | `IncaTask` object built live by the coordinator agent |
| KAoS policy services (authorization/obligation policies over agent action) | `PolicyAgent` — declarative `Policy` objects, evaluated per-resource, per-territory |
| Semantic matchmaking (DAML-S/OWL-S capability profiles) | `ResourceMatchmakerAgent` — matches advertised capability lists against task requirements |
| Hospital information agent | `HospitalInfoAgent` — capability + distance based facility selection |
| CoABS Grid agent messaging | `MessageBus` — the live agent conversation log below |
| Adjustable autonomy / human-in-the-loop approval | Policy effect `REQUIRE_APPROVAL` surfaces as an open `Issue` in the plan instead of an automatic decision |
| Multiple coalition members contending for scarce, shared assets | `CasualtyAdvocateAgent` + `ContentionResolverAgent` — Contract-Net-style priority negotiation (see Multi-Casualty Contention scenario) |
"""
    )

st.sidebar.title("🎛️ Scenario")
scenario_mode = st.sidebar.radio(
    "Choose a demo scenario",
    ["Single Incident", "Multi-Casualty Contention"],
    help="Single Incident shows capability matching + policy enforcement. "
         "Multi-Casualty Contention adds negotiation between agents when "
         "two casualties need the same scarce resource.",
)
st.sidebar.markdown("---")

resources = default_resources()
hospitals = default_hospitals()
policies = default_policies()

# ===========================================================================
# SCENARIO 1: Single Incident
# ===========================================================================
if scenario_mode == "Single Incident":
    st.sidebar.caption(
        "Based on the 'Binni' coalition SAR scenario from Bradshaw et al. "
        "(AAAI-04). Edit the incident below and re-run to see how the "
        "agents' decisions and explanations change."
    )

    base_incident = default_incident()
    injury = st.sidebar.selectbox("Injury type", ["burns", "trauma", "critical"], index=0)
    urgency = st.sidebar.selectbox("Urgency", ["routine", "priority", "critical"], index=2)
    location_nation = st.sidebar.selectbox(
        "Incident occurs in territory of",
        [Nation.ARABELLO.value, Nation.GAOAN.value, Nation.US.value],
        index=0,
    )
    enforce_policies = st.sidebar.checkbox("Enforce coalition (KAoS) policies", value=True)
    required_caps = st.sidebar.multiselect(
        "Required rescue-asset capabilities",
        ["medic", "winch", "night_vision", "over_water_rescue"],
        default=["medic", "winch"],
        help="Tip: the default ('medic', 'winch') lets both the Gaoan and US "
             "helicopters qualify on capability, which is what makes the "
             "policy-driven exclusion of the Gaoan aircraft visible below.",
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown("**Available resources**")
    for r in resources:
        st.sidebar.write(f"- {r.name} ({r.nation.value})")

    st.sidebar.markdown("**Coalition policies in force**" if enforce_policies else "**Policies disabled**")
    if enforce_policies:
        for p in policies:
            st.sidebar.caption(f"`{p.id}` {p.description}")

    run_clicked = st.sidebar.button("▶ Run Coordination", type="primary", use_container_width=True)

    incident = Incident(
        id="INC-1",
        callsign=base_incident.callsign,
        location=base_incident.location,
        location_nation=Nation(location_nation),
        injury=injury,
        urgency=urgency,
        required_capabilities=required_caps,
    )

    if not run_clicked and "single_result" not in st.session_state:
        st.info("Configure the scenario in the sidebar, then click **Run Coordination** to watch the agents work.")

    if run_clicked:
        bus = MessageBus()
        matchmaker = ResourceMatchmakerAgent(bus)
        policy_agent = PolicyAgent(bus, policies if enforce_policies else [])
        hospital_agent = HospitalInfoAgent(bus)
        notifier = NotificationAgent(bus)
        coordinator = CoordinatorAgent(bus, matchmaker, policy_agent, hospital_agent, notifier)

        task, selected, hospital, allowed, needs_approval, denied = coordinator.run(
            incident, resources, hospitals
        )
        st.session_state["single_result"] = dict(
            bus=bus, task=task, selected=selected, hospital=hospital,
            allowed=allowed, needs_approval=needs_approval, denied=denied,
            incident=incident,
        )

    if "single_result" in st.session_state:
        res = st.session_state["single_result"]
        bus, task = res["bus"], res["task"]
        selected, hospital = res["selected"], res["hospital"]
        incident = res["incident"]

        tab_log, tab_map, tab_plan, tab_decision = st.tabs(
            ["💬 Agent Message Log", "🗺️ Scenario Map", "📋 I-N-C-A Task Plan", "✅ Decision & Rationale"]
        )

        with tab_log:
            render_message_log(bus, "Live inter-agent coordination, in the order it actually executed.")

        with tab_map:
            render_map(resources, hospitals, [incident])

        with tab_plan:
            render_task_plan(task)

        with tab_decision:
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("### Tasked rescue asset")
                if selected:
                    st.success(f"**{selected.name}**  \nETA: {selected.eta_minutes(incident.location)} min")
                else:
                    st.error("No resource could be tasked automatically.")
            with col2:
                st.markdown("### Receiving hospital")
                if hospital:
                    st.success(f"**{hospital.name}**  \n{hospital.location.distance_km(incident.location):.0f} km away")
                else:
                    st.error("No suitable hospital found.")

            if res["needs_approval"]:
                st.warning("**Human approval required** before these assets can be tasked:")
                for r, p in res["needs_approval"]:
                    st.write(f"- {r.name} — policy `{p.id}`: {p.description}")
                if st.button("👤 Approve first pending resource (simulate human-in-the-loop)"):
                    st.success(f"Approved: {res['needs_approval'][0][0].name}. Re-run coordination to task it.")

            if res["denied"]:
                st.error("**Excluded by coalition policy:**")
                for r, p in res["denied"]:
                    st.write(f"- {r.name} — policy `{p.id}`: {p.description}")

            st.markdown("---")
            st.markdown(
                "This is the same kind of explanation the paper's system was designed to "
                "produce for human operators: **not just an answer, but a transparent, "
                "step-by-step account of why each candidate was accepted, rejected, or "
                "escalated for approval.**"
            )

# ===========================================================================
# SCENARIO 2: Multi-Casualty Contention (negotiation)
# ===========================================================================
else:
    st.sidebar.caption(
        "Two casualties go down at once near the same stretch of coastline. "
        "Only one coalition helicopter is both capability-eligible and "
        "policy-cleared to reach either of them — watch the agents "
        "negotiate who gets it."
    )

    incidents = default_multi_incident_scenario()
    inc1, inc2 = incidents

    st.sidebar.markdown(f"**{inc1.callsign}**")
    inc1.urgency = st.sidebar.selectbox(f"{inc1.callsign} urgency", ["routine", "priority", "critical"], index=2, key="u1")
    inc1.injury = st.sidebar.selectbox(f"{inc1.callsign} injury", ["burns", "trauma", "critical"], index=0, key="j1")

    st.sidebar.markdown(f"**{inc2.callsign}**")
    inc2.urgency = st.sidebar.selectbox(f"{inc2.callsign} urgency", ["routine", "priority", "critical"], index=1, key="u2")
    inc2.injury = st.sidebar.selectbox(f"{inc2.callsign} injury", ["burns", "trauma", "critical"], index=1, key="j2")

    enforce_policies = st.sidebar.checkbox("Enforce coalition (KAoS) policies", value=True, key="policy2")

    st.sidebar.markdown("---")
    st.sidebar.markdown("**Available resources**")
    for r in resources:
        st.sidebar.write(f"- {r.name} ({r.nation.value})")
    st.sidebar.caption(
        "Both incidents require `medic` + `winch`: the patrol boat has no "
        "winch, and the Gaoan helicopter is policy-denied in Arabello "
        "territory — leaving one real contender for two casualties."
    )

    run_clicked2 = st.sidebar.button("▶ Run Negotiation", type="primary", use_container_width=True)

    if not run_clicked2 and "multi_result" not in st.session_state:
        st.info("Configure both casualties in the sidebar, then click **Run Negotiation** to watch the agents contend for the scarce helicopter.")

    if run_clicked2:
        bus2 = MessageBus()
        matchmaker2 = ResourceMatchmakerAgent(bus2)
        policy_agent2 = PolicyAgent(bus2, policies if enforce_policies else [])
        hospital_agent2 = HospitalInfoAgent(bus2)
        notifier2 = NotificationAgent(bus2)
        multi_coord = MultiIncidentCoordinatorAgent(bus2, matchmaker2, policy_agent2, hospital_agent2, notifier2)

        task2, results2, bids2, allocation2 = multi_coord.run(incidents, resources, hospitals)
        st.session_state["multi_result"] = dict(
            bus=bus2, task=task2, results=results2, bids=bids2,
            allocation=allocation2, incidents=incidents,
        )

    if "multi_result" in st.session_state:
        res2 = st.session_state["multi_result"]
        bus2, task2 = res2["bus"], res2["task"]
        results2, incidents = res2["results"], res2["incidents"]

        tab_log2, tab_bids, tab_map2, tab_plan2 = st.tabs(
            ["💬 Negotiation Log", "📊 Bids & Allocation", "🗺️ Scenario Map", "📋 Combined Task Plan"]
        )

        with tab_log2:
            render_message_log(bus2, "Every advocate's bid and the resolver's negotiation decisions, in execution order.")

        with tab_bids:
            st.markdown("### Outcome per casualty")
            rows = []
            for r in results2:
                inc = r["incident"]
                rows.append({
                    "Casualty": inc.callsign,
                    "Urgency": inc.urgency,
                    "Priority score": inc.priority_score(),
                    "Injury": inc.injury,
                    "Assigned resource": r["resource"].name if r["resource"] else "— UNRESOLVED (mutual aid) —",
                    "Assigned hospital": r["hospital"].name if r["hospital"] else "—",
                })
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

            st.markdown("### Raw bids (before negotiation)")
            st.caption("Each incident's ranked, capability + policy-eligible resources, before contention was resolved.")
            for inc in incidents:
                bid_list = res2["bids"].get(inc.id, [])
                names = ", ".join(f"{r.name} (ETA {r.eta_minutes(inc.location)} min)" for r in bid_list) or "none"
                st.write(f"- **{inc.callsign}**: {names}")

        with tab_map2:
            render_map(resources, hospitals, incidents)

        with tab_plan2:
            render_task_plan(task2)

        st.markdown("---")
        unresolved = [r for r in results2 if r["resource"] is None]
        if unresolved:
            st.warning(
                "**"
                + ", ".join(r["incident"].callsign for r in unresolved)
                + "** could not be assigned a resource through this coalition's own assets and "
                "would be escalated as a mutual-aid request to neighboring coalition partners — "
                "exactly the kind of unresolved issue the paper's I-X plans are meant to surface "
                "to a human operator rather than silently drop."
            )
        else:
            st.success("Every casualty was successfully assigned a resource and a receiving hospital.")
        st.markdown(
            "This mirrors a well-known multi-agent coordination pattern (the **Contract Net "
            "Protocol**, Smith 1980) that sits naturally alongside the paper's architecture: "
            "each casualty is represented by its own advocate agent that bids for eligible "
            "assets, and a resolver agent allocates contested resources by triage priority — "
            "with the loser explicitly re-queued or escalated, never silently dropped."
        )
