from pathlib import Path

import pandas as pd
import streamlit as st

from aqfl.results import load_result


RESULTS = Path(__file__).resolve().parents[1] / "results"
st.set_page_config(page_title="AQ-FL results", layout="wide")
st.title("AQ-FL research results")
runs = []
for path in sorted(RESULTS.iterdir()):
    if not path.is_dir() or path.name.startswith("smoke_"): continue
    try:
        load_result(path)
        runs.append(path)
    except (FileNotFoundError, KeyError, RuntimeError):
        pass
if not runs:
    st.info("No completed full runs are available. Start one with `aqfl run --config ...`.")
    st.stop()

chosen = st.selectbox("Completed run", runs, format_func=lambda path: path.name)
config, tables = load_result(chosen)
seed = tables["seed_metrics"]
rounds = tables["round_metrics"]
selection = tables["selection_metrics"]
overview, utility, clients, security, overhead, limitations = st.tabs(["Overview", "Training and utility", "Client selection", "Security", "Latency and communication", "Limitations"])

with overview:
    st.subheader("Experiment settings")
    st.dataframe(pd.DataFrame([config]).T.rename(columns={0: "Value"}).astype(str), width="stretch")
    st.caption("One ten-client, single-machine simulation. Smoke runs are excluded here.")

with utility:
    st.subheader("Validation and test utility")
    columns = [name for name in seed if name.startswith(("validation_", "test_"))]
    st.dataframe(seed[columns].round(4), width="stretch")
    st.line_chart(rounds.set_index("round")[["validation_ap", "validation_auc_roc"]])
    st.caption("The best round and F1 threshold are selected on validation data; test metrics are reported once.")

with clients:
    st.subheader("Selected clients by round")
    st.dataframe(selection.round(4), width="stretch")
    st.caption("Malicious-client fields use simulated ground truth; the filter does not receive these identities.")

with security:
    if "backdoor_asr" in tables:
        st.subheader("Triggered fraud outcomes")
        st.dataframe(tables["backdoor_asr"].round(4), width="stretch")
    st.write("Message authentication, committee reconstruction and mask cancellation are checked by `aqfl verify` and by runtime rejection checks. A completed run is not a formal security proof.")

with overhead:
    st.subheader("Per-round processing")
    setup_bytes = int(seed.iloc[0]["setup_communication_bytes"])
    protocol_bytes = int(rounds["total_protocol_bytes"].sum())
    reference_bytes = int(rounds["plaintext_reference_bytes"].sum())
    first, second, third = st.columns(3)
    first.metric("Setup payload", f"{setup_bytes:,} bytes")
    second.metric("Recurring expansion", f"{protocol_bytes / reference_bytes:.4f}×")
    third.metric("Setup-inclusive expansion", f"{(setup_bytes + protocol_bytes) / reference_bytes:.4f}×")
    timing = [name for name in rounds if name.endswith("_ms") or name == "round_duration_seconds"]
    st.dataframe(rounds[["round", *timing]].round(4), width="stretch")
    communication = [name for name in rounds if name.endswith("_bytes") or name == "communication_expansion"]
    st.dataframe(rounds[["round", *communication]].round(4), width="stretch")
    st.caption("Times are milliseconds except round_duration_seconds. Byte counts are application-level payloads across logical boundaries, not physical network traffic.")

with limitations:
    st.write("Ten simulated clients on one machine; an honest-but-curious aggregation server; three semi-honest, non-colluding Ray committee actors. Their separation is logical, not physical or organisational.")
    st.write("No active committee faults or client dropout. Attacks are static and non-adaptive. Sketch-to-update consistency is assumed rather than proven.")
    st.write("The server receives the distance matrix and selected aggregate. Pooled training-data preprocessing is a simulation assumption. Update confidentiality is not differential privacy. Correctness tests are not a formal security proof or a claim of deployment readiness.")
