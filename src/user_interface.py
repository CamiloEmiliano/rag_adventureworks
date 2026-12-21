import os
from urllib.parse import urlparse, urlunparse

import requests
import streamlit as st


def get_gateway_headers() -> dict:
    """Return optional API authentication headers for gateway calls."""
    api_key = os.environ.get("APP_API_KEY", "").strip()
    if not api_key:
        return {}
    return {"X-API-Key": api_key}


def get_gateway_history_limit() -> int:
    """Return the bounded number of recent turns sent to the gateway."""
    raw_limit = os.environ.get("API_MAX_HISTORY_TURNS", "6")
    try:
        return max(int(raw_limit), 1)
    except ValueError:
        return 6


def bound_chat_history(history: list[dict]) -> list[dict]:
    """Return a bounded copy of the local chat state."""
    return history[-get_gateway_history_limit() :]


def get_gateway_health_timeout() -> float:
    """Return the bounded timeout for gateway readiness discovery."""
    raw_timeout = os.environ.get("GATEWAY_HEALTH_TIMEOUT", "5")
    try:
        return max(float(raw_timeout), 0.1)
    except ValueError:
        return 5.0


def get_gateway_timeout() -> tuple[float, float]:
    """Return connect/read timeout tuple for gateway requests."""
    connect_timeout = float(os.environ.get("GATEWAY_CONNECT_TIMEOUT", "10"))
    read_timeout = float(os.environ.get("GATEWAY_READ_TIMEOUT", "180"))
    return connect_timeout, read_timeout


def is_allowed_gateway_url(url: str) -> bool:
    """Return True only for explicitly allowed local or Compose gateway hosts."""
    parsed = urlparse(url)
    configured_hosts = {
        host.strip().lower()
        for host in os.environ.get("GATEWAY_ALLOWED_HOSTS", "").split(",")
        if host.strip()
    }
    allowed_hosts = {"127.0.0.1", "localhost"} | configured_hosts
    return (
        parsed.scheme in {"http", "https"}
        and parsed.hostname is not None
        and parsed.hostname.lower() in allowed_hosts
        and parsed.username is None
        and parsed.password is None
    )


def get_readiness_url(gateway_query_url: str) -> str:
    """Derive the gateway readiness URL from one configured query endpoint."""
    parsed = urlparse(gateway_query_url)
    return urlunparse((parsed.scheme, parsed.netloc, "/health/ready", "", "", ""))


def resolve_gateway_url(default_url: str = "http://127.0.0.1:8001/api/v1/query") -> str:
    """Return a query endpoint whose readiness check reports dependencies ready."""
    env_url = os.environ.get("GATEWAY_URL", "").strip()
    if env_url:
        return env_url

    candidate_urls = [default_url]
    for port in range(8000, 8011):
        candidate_urls.append(f"http://127.0.0.1:{port}/api/v1/query")
        candidate_urls.append(f"http://localhost:{port}/api/v1/query")

    for candidate in candidate_urls:
        try:
            response = requests.get(
                get_readiness_url(candidate),
                headers=get_gateway_headers(),
                timeout=get_gateway_health_timeout(),
            )
            if response.status_code != 200:
                continue
            payload = response.json()
            if isinstance(payload, dict) and payload.get("status") == "ready":
                return candidate
        except (requests.RequestException, ValueError):
            continue

    return default_url


def render_analytics_result(payload_data: dict) -> dict:
    """Render successful or failed analytics payloads in a consistent way."""
    execution_error = payload_data.get("execution_error")
    generated_sql = payload_data.get("generated_sql", "")

    if execution_error:
        st.error("PostgreSQL Compile/Execution Warning:")
        st.code(generated_sql, language="sql")
        st.caption(f"Error Details: {execution_error}")
        return {"content": "Query compilation failed at database execution boundary."}

    execution_results = payload_data.get("execution_results", [])
    total_records = payload_data.get("total_records", len(execution_results))
    st.markdown(
        f"**Query Route Verified:** Extracted {total_records} rows from the database catalog."
    )
    st.code(generated_sql, language="sql")
    if execution_results:
        st.dataframe(execution_results, use_container_width=True)
    else:
        st.info("No rows were returned for this query.")
    return {
        "content": "Data successfully compiled and loaded below.",
        "sql": generated_sql,
        "data": execution_results,
    }


def main() -> None:
    st.set_page_config(
        page_title="AdventureWorks Copilot",
        page_icon="📊",
        layout="wide",
    )

    gateway_url = resolve_gateway_url()
    if not is_allowed_gateway_url(gateway_url):
        st.error("Gateway URL must point to an explicitly allowed host for this demo.")
        st.stop()

    st.title("AdventureWorks Intelligent Enterprise Workspace")
    if "session_id" not in st.session_state:
        st.session_state.session_id = None
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    with st.sidebar:
        st.subheader("System Infrastructure Monitor")
        st.text("Compute Engine: RTX 3070 Local GPU")
        st.divider()
        if st.button("Reset Conversation Context", type="primary"):
            st.session_state.chat_history = []
            st.session_state.session_id = None
            st.rerun()

    for turn in st.session_state.chat_history:
        with st.chat_message(turn["role"]):
            st.markdown(turn["content"])
            if "sql" in turn:
                st.code(turn["sql"], language="sql")
            if "data" in turn:
                st.dataframe(turn["data"], use_container_width=True)

    if user_input := st.chat_input("Ask about departments, sales quotas, or order summaries..."):
        st.session_state.chat_history.append({"role": "user", "content": user_input})
        st.session_state.chat_history = bound_chat_history(st.session_state.chat_history)
        with st.chat_message("user"):
            st.markdown(user_input)
        with st.chat_message("assistant"):
            with st.spinner("Processing local pipeline loops..."):
                payload = {
                    "prompt": user_input,
                    "history": [
                        {"role": m["role"], "content": m["content"]}
                        for m in st.session_state.chat_history[:-1][-get_gateway_history_limit() :]
                    ],
                }
                if st.session_state.session_id:
                    payload["session_id"] = st.session_state.session_id
                try:
                    response = requests.post(
                        gateway_url,
                        json=payload,
                        headers=get_gateway_headers(),
                        timeout=get_gateway_timeout(),
                    )
                    if response.status_code == 200:
                        data = response.json()
                        st.session_state.session_id = data["session_id"]
                        route_taken = data["route"]
                        payload_data = data["payload"]
                        history_entry = {"role": "assistant"}
                        if route_taken == "GENERAL":
                            reply_text = payload_data["text_response"]
                            st.markdown(reply_text)
                            history_entry["content"] = reply_text
                        else:
                            analytics_result = render_analytics_result(payload_data)
                            history_entry.update(analytics_result)
                        st.session_state.chat_history.append(history_entry)
                        st.session_state.chat_history = bound_chat_history(
                            st.session_state.chat_history
                        )
                    else:
                        error_msg = response.json().get("detail", "Unknown validation block.")
                        st.error(f"Gateway Intercept: {error_msg}")
                        st.session_state.chat_history.append(
                            {"role": "assistant", "content": f"Blocked: {error_msg}"}
                        )
                        st.session_state.chat_history = bound_chat_history(
                            st.session_state.chat_history
                        )
                except requests.exceptions.ConnectionError:
                    st.error("Gateway Offline: Ensure api_gateway.py is running and reachable.")
                except requests.exceptions.ReadTimeout:
                    st.error(
                        "Gateway timeout: query is taking too long. "
                        "Try a simpler prompt or increase GATEWAY_READ_TIMEOUT."
                    )
                    st.session_state.chat_history.append(
                        {
                            "role": "assistant",
                            "content": (
                                "The gateway timed out while processing the request. "
                                "Please retry with a narrower query."
                            ),
                        }
                    )
                    st.session_state.chat_history = bound_chat_history(
                        st.session_state.chat_history
                    )


if __name__ == "__main__":
    main()
