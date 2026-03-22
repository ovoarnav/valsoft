from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from flask import Flask, abort, render_template_string, request

from pipeline_runner import run_pipeline_from_web

app = Flask(__name__)

PROJECT_ROOT = Path(__file__).expanduser().resolve().parent

# Point this at your demo config location
CONFIG_PATH = (
    PROJECT_ROOT
    / "data"
    / "dockmaster_demo_dataset_v1"
    / "dockmaster_demo_config.json"
)

# In-memory demo store for technician-side marketplace
LATEST_TECHNICIAN_CATALOG: list[dict[str, Any]] = []


def load_demo_config() -> dict[str, Any]:
    if not CONFIG_PATH.exists():
        raise FileNotFoundError(f"Missing config file: {CONFIG_PATH}")

    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    if "boats" not in data or not isinstance(data["boats"], list):
        raise ValueError("dockmaster_demo_config.json must contain a top-level 'boats' list.")

    return data


def get_boats() -> list[dict[str, Any]]:
    return load_demo_config()["boats"]


def get_boat_by_id(vessel_id: str) -> dict[str, Any]:
    for boat in get_boats():
        if str(boat["vessel_id"]) == str(vessel_id):
            return boat
    raise KeyError(f"Boat with vessel_id={vessel_id} not found.")


def get_damage_option(boat: dict[str, Any], damage_key: str) -> dict[str, Any]:
    for option in boat.get("damage_options", []):
        if option["key"] == damage_key:
            return option
    raise KeyError(f"Damage option '{damage_key}' not found for vessel_id={boat['vessel_id']}.")


def require_boat_and_damage(vessel_id: str, damage_key: str) -> tuple[dict[str, Any], dict[str, Any]]:
    try:
        boat = get_boat_by_id(vessel_id)
        damage = get_damage_option(boat, damage_key)
        return boat, damage
    except KeyError as e:
        abort(404, str(e))


def estimate_external_market_price(part_row: dict[str, Any]) -> tuple[float | None, str]:
    """
    Demo benchmark layer for technician-side price comparison.
    This is category-based so the marketplace can show believable savings.
    """
    part_name = str(part_row.get("part_name", "")).lower()
    part_id = str(part_row.get("part_id", "")).lower()
    subsystem = str(part_row.get("subsystem", "")).lower()
    text = f"{part_name} {part_id} {subsystem}"

    # Premium sterndrive / upper drive type pricing
    if "bravo" in text or "upper" in text or "sterndrive" in text or "outdrive" in text:
        return 2500.0, "External used-market benchmark"

    # Hydraulic helm / high-end steering
    if "1275v" in text or "helm pump" in text or ("helm" in text and "hydraulic" in text):
        return 2627.76, "Marine retail benchmark"

    # Generic helm / steering
    if "helm" in text or "steering" in text:
        return 208.91, "External steering benchmark"

    # Chartplotter / MFD / GPS electronics
    if "chartplotter" in text or "gps" in text or "mfd" in text or "display" in text:
        return 1901.20, "External electronics benchmark"

    # Battery charger
    if "battery charger" in text or "charger" in text:
        return 1246.46, "External charger benchmark"

    # Alternator / starter / electrical hardware
    if "alternator" in text:
        return 420.0, "External electrical benchmark"
    if "starter" in text:
        return 360.0, "External electrical benchmark"
    if "electrical panel" in text or "panel" in text:
        return 850.0, "External electrical benchmark"
    if "wiring harness" in text or "harness" in text:
        return 300.0, "External electrical benchmark"

    # Pumps
    if "raw water pump" in text:
        return 650.0, "External pump benchmark"
    if "fuel pump" in text:
        return 480.0, "External pump benchmark"
    if "bilge pump" in text:
        return 220.0, "External pump benchmark"

    # Trim / steering related
    if "trim tab motor" in text:
        return 525.0, "External trim-system benchmark"
    if "hydraulic" in text:
        return 780.0, "External hydraulic benchmark"

    return None, "Benchmark pending"


def build_technician_catalog_from_result(
    scored_parts: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Turn salvage pipeline output into a technician storefront table.
    """
    catalog: list[dict[str, Any]] = []

    for row in scored_parts:
        status = str(row.get("status", "")).lower()
        if status not in {"salvageable", "discounted", "inspect"}:
            continue

        try:
            adjusted_value_num = float(row.get("adjusted_part_value"))
        except (TypeError, ValueError):
            continue

        if adjusted_value_num <= 0:
            continue

        external_price, benchmark_label = estimate_external_market_price(row)
        our_price = round(adjusted_value_num * 1.12, 2)

        savings = None
        savings_pct = None
        if external_price is not None:
            savings = round(external_price - our_price, 2)
            if external_price > 0:
                savings_pct = round((savings / external_price) * 100, 1)

        catalog.append(
            {
                "part_id": row.get("part_id"),
                "part_name": row.get("part_name"),
                "subsystem": row.get("subsystem"),
                "status": status,
                "gross_part_value": row.get("gross_part_value"),
                "adjusted_part_value": adjusted_value_num,
                "our_price": our_price,
                "external_market_price": external_price,
                "benchmark_label": benchmark_label,
                "savings": savings,
                "savings_pct": savings_pct,
                "rule_applied": row.get("rule_applied"),
                "reason": row.get("reason"),
            }
        )

    catalog.sort(
        key=lambda x: (
            x["savings"] is None,
            -(x["savings"] or 0),
            -x["our_price"],
        )
    )
    return catalog


BASE_HTML = """
<!doctype html>
<html lang="en">
<head>
    <meta charset="utf-8">
    <title>DockMaster Demo</title>
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <style>
        :root {
            --bg: #0b1020;
            --panel: #121933;
            --panel-2: #1a2345;
            --text: #e8ecf8;
            --muted: #a9b2d0;
            --accent: #5da8ff;
            --good: #20c997;
            --warn: #ffb020;
            --bad: #ff6b6b;
            --border: rgba(255,255,255,0.10);
        }

        * { box-sizing: border-box; }

        body {
            margin: 0;
            font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
            background: linear-gradient(180deg, #0a0f1d 0%, #0f1730 100%);
            color: var(--text);
        }

        .container {
            max-width: 1320px;
            margin: 0 auto;
            padding: 32px 20px 56px;
        }

        .nav {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 28px;
            gap: 20px;
        }

        .brand {
            font-size: 1.4rem;
            font-weight: 800;
            letter-spacing: 0.02em;
        }

        .nav-links {
            display: flex;
            gap: 18px;
            flex-wrap: wrap;
        }

        .nav a {
            color: var(--text);
            text-decoration: none;
            opacity: 0.9;
        }

        .hero {
            background: rgba(255,255,255,0.04);
            border: 1px solid var(--border);
            border-radius: 22px;
            padding: 28px;
            margin-bottom: 28px;
            backdrop-filter: blur(8px);
        }

        .hero h1, .hero h2, .hero h3 {
            margin-top: 0;
        }

        .grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(340px, 1fr));
            gap: 20px;
        }

        .card {
            background: rgba(255,255,255,0.05);
            border: 1px solid var(--border);
            border-radius: 22px;
            padding: 20px;
            box-shadow: 0 12px 35px rgba(0,0,0,0.20);
        }

        .boat-image {
            height: 180px;
            border-radius: 18px;
            background: linear-gradient(135deg, #243b73 0%, #0f9bff 100%);
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 52px;
            margin-bottom: 16px;
        }

        .muted {
            color: var(--muted);
        }

        .pill {
            display: inline-block;
            padding: 6px 10px;
            border-radius: 999px;
            font-size: 0.85rem;
            background: rgba(93,168,255,0.15);
            color: #b9d7ff;
            border: 1px solid rgba(93,168,255,0.25);
        }

        .warn-box, .good-box, .info-box {
            border-radius: 18px;
            padding: 16px;
            margin: 18px 0;
            border: 1px solid var(--border);
        }

        .warn-box {
            background: rgba(255,176,32,0.12);
            border-color: rgba(255,176,32,0.35);
        }

        .good-box {
            background: rgba(32,201,151,0.12);
            border-color: rgba(32,201,151,0.35);
        }

        .info-box {
            background: rgba(93,168,255,0.12);
            border-color: rgba(93,168,255,0.35);
        }

        .btn, button {
            background: var(--accent);
            color: white;
            border: none;
            border-radius: 14px;
            padding: 12px 16px;
            font-size: 0.98rem;
            font-weight: 700;
            cursor: pointer;
            text-decoration: none;
            display: inline-block;
        }

        .btn.secondary {
            background: transparent;
            border: 1px solid var(--border);
            color: var(--text);
        }

        .btn.warn {
            background: var(--warn);
            color: #1d1400;
        }

        form {
            margin: 0;
        }

        label {
            display: block;
            margin-bottom: 8px;
            font-weight: 700;
        }

        select, input {
            width: 100%;
            background: rgba(255,255,255,0.06);
            color: var(--text);
            border: 1px solid var(--border);
            border-radius: 14px;
            padding: 12px 14px;
            margin-bottom: 14px;
        }

        option {
            color: black;
        }

        table {
            width: 100%;
            border-collapse: collapse;
            margin-top: 12px;
            font-size: 0.95rem;
        }

        th, td {
            text-align: left;
            padding: 12px 10px;
            border-bottom: 1px solid rgba(255,255,255,0.08);
            vertical-align: top;
        }

        th {
            color: #c9d3f1;
            font-weight: 800;
        }

        .actions {
            display: flex;
            gap: 12px;
            flex-wrap: wrap;
            margin-top: 14px;
        }

        .split {
            display: grid;
            grid-template-columns: 1.15fr 0.85fr;
            gap: 20px;
        }

        .small {
            font-size: 0.9rem;
        }

        .positive {
            color: #7ef0b7;
            font-weight: 700;
        }

        .negative {
            color: #ff8d8d;
            font-weight: 700;
        }

        @media (max-width: 900px) {
            .split {
                grid-template-columns: 1fr;
            }
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="nav">
            <div class="brand">DockMaster Recovery Demo</div>
            <div class="nav-links">
                <a href="{{ url_for('home') }}">Home</a>
                <a href="{{ url_for('dockmaster') }}">DockMaster</a>
                <a href="{{ url_for('technician_store') }}">Technician</a>
            </div>
        </div>
        {{ body|safe }}
    </div>
</body>
</html>
"""


def render_page(body_template: str, **context: Any):
    rendered_body = render_template_string(body_template, **context)
    return render_template_string(BASE_HTML, body=rendered_body)


@app.route("/")
def home():
    body = """
    <div class="hero">
        <h1>Marine Recovery Decision Demo</h1>
        <p class="muted">
            Choose your role. DockMaster evaluates whether a damaged vessel should be repaired
            or decommissioned. Technician views approved recovery parts and compares our pricing
            with outside-market benchmarks.
        </p>
        <div class="actions">
            <a class="btn" href="{{ url_for('dockmaster') }}">I am DockMaster</a>
            <a class="btn secondary" href="{{ url_for('technician_store') }}">I am Technician</a>
        </div>
    </div>
    """
    return render_page(body)


@app.route("/dockmaster")
def dockmaster():
    boats = get_boats()

    body = """
    <div class="hero">
        <h1>DockMaster Intake</h1>
        <p class="muted">
            Select a vessel and damage scenario. The system compares repair cost to vessel value.
            If repair exceeds value, the operator is prompted to consider decommissioning and salvage recovery.
        </p>
    </div>

    <div class="grid">
        {% for boat in boats %}
        <div class="card">
            <div class="boat-image">🛥️</div>
            <div class="pill">Vessel ID {{ boat.vessel_id }}</div>
            <h3 style="margin-bottom:8px;">{{ boat.display_name }}</h3>
            <p class="muted" style="margin-top:0;">{{ boat.description }}</p>
            <p><strong>Estimated vessel value:</strong> ${{ "{:,.0f}".format(boat.market_value) }}</p>

            <form method="post" action="{{ url_for('evaluate_damage') }}">
                <input type="hidden" name="vessel_id" value="{{ boat.vessel_id }}">
                <label for="damage_key_{{ boat.vessel_id }}">Select damage scenario</label>
                <select name="damage_key" id="damage_key_{{ boat.vessel_id }}" required>
                    <option value="" disabled selected>Choose a scenario</option>
                    {% for option in boat.damage_options %}
                    <option value="{{ option.key }}">
                        {{ option.label }} — Repair Cost: ${{ "{:,.0f}".format(option.repair_cost) }}
                    </option>
                    {% endfor %}
                </select>
                <button type="submit">Evaluate vessel</button>
            </form>
        </div>
        {% endfor %}
    </div>
    """
    return render_page(body, boats=boats)


@app.route("/dockmaster/evaluate", methods=["POST"])
def evaluate_damage():
    vessel_id = request.form.get("vessel_id", "").strip()
    damage_key = request.form.get("damage_key", "").strip()

    if not vessel_id or not damage_key:
        abort(400, "Missing vessel_id or damage_key.")

    boat, damage = require_boat_and_damage(vessel_id, damage_key)

    market_value = float(boat["market_value"])
    repair_cost = float(damage["repair_cost"])
    estimated_loss = repair_cost - market_value
    should_decommission = repair_cost > market_value

    body = """
    <div class="hero">
        <h1>Repair vs Vessel Value</h1>
        <p class="muted">
            Review the economic comparison before deciding whether to decommission the vessel.
        </p>
    </div>

    <div class="split">
        <div class="card">
            <div class="boat-image">🛥️</div>
            <div class="pill">Vessel ID {{ boat.vessel_id }}</div>
            <h2>{{ boat.display_name }}</h2>
            <p class="muted">{{ boat.description }}</p>

            <table>
                <tr><th>Selected damage</th><td>{{ damage.label }}</td></tr>
                <tr><th>Technician note sent to model</th><td>{{ damage.note_text }}</td></tr>
                <tr><th>Estimated vessel value</th><td>${{ "{:,.0f}".format(market_value) }}</td></tr>
                <tr><th>Estimated repair cost</th><td>${{ "{:,.0f}".format(repair_cost) }}</td></tr>
                <tr><th>Repair minus value</th><td>${{ "{:,.0f}".format(estimated_loss) }}</td></tr>
            </table>

            {% if should_decommission %}
            <div class="warn-box">
                <h3 style="margin-top:0;">Repair exceeds vessel value</h3>
                <p>
                    This scenario should trigger a decommissioning review.
                    Proceed to salvage analysis to estimate recoverable parts and potential salvage return.
                </p>
            </div>

            <form method="post" action="{{ url_for('decommission_vessel') }}">
                <input type="hidden" name="vessel_id" value="{{ boat.vessel_id }}">
                <input type="hidden" name="damage_key" value="{{ damage.key }}">
                <button type="submit" class="btn warn">Yes — consider decommissioning</button>
            </form>
            {% else %}
            <div class="good-box">
                <h3 style="margin-top:0;">Repair appears economically viable</h3>
                <p>
                    This scenario does not automatically justify decommissioning.
                    For demo purposes, you can still force the salvage pipeline to inspect the output.
                </p>
            </div>

            <form method="post" action="{{ url_for('decommission_vessel') }}">
                <input type="hidden" name="vessel_id" value="{{ boat.vessel_id }}">
                <input type="hidden" name="damage_key" value="{{ damage.key }}">
                <button type="submit">Run salvage pipeline anyway</button>
            </form>
            {% endif %}

            <div class="actions">
                <a class="btn secondary" href="{{ url_for('dockmaster') }}">Back to vessels</a>
            </div>
        </div>

        <div class="card">
            <h3>Why this matters</h3>
            <p class="muted">
                The point of the product is not just damage classification. It is turning damage intelligence
                into an operational decision:
            </p>
            <ul>
                <li>Should the vessel be repaired?</li>
                <li>Should it be decommissioned?</li>
                <li>If decommissioned, what parts can be recovered?</li>
                <li>What salvage value might be realized?</li>
            </ul>
        </div>
    </div>
    """
    return render_page(
        body,
        boat=boat,
        damage=damage,
        market_value=market_value,
        repair_cost=repair_cost,
        estimated_loss=estimated_loss,
        should_decommission=should_decommission,
    )


@app.route("/dockmaster/decommission", methods=["POST"])
def decommission_vessel():
    global LATEST_TECHNICIAN_CATALOG

    vessel_id = request.form.get("vessel_id", "").strip()
    damage_key = request.form.get("damage_key", "").strip()

    if not vessel_id or not damage_key:
        abort(400, "Missing vessel_id or damage_key.")

    boat, damage = require_boat_and_damage(vessel_id, damage_key)

    note_id = f"web_note_{vessel_id}_{damage_key}"

    result = run_pipeline_from_web(
        vessel_id=vessel_id,
        note_id=note_id,
        note_text=damage["note_text"],
        save_output_files=False,
    )

    prediction = result["prediction"]
    mapped_failures = result["mapped_failures"]
    scored_parts = result["scored_parts"]
    vessel_summary = result["vessel_summary"]
    summary = vessel_summary[0] if vessel_summary else {}

    LATEST_TECHNICIAN_CATALOG = build_technician_catalog_from_result(scored_parts)

    body = """
    <div class="hero">
        <h1>Salvage Analysis Output</h1>
        <p class="muted">
            The decommissioning path has been triggered. Below is the actual pipeline output for the selected vessel and scenario.
        </p>
    </div>

    <div class="split">
        <div class="card">
            <div class="pill">Vessel ID {{ boat.vessel_id }}</div>
            <h2>{{ boat.display_name }}</h2>
            <p class="muted">{{ boat.description }}</p>

            <div class="info-box">
                <h3 style="margin-top:0;">Model prediction</h3>
                <table>
                    <tr><th>Subsystem</th><td>{{ prediction.subsystem }}</td></tr>
                    <tr><th>Subsystem confidence</th><td>{{ "%.3f"|format(prediction.subsystem_confidence) }}</td></tr>
                    <tr><th>Failure mode</th><td>{{ prediction.failure_mode }}</td></tr>
                    <tr><th>Failure confidence</th><td>{{ "%.3f"|format(prediction.failure_mode_confidence) }}</td></tr>
                </table>
            </div>

            <div class="good-box">
                <h3 style="margin-top:0;">Vessel salvage summary</h3>
                {% if summary %}
                <table>
                    {% for k, v in summary.items() %}
                    <tr>
                        <th>{{ k }}</th>
                        <td>{{ v }}</td>
                    </tr>
                    {% endfor %}
                </table>
                {% else %}
                <p>No vessel summary returned.</p>
                {% endif %}
            </div>

            <div class="actions">
                <a class="btn secondary" href="{{ url_for('dockmaster') }}">Back to vessels</a>

                <form method="post" action="{{ url_for('inspect_parts') }}">
                    <input type="hidden" name="vessel_id" value="{{ boat.vessel_id }}">
                    <input type="hidden" name="damage_key" value="{{ damage.key }}">
                    <button type="submit">Would you wish to inspect parts for this?</button>
                </form>

                <a class="btn" href="{{ url_for('technician_store') }}">View technician marketplace</a>
            </div>
        </div>

        <div class="card">
            <h3>Mapped failures</h3>
            {% if mapped_failures %}
            <table>
                <thead>
                    <tr>
                        {% for col in mapped_failures[0].keys() %}
                        <th>{{ col }}</th>
                        {% endfor %}
                    </tr>
                </thead>
                <tbody>
                    {% for row in mapped_failures %}
                    <tr>
                        {% for value in row.values() %}
                        <td>{{ value }}</td>
                        {% endfor %}
                    </tr>
                    {% endfor %}
                </tbody>
            </table>
            {% else %}
            <p class="muted">No mapped failures returned.</p>
            {% endif %}
        </div>
    </div>

    <div class="card" style="margin-top:20px;">
        <h3>All scored parts</h3>
        {% if scored_parts %}
        <table>
            <thead>
                <tr>
                    <th>part_id</th>
                    <th>part_name</th>
                    <th>subsystem</th>
                    <th>status</th>
                    <th>gross_part_value</th>
                    <th>adjusted_part_value</th>
                    <th>rule_applied</th>
                    <th>reason</th>
                </tr>
            </thead>
            <tbody>
                {% for row in scored_parts %}
                <tr>
                    <td>{{ row.get("part_id") }}</td>
                    <td>{{ row.get("part_name") }}</td>
                    <td>{{ row.get("subsystem") }}</td>
                    <td>{{ row.get("status") }}</td>
                    <td>{{ row.get("gross_part_value") }}</td>
                    <td>{{ row.get("adjusted_part_value") }}</td>
                    <td>{{ row.get("rule_applied") }}</td>
                    <td>{{ row.get("reason") }}</td>
                </tr>
                {% endfor %}
            </tbody>
        </table>
        {% else %}
        <p class="muted">No scored parts returned.</p>
        {% endif %}
    </div>
    """
    return render_page(
        body,
        boat=boat,
        damage=damage,
        prediction=prediction,
        mapped_failures=mapped_failures,
        scored_parts=scored_parts,
        summary=summary,
    )


@app.route("/dockmaster/inspect-parts", methods=["POST"])
def inspect_parts():
    vessel_id = request.form.get("vessel_id", "").strip()
    damage_key = request.form.get("damage_key", "").strip()

    if not vessel_id or not damage_key:
        abort(400, "Missing vessel_id or damage_key.")

    boat, damage = require_boat_and_damage(vessel_id, damage_key)

    note_id = f"web_note_{vessel_id}_{damage_key}"

    result = run_pipeline_from_web(
        vessel_id=vessel_id,
        note_id=note_id,
        note_text=damage["note_text"],
        save_output_files=False,
    )

    scored_parts = result["scored_parts"]

    inspectable_parts = [
        row for row in scored_parts
        if str(row.get("status", "")).lower() in {"salvageable", "discounted", "inspect"}
    ]

    body = """
    <div class="hero">
        <h1>Parts Inspection View</h1>
        <p class="muted">
            These are the parts worth inspecting after the vessel enters the recovery flow.
        </p>
    </div>

    <div class="card">
        <div class="pill">Vessel ID {{ boat.vessel_id }}</div>
        <h2>{{ boat.display_name }}</h2>
        <p class="muted">{{ damage.label }}</p>

        {% if inspectable_parts %}
        <table>
            <thead>
                <tr>
                    <th>part_id</th>
                    <th>part_name</th>
                    <th>subsystem</th>
                    <th>status</th>
                    <th>gross_part_value</th>
                    <th>adjusted_part_value</th>
                    <th>rule_applied</th>
                    <th>reason</th>
                </tr>
            </thead>
            <tbody>
                {% for row in inspectable_parts %}
                <tr>
                    <td>{{ row.get("part_id") }}</td>
                    <td>{{ row.get("part_name") }}</td>
                    <td>{{ row.get("subsystem") }}</td>
                    <td>{{ row.get("status") }}</td>
                    <td>{{ row.get("gross_part_value") }}</td>
                    <td>{{ row.get("adjusted_part_value") }}</td>
                    <td>{{ row.get("rule_applied") }}</td>
                    <td>{{ row.get("reason") }}</td>
                </tr>
                {% endfor %}
            </tbody>
        </table>
        {% else %}
        <p class="muted">No inspectable parts were returned for this scenario.</p>
        {% endif %}

        <div class="actions">
            <a class="btn secondary" href="{{ url_for('dockmaster') }}">Back to vessels</a>
            <a class="btn" href="{{ url_for('technician_store') }}">Go to technician side</a>
        </div>
    </div>
    """
    return render_page(
        body,
        boat=boat,
        damage=damage,
        inspectable_parts=inspectable_parts,
    )


@app.route("/technician")
def technician_store():
    catalog = LATEST_TECHNICIAN_CATALOG

    body = """
    <div class="hero">
        <h1>Technician Parts Marketplace</h1>
        <p class="muted">
            These are approved recovery candidates surfaced from the DockMaster salvage flow.
            We price them slightly above internal salvage value, while aiming to remain below typical outside-market pricing.
        </p>
    </div>

    <div class="card" style="margin-bottom:20px;">
        <h3>What the technician side demonstrates</h3>
        <p class="muted">
            The difference is not that we somehow avoid all cost. The difference is that parts are already surfaced
            from the recovery workflow, triaged, and priced from the same system that identified the decommission opportunity.
            That makes procurement more direct and gives technicians a clearer economic comparison.
        </p>
    </div>

    {% if catalog %}
    <div class="card">
        <h3>Approved parts inventory</h3>
        <table>
            <thead>
                <tr>
                    <th>Part</th>
                    <th>Subsystem</th>
                    <th>Status</th>
                    <th>Our price</th>
                    <th>External market</th>
                    <th>You save</th>
                    <th>Benchmark</th>
                </tr>
            </thead>
            <tbody>
                {% for row in catalog %}
                <tr>
                    <td>
                        <strong>{{ row.part_name }}</strong><br>
                        <span class="muted">{{ row.part_id }}</span>
                    </td>
                    <td>{{ row.subsystem }}</td>
                    <td>{{ row.status }}</td>
                    <td>${{ "{:,.2f}".format(row.our_price) }}</td>
                    <td>
                        {% if row.external_market_price is not none %}
                            ${{ "{:,.2f}".format(row.external_market_price) }}
                        {% else %}
                            Benchmark pending
                        {% endif %}
                    </td>
                    <td>
                        {% if row.savings is not none %}
                            {% if row.savings >= 0 %}
                                <span class="positive">${{ "{:,.2f}".format(row.savings) }}</span>
                            {% else %}
                                <span class="negative">-${{ "{:,.2f}".format((-row.savings)) }}</span>
                            {% endif %}
                            {% if row.savings_pct is not none %}
                                <br><span class="muted">{{ row.savings_pct }}%</span>
                            {% endif %}
                        {% else %}
                            —
                        {% endif %}
                    </td>
                    <td>{{ row.benchmark_label }}</td>
                </tr>
                {% endfor %}
            </tbody>
        </table>
    </div>
    {% else %}
    <div class="card">
        <h3>No approved parts yet</h3>
        <p class="muted">
            Run a DockMaster decommission scenario first. Once the salvage pipeline executes,
            qualifying parts will show up here for the technician-side marketplace demo.
        </p>
        <div class="actions">
            <a class="btn" href="{{ url_for('dockmaster') }}">Go to DockMaster</a>
        </div>
    </div>
    {% endif %}
    """
    return render_page(body, catalog=catalog)


if __name__ == "__main__":
    app.run(debug=True, port=5001)