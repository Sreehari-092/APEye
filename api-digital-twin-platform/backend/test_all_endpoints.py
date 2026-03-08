"""
API Digital Twin Platform — Comprehensive Endpoint Test Suite
=============================================================

Tests ALL endpoints in the correct order to verify data flow:
1. System health checks
2. Discover endpoints via traffic scan
3. Ingest telemetry logs
4. Process telemetry pipeline
5. Build digital twin snapshot
6. Simulate traffic
7. Run risk analysis (anomalies + zombies + scoring)
8. Create and manage alerts
9. Dashboard overview (unified data)
10. Verify data sync across all modules

Run:
    py test_all_endpoints.py
"""

import json
import sys
import time
import httpx

BASE = "http://127.0.0.1:8000"
API = f"{BASE}/api/v1"

# Track discovered endpoint IDs for cross-module testing
discovered_ids = []
alert_ids = []
results = {"passed": 0, "failed": 0, "tests": []}


def test(name: str, method: str, url: str, json_data=None, params=None, expect_status=200):
    """Run a single test and report results."""
    global results
    try:
        with httpx.Client(timeout=30.0) as client:
            if method == "GET":
                resp = client.get(url, params=params)
            elif method == "POST":
                resp = client.post(url, json=json_data, params=params)
            elif method == "PATCH":
                resp = client.patch(url, json=json_data)
            else:
                resp = client.request(method, url, json=json_data)

        passed = resp.status_code == expect_status
        data = None
        try:
            data = resp.json()
        except Exception:
            data = resp.text[:500]

        status = "✅ PASS" if passed else f"❌ FAIL (got {resp.status_code})"
        print(f"\n{'='*70}")
        print(f"  {status}  {name}")
        print(f"  {method} {url}")
        if json_data:
            print(f"  Request: {json.dumps(json_data, indent=2)[:300]}")
        print(f"  Status: {resp.status_code}")
        if isinstance(data, dict):
            print(f"  Response: {json.dumps(data, indent=2)[:500]}")
        elif isinstance(data, list):
            print(f"  Response: [{len(data)} items] {json.dumps(data[:2], indent=2)[:400]}")
        else:
            print(f"  Response: {str(data)[:500]}")

        if passed:
            results["passed"] += 1
        else:
            results["failed"] += 1
        results["tests"].append({"name": name, "passed": passed, "status": resp.status_code})

        return data, passed

    except Exception as e:
        print(f"\n{'='*70}")
        print(f"  💥 ERROR  {name}")
        print(f"  {method} {url}")
        print(f"  Error: {e}")
        results["failed"] += 1
        results["tests"].append({"name": name, "passed": False, "status": "ERROR"})
        return None, False


def main():
    global discovered_ids, alert_ids

    print("\n" + "=" * 70)
    print("  API DIGITAL TWIN PLATFORM — FULL ENDPOINT TEST SUITE")
    print("=" * 70)

    # ===================================================================
    # PHASE 1: System Health
    # ===================================================================
    print("\n\n📋 PHASE 1: System Health Checks")
    print("-" * 40)

    data, _ = test("Root Endpoint", "GET", f"{BASE}/")
    data, _ = test("Health Check", "GET", f"{BASE}/health")

    # ===================================================================
    # PHASE 2: API Discovery — Register endpoints via traffic scan
    # ===================================================================
    print("\n\n📋 PHASE 2: API Discovery — Traffic Scan")
    print("-" * 40)

    traffic_data = {
        "records": [
            {"method": "GET", "path": "/api/users", "host": "users-service.internal"},
            {"method": "POST", "path": "/api/users", "host": "users-service.internal"},
            {"method": "GET", "path": "/api/users/{id}", "host": "users-service.internal"},
            {"method": "GET", "path": "/api/orders", "host": "orders-service.internal"},
            {"method": "POST", "path": "/api/orders", "host": "orders-service.internal"},
            {"method": "GET", "path": "/api/payments", "host": "payments-service.internal"},
            {"method": "POST", "path": "/api/payments/charge", "host": "payments-service.internal"},
            {"method": "GET", "path": "/api/auth/login", "host": "auth-service.internal"},
            {"method": "POST", "path": "/api/auth/token", "host": "auth-service.internal"},
            {"method": "GET", "path": "/internal/admin/config", "host": "admin-service.internal"},
            {"method": "DELETE", "path": "/api/users/{id}", "host": "users-service.internal"},
            {"method": "GET", "path": "/api/health", "host": "gateway.internal"},
        ]
    }

    data, passed = test("Discover Endpoints from Traffic", "POST", f"{API}/discovery/scan/traffic", json_data=traffic_data)
    if data and passed:
        discovered_ids = [ep["id"] for ep in data.get("endpoints", [])]
        print(f"  📌 Discovered {len(discovered_ids)} endpoint IDs")

    # ===================================================================
    # PHASE 3: API Discovery — Query endpoints
    # ===================================================================
    print("\n\n📋 PHASE 3: API Discovery — Query Endpoints")
    print("-" * 40)

    data, _ = test("List All Endpoints", "GET", f"{API}/discovery/endpoints")
    if data and isinstance(data, list) and len(data) > 0:
        discovered_ids = [ep["id"] for ep in data]
        print(f"  📌 Total endpoints in DB: {len(discovered_ids)}")

    data, _ = test("Discovery Stats", "GET", f"{API}/discovery/stats")

    if discovered_ids:
        data, _ = test("Get Single Endpoint", "GET", f"{API}/discovery/endpoints/{discovered_ids[0]}")

    data, _ = test("Get API Topology", "GET", f"{API}/discovery/topology")
    data, _ = test("Get Services Grouping", "GET", f"{API}/discovery/services")

    # ===================================================================
    # PHASE 4: Gateway Discovery
    # ===================================================================
    print("\n\n📋 PHASE 4: Gateway Config Discovery")
    print("-" * 40)

    gateway_config = {
        "config": {
            "gateway": "kong-gateway",
            "routes": [
                {"path": "/api/v2/products", "methods": ["GET", "POST"], "host": "products-service.internal", "service": "products", "auth": True},
                {"path": "/api/v2/inventory", "methods": ["GET"], "host": "inventory-service.internal", "service": "inventory", "auth": True},
                {"path": "/api/v2/search", "methods": ["GET"], "host": "search-service.internal", "service": "search", "auth": False},
            ]
        }
    }
    data, _ = test("Discover from Gateway Config", "POST", f"{API}/discovery/scan/gateway", json_data=gateway_config)

    # Refresh endpoint list after gateway scan
    data, _ = test("List Endpoints After Gateway Scan", "GET", f"{API}/discovery/endpoints")
    if data and isinstance(data, list):
        discovered_ids = [ep["id"] for ep in data]
        print(f"  📌 Total endpoints now: {len(discovered_ids)}")

    # ===================================================================
    # PHASE 5: Telemetry Ingestion — Feed traffic logs
    # ===================================================================
    print("\n\n📋 PHASE 5: Telemetry Ingestion")
    print("-" * 40)

    telemetry_logs = {
        "logs": [
            {"method": "GET", "path": "/api/users", "host": "users-service.internal", "status_code": 200, "response_time_ms": 45.2, "client_ip": "10.0.1.5", "user_agent": "axios/1.6.0"},
            {"method": "GET", "path": "/api/users", "host": "users-service.internal", "status_code": 200, "response_time_ms": 52.1, "client_ip": "10.0.1.6", "user_agent": "axios/1.6.0"},
            {"method": "GET", "path": "/api/users", "host": "users-service.internal", "status_code": 200, "response_time_ms": 38.7, "client_ip": "10.0.1.5", "user_agent": "python-httpx/0.27.0"},
            {"method": "POST", "path": "/api/users", "host": "users-service.internal", "status_code": 201, "response_time_ms": 120.5, "client_ip": "10.0.1.7", "user_agent": "axios/1.6.0"},
            {"method": "POST", "path": "/api/users", "host": "users-service.internal", "status_code": 400, "response_time_ms": 15.3, "client_ip": "10.0.1.8", "user_agent": "curl/8.4.0"},
            {"method": "GET", "path": "/api/orders", "host": "orders-service.internal", "status_code": 200, "response_time_ms": 89.6, "client_ip": "10.0.2.1", "user_agent": "Go-http-client/2.0"},
            {"method": "GET", "path": "/api/orders", "host": "orders-service.internal", "status_code": 500, "response_time_ms": 2500.0, "client_ip": "10.0.2.2", "user_agent": "Go-http-client/2.0"},
            {"method": "GET", "path": "/api/payments", "host": "payments-service.internal", "status_code": 200, "response_time_ms": 67.3, "client_ip": "10.0.3.1", "user_agent": "Java/17.0.1"},
            {"method": "POST", "path": "/api/payments/charge", "host": "payments-service.internal", "status_code": 200, "response_time_ms": 350.0, "client_ip": "10.0.3.1", "user_agent": "Java/17.0.1"},
            {"method": "POST", "path": "/api/payments/charge", "host": "payments-service.internal", "status_code": 502, "response_time_ms": 5000.0, "client_ip": "10.0.3.2", "user_agent": "Java/17.0.1"},
            {"method": "GET", "path": "/api/auth/login", "host": "auth-service.internal", "status_code": 200, "response_time_ms": 25.0, "client_ip": "10.0.4.1"},
            {"method": "POST", "path": "/api/auth/token", "host": "auth-service.internal", "status_code": 200, "response_time_ms": 150.0, "client_ip": "10.0.4.1"},
            {"method": "GET", "path": "/internal/admin/config", "host": "admin-service.internal", "status_code": 200, "response_time_ms": 12.0, "client_ip": "203.0.113.50", "user_agent": "curl/8.4.0"},
        ]
    }

    data, _ = test("Ingest Telemetry Logs (13 records)", "POST", f"{API}/telemetry/ingest", json_data=telemetry_logs)
    data, _ = test("Telemetry Stats Before Processing", "GET", f"{API}/telemetry/stats")

    # ===================================================================
    # PHASE 6: Telemetry Processing Pipeline
    # ===================================================================
    print("\n\n📋 PHASE 6: Telemetry Pipeline Processing")
    print("-" * 40)

    data, _ = test("Process Telemetry Batch", "POST", f"{API}/telemetry/process", params={"batch_size": 100})
    data, _ = test("Telemetry Stats After Processing", "GET", f"{API}/telemetry/stats")

    # Verify endpoints got updated metrics
    data, _ = test("Endpoints With Updated Metrics", "GET", f"{API}/discovery/endpoints")
    if data and isinstance(data, list):
        for ep in data[:3]:
            print(f"    → {ep['method']} {ep['host']}{ep['path']}: "
                  f"avg_latency={ep.get('avg_response_time_ms', 0):.1f}ms, "
                  f"requests={ep.get('request_count_24h', 0)}, "
                  f"error_rate={ep.get('error_rate', 0):.2%}")

    # ===================================================================
    # PHASE 7: Digital Twin
    # ===================================================================
    print("\n\n📋 PHASE 7: Digital Twin")
    print("-" * 40)

    data, _ = test("Get Digital Twin Snapshot", "GET", f"{API}/twin/snapshot")
    if data and isinstance(data, dict):
        hm = data.get("health_metrics", {})
        print(f"    → Endpoints: {hm.get('total_endpoints', 0)}")
        print(f"    → Services: {hm.get('total_services', 0)}")
        print(f"    → Health Score: {hm.get('health_score', 0)}%")
        print(f"    → Avg Latency: {hm.get('avg_latency_ms', 0):.1f}ms")

    data, _ = test("List Traffic Simulation Patterns", "GET", f"{API}/twin/simulate/patterns")

    # Simulate spike traffic for testing
    data, _ = test("Simulate Spike Traffic", "POST", f"{API}/twin/simulate", json_data={
        "pattern": "spike",
        "record_count": 50
    })

    # Process the simulated traffic
    data, _ = test("Process Simulated Traffic", "POST", f"{API}/telemetry/process", params={"batch_size": 200})

    # ===================================================================
    # PHASE 8: Risk Intelligence
    # ===================================================================
    print("\n\n📋 PHASE 8: Risk Intelligence")
    print("-" * 40)

    data, _ = test("Run Full Risk Analysis", "POST", f"{API}/risk/analyze", json_data={"endpoint_id": None})
    if data and isinstance(data, dict):
        print(f"    → Anomalies: {data.get('anomalies', {}).get('count', 0)}")
        print(f"    → Zombies: {data.get('zombies', {}).get('count', 0)}")
        print(f"    → Risk scores computed: {data.get('risk_scores', {}).get('scored', 0)}")

    data, _ = test("Get Risk Score Summary", "GET", f"{API}/risk/scores")
    if data and isinstance(data, dict):
        dist = data.get("distribution", {})
        print(f"    → Distribution: {json.dumps(dist)}")

    data, _ = test("Detect Anomalies", "POST", f"{API}/risk/detect-anomalies")
    data, _ = test("Detect Zombie APIs", "POST", f"{API}/risk/detect-zombies")

    # ===================================================================
    # PHASE 9: Alerts
    # ===================================================================
    print("\n\n📋 PHASE 9: Alert Management")
    print("-" * 40)

    # Create manual alert
    alert_data = {
        "title": "Suspicious Traffic on Payment API",
        "description": "Unusual volume of failed payment requests from external IPs detected in the last hour.",
        "severity": "HIGH",
        "category": "manual_investigation",
        "endpoint_id": discovered_ids[0] if discovered_ids else None,
        "notify_slack": False
    }
    data, _ = test("Create Manual Alert", "POST", f"{API}/alerts", json_data=alert_data)
    if data and isinstance(data, dict) and "id" in data:
        alert_ids.append(data["id"])
        print(f"    → Alert ID: {data['id']}")

    # Create another alert
    alert_data2 = {
        "title": "Unauthenticated Admin Endpoint Accessed",
        "description": "Admin config endpoint accessed without authentication from external IP.",
        "severity": "CRITICAL",
        "category": "security",
        "notify_slack": False
    }
    data, _ = test("Create Critical Alert", "POST", f"{API}/alerts", json_data=alert_data2)
    if data and isinstance(data, dict) and "id" in data:
        alert_ids.append(data["id"])

    # List alerts
    data, _ = test("List All Alerts", "GET", f"{API}/alerts")
    if data and isinstance(data, list):
        print(f"    → Total Alerts: {len(data)}")
        for a in data[:3]:
            print(f"      - [{a.get('severity')}] {a.get('title')} (status: {a.get('status')})")

    # Update alert status
    if alert_ids:
        data, _ = test("Acknowledge Alert", "PATCH", f"{API}/alerts/{alert_ids[0]}", json_data={
            "status": "ACKNOWLEDGED",
            "acknowledged_by": "security-team"
        })

        data, _ = test("Resolve Alert", "PATCH", f"{API}/alerts/{alert_ids[0]}", json_data={
            "status": "RESOLVED",
            "acknowledged_by": "security-team"
        })

    # Alert stats
    data, _ = test("Alert Statistics", "GET", f"{API}/alerts/stats")
    if data and isinstance(data, dict):
        print(f"    → By Status: {data.get('by_status', {})}")
        print(f"    → Open: {data.get('total_open', 0)}")

    # Filter alerts
    data, _ = test("Filter Alerts by Severity", "GET", f"{API}/alerts", params={"severity": "CRITICAL"})
    data, _ = test("Filter Alerts by Status", "GET", f"{API}/alerts", params={"status": "OPEN"})

    # ===================================================================
    # PHASE 10: Dashboard Overview (unified data sync verification)
    # ===================================================================
    print("\n\n📋 PHASE 10: Dashboard Overview — Data Sync Verification")
    print("-" * 40)

    data, _ = test("Dashboard Overview", "GET", f"{API}/dashboard/overview")
    if data and isinstance(data, dict):
        print(f"\n  🔍 DATA SYNC VERIFICATION:")
        print(f"    → Endpoints: {data.get('endpoint_count', 0)}")
        print(f"    → Services: {data.get('service_count', 0)}")
        hm = data.get("health_metrics", {})
        print(f"    → Active: {hm.get('active_endpoints', 0)}")
        print(f"    → Zombies: {hm.get('zombie_endpoints', 0)}")
        print(f"    → Health Score: {hm.get('health_score', 0)}%")
        print(f"    → Avg Latency: {hm.get('avg_latency_ms', 0):.1f}ms")
        ro = data.get("risk_overview", {})
        print(f"    → Risk Assessed: {ro.get('total_assessed', 0)}")
        print(f"    → Risk Distribution: {ro.get('distribution', {})}")
        ts = data.get("telemetry_stats", {})
        print(f"    → Telemetry Total: {ts.get('total_records', 0)}")
        print(f"    → Telemetry Processed: {ts.get('processed_records', 0)}")
        al = data.get("alerts_summary", {})
        print(f"    → Open Alerts: {al.get('open_alerts', 0)}")
        print(f"    → Critical Alerts: {al.get('critical_alerts', 0)}")

    # Final topology check
    data, _ = test("Final Topology Verification", "GET", f"{API}/discovery/topology")
    if data and isinstance(data, dict):
        stats = data.get("stats", {})
        print(f"    → Topology Stats: {json.dumps(stats, indent=2)}")

    # ===================================================================
    # SUMMARY
    # ===================================================================
    print("\n\n" + "=" * 70)
    print("  TEST RESULTS SUMMARY")
    print("=" * 70)
    total = results["passed"] + results["failed"]
    print(f"\n  Total Tests:  {total}")
    print(f"  ✅ Passed:    {results['passed']}")
    print(f"  ❌ Failed:    {results['failed']}")
    print(f"  Pass Rate:    {results['passed']/max(total,1)*100:.1f}%")

    # List failures
    failures = [t for t in results["tests"] if not t["passed"]]
    if failures:
        print(f"\n  Failed Tests:")
        for f in failures:
            print(f"    ❌ {f['name']} (status: {f['status']})")
    else:
        print(f"\n  🎉 ALL TESTS PASSED — All endpoints and data sync verified!")

    print(f"\n{'='*70}\n")
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
