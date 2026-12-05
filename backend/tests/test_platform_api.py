"""API integration tests for the unified FastAPI platform."""

from fastapi.testclient import TestClient

from app.main import app


def test_unified_platform_api_end_to_end():
    with TestClient(app) as client:
        # 1. Health check
        h = client.get("/health")
        assert h.status_code == 200
        hd = h.json()
        assert hd["status"] == "healthy"
        assert hd["models"]["fracture"]["loaded"] is True
        assert hd["models"]["chest"]["loaded"] is True
        assert hd["rag_chunks_indexed"] >= 10

        # 2. Models info
        mi = client.get("/api/models/info")
        assert mi.status_code == 200
        assert "fracture" in mi.json() and "chest" in mi.json()

        # 3. Multi-turn Intake Agent
        i1 = client.post("/api/intake/message", json={"message": "I have cough and fever for 3 days"})
        assert i1.status_code == 200
        sid = i1.json()["session_id"]
        assert i1.json()["result"]["status"] == "collecting_information"

        i2 = client.post(
            "/api/intake/message",
            json={"session_id": sid, "message": "I am 45 years old, male, chest x-ray"},
        )
        assert i2.status_code == 200
        assert i2.json()["result"]["status"] == "ready"

        # 4. RAG direct query (Arabic)
        rq = client.post("/api/rag/query", json={"query": "كسر المعصم", "modality": "fracture", "top_k": 2})
        assert rq.status_code == 200
        assert len(rq.json()["evidence"]) == 2

        # 5. Full /api/analyze (Fracture)
        with open("tests/sample_xray.jpg", "rb") as img:
            an = client.post(
                "/api/analyze",
                files={"file": ("sample_xray.jpg", img, "image/jpeg")},
                data={"modality": "fracture", "language": "en", "clinical_text": "fell on wrist"},
            )
        assert an.status_code == 200
        rep = an.json()
        aid = rep["analysis_id"]
        assert aid
        assert rep["modality"] == "fracture"
        assert rep["overlay_image_base64"] is not None
        assert len(rep["rag_evidence"]) > 0
        assert len(rep["trace"]) == 9

        # 6. Dashboard stats, list, get, export, delete
        st = client.get("/api/dashboard/stats")
        assert st.status_code == 200
        assert st.json()["total_analyses"] >= 1

        lst = client.get("/api/analyses", params={"q": "sample_xray"})
        assert lst.status_code == 200
        assert any(x["analysis_id"] == aid for x in lst.json()["items"])

        md = client.get(f"/api/analyses/{aid}/report/markdown")
        assert md.status_code == 200
        assert "X-Ray AI Decision-Support Report" in md.text

        dele = client.delete(f"/api/analyses/{aid}")
        assert dele.status_code == 200
        assert dele.json()["deleted"] is True

        # Clean up intake session
        client.post("/api/intake/reset", json={"session_id": sid})
