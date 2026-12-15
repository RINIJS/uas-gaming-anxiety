import copy


def test_health_ok(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.get_json()["status"] == "ok"


def test_index_renders_form(client):
    r = client.get("/")
    assert r.status_code == 200 and b"Hitung risiko" in r.data


def test_predict_valid(client, payload):
    r = client.post("/api/predict", json=payload)
    d = r.get_json()
    assert r.status_code == 200
    assert 0 <= d["probability"] <= 1
    assert d["band"] in {"rendah", "waspada", "tinggi"}
    assert d["factors"]


def test_more_hours_never_breaks(client, payload):
    for h in (0, 119):
        payload["Hours"] = h
        assert client.post("/api/predict", json=payload).status_code == 200


def test_predict_accepts_string_numbers_from_form(client, payload):
    payload["Age"], payload["Hours"] = "22", "40.5"
    assert client.post("/api/predict", json=payload).status_code == 200


def test_rejects_out_of_range(client, payload):
    payload["Hours"] = 500
    r = client.post("/api/predict", json=payload)
    assert r.status_code == 400 and "Hours" in r.get_json()["fields"]


def test_rejects_non_numeric_and_nan(client, payload):
    for bad in ("abc", "nan", "inf"):
        p = copy.deepcopy(payload); p["Age"] = bad
        assert client.post("/api/predict", json=p).status_code == 400


def test_rejects_unknown_category(client, payload):
    payload["Platform"] = "Atari"
    assert client.post("/api/predict", json=payload).status_code == 400


def test_rejects_missing_field(client, payload):
    del payload["Gender"]
    r = client.post("/api/predict", json=payload)
    assert r.status_code == 400 and "Gender" in r.get_json()["fields"]


def test_rejects_non_json(client):
    assert client.post("/api/predict", data="x", content_type="text/plain").status_code == 400


def test_history_records_predictions(client, payload):
    client.post("/api/predict", json=payload)
    client.post("/api/predict", json=payload)
    assert len(client.get("/api/history").get_json()) == 2


def test_missing_model_returns_503(tmp_path, payload):
    from app import create_app
    c = create_app(tmp_path / "kosong", tmp_path / "h.db").test_client()
    assert c.get("/health").status_code == 503
    assert c.post("/api/predict", json=payload).status_code == 503


def test_rejects_missing_or_bad_swl_item(client, payload):
    del payload["SWL1"]
    r = client.post("/api/predict", json=payload)
    assert r.status_code == 400 and "SWL1" in r.get_json()["fields"]
    payload["SWL1"] = 8
    assert client.post("/api/predict", json=payload).status_code == 400
    payload["SWL1"] = 2.5
    assert client.post("/api/predict", json=payload).status_code == 400


def test_swl_total_is_sum_of_items(artifacts, payload):
    import json
    from app import validate
    meta = json.loads((artifacts / "meta.json").read_text())
    clean, errors = validate(payload, meta)
    assert not errors and clean["SWL_T"] == 5 + 5 + 5 + 4 + 4


def test_higher_life_satisfaction_lowers_risk(client, payload):
    low = dict(payload, SWL1=1, SWL2=1, SWL3=1, SWL4=1, SWL5=1)
    high = dict(payload, SWL1=7, SWL2=7, SWL3=7, SWL4=7, SWL5=7)
    p_low = client.post("/api/predict", json=low).get_json()["probability"]
    p_high = client.post("/api/predict", json=high).get_json()["probability"]
    assert p_high < p_low
