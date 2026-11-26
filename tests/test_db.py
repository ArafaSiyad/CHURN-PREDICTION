from src import config, db, predict, service


def test_empty_history(fresh_db):
    assert db.count() == 0
    assert db.get_history().empty


def test_predict_and_log_saves_history(fresh_db, customer):
    first = service.predict_and_log(customer)
    second = service.predict_and_log(dict(customer, tenure=60, Contract="Two year"))

    assert second["id"] == first["id"] + 1
    history = service.get_history()
    assert len(history) == 2
    assert history.iloc[0]["id"] == second["id"]  # newest first
    assert set(config.FEATURES) <= set(history.columns)
    assert {"probability", "prediction", "label", "model_version", "created_at"} <= set(history.columns)


def test_history_stores_normalized_values(fresh_db, customer):
    service.predict_and_log(dict(customer, InternetService="No", TechSupport="Yes"))
    row = service.get_history().iloc[0]
    assert row["TechSupport"] == "No internet service"
    assert row["TotalCharges"] == predict.normalize_record(customer)["TotalCharges"]


def test_history_limit(fresh_db, customer):
    for _ in range(5):
        service.predict_and_log(customer)
    assert len(service.get_history(limit=3)) == 3
