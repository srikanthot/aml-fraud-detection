from fraudml.simulate import REPORTING_THRESHOLD, TYPOLOGIES, SimConfig, simulate


def test_deterministic_for_a_seed():
    cfg = SimConfig(n_customers=40, days=60, seed=3)
    a, _ = simulate(cfg)
    b, _ = simulate(cfg)
    assert a.equals(b)


def test_shape_and_order(sim):
    tx, customers = sim
    assert tx["ts"].is_monotonic_increasing
    assert tx["txn_id"].is_unique
    assert set(tx["customer_id"]) <= set(customers["customer_id"])
    assert tx["amount"].gt(0).all()


def test_every_typology_present_and_fraud_is_rare(sim):
    tx, _ = sim
    assert set(tx.loc[tx.is_fraud == 1, "typology"]) == set(TYPOLOGIES)
    assert tx.loc[tx.is_fraud == 0, "typology"].eq("").all()
    assert 0.002 < tx["is_fraud"].mean() < 0.05


def test_structuring_deposits_stay_under_threshold(sim):
    tx, _ = sim
    deposits = tx[(tx.typology == "structuring") & (tx.channel == "cash_deposit")]
    assert len(deposits) and deposits["amount"].lt(REPORTING_THRESHOLD).all()
    assert deposits["amount"].ge(8_500).all()
