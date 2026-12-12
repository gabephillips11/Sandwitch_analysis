import numpy as np
import pytest

from sandwich.models import model_zoo, usable_terms


@pytest.mark.parametrize("name", list(model_zoo()))
def test_model_predicts_positive_dollars(store_week, name):
    # Summer-only training then a winter test week: the hardest case for missing snow/cold variation.
    train = store_week[store_week["week"] <= 26]
    test = store_week[store_week["week"] == 40]
    pred = model_zoo()[name]().fit(train).predict(test)
    assert len(pred) == len(test)
    assert np.all(np.isfinite(pred)) and np.all(pred > 0)


def test_usable_terms_drops_constant_columns(store_week):
    summer = store_week[store_week["week"] <= 26]
    kept = usable_terms(summer, ["Avg_Max_Temp", "Weather_Days_Snowed"], store_fe=True)
    assert kept == ["Avg_Max_Temp"]
