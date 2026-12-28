from __future__ import annotations

from typing import Any, cast

import numpy as np
from numpy.testing import assert_allclose
from scipy.stats import chi2, distributions

from lmo.contrib.scipy_stats import l_rv_generic
from lmo.inference import GMMResult


def test_gmm_j_test_upper_tail() -> None:
    # https://github.com/jorenham/Lmo/issues/406
    rng = np.random.default_rng(12345)
    x = distributions.weibull_min(2).rvs(500, random_state=rng)

    def fit(dist: Any) -> GMMResult:
        res = cast("l_rv_generic", dist).l_fit(
            x,
            n_extra=2,
            full_output=True,
            random_state=1,
        )
        return cast("GMMResult", res)

    good, bad = fit(distributions.weibull_min), fit(distributions.norm)

    for res in good, bad:
        assert_allclose(res.j_test.pvalue, chi2.sf(res.statistic, res.n_extra))

    assert bad.statistic > good.statistic
    assert bad.j_test.is_significant()

    # smaller is better
    assert good.AIC < bad.AIC
    assert good.AICc < bad.AICc
